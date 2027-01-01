from __future__ import annotations
from typing import Optional, Literal, Tuple
import math
import jax
import jax.numpy as jnp
import equinox as eqx
import jraph


Flow = Literal["source_to_target", "target_to_source"]
Aggr = Literal["sum", "mean", "max"]


def node_graph_idx(data: jraph.GraphsTuple) -> jnp.ndarray:
    """Returns the index of the graph for each node."""
    # based on https://github.com/google-deepmind/jraph/blob/51f5990/jraph/_src/models.py#L209-L216
    n_graph = data.n_node.shape[0]
    # equivalent to jnp.sum(n_node), but jittable
    sum_n_node = jax.tree_util.tree_leaves(data.nodes)[0].shape[0]
    graph_idx = jnp.arange(n_graph)
    node_gr_idx = jnp.repeat(
        graph_idx, data.n_node, axis=0, total_repeat_length=sum_n_node
    )
    return node_gr_idx

def _segment_softmax(
    logits: jnp.ndarray,          # shape [E] or [E, H] or [E, ...]
    seg_ids: jnp.ndarray,         # shape [E]
    num_segments: int,
    mask: Optional[jnp.ndarray] = None,  # same shape as logits or None
) -> jnp.ndarray:
    """Segment-wise softmax over edges, preserving trailing dims.

    logits:    [E] or [E, H] or [E, ...]
    seg_ids:   [E], integer segment IDs (e.g. receiver node indices).
    Returns:   same shape as logits, softmaxed within each segment.
    """
    assert logits.shape[0] == seg_ids.shape[0], "First dim of logits must match seg_ids."

    if mask is None:
        mask = jnp.ones_like(logits, dtype=jnp.bool_)
    else:
        mask = mask.astype(jnp.bool_)

    NEG = -1e9
    masked_logits = jnp.where(mask, logits, NEG)  # [E, ...] with invalid entries = NEG

    # segment_max reduces over axis 0 and keeps trailing dims:
    # logits [E, H] --> seg_max [num_segments, H]
    seg_max = jraph.segment_max(masked_logits, seg_ids, num_segments)  # [num_segments, ...]
    seg_max = jnp.where(jnp.isneginf(seg_max), 0.0, seg_max)

    shifted = masked_logits - seg_max[seg_ids]  # [E, ...]
    expv = jnp.where(mask, jnp.exp(shifted), 0.0)

    denom = jraph.segment_sum(expv, seg_ids, num_segments)  # [num_segments, ...]
    denom = jnp.where(denom > 0.0, denom, 1.0)

    out = jnp.where(mask, expv / denom[seg_ids], 0.0)  # [E, ...]
    return out

class MessagePassing(eqx.Module):
    """A PyG-like MessagePassing base class in JAX/Equinox/jraph.

    Subclass this and override `message` and `update`.
    Typical call: y = layer(graphs_tuple, x, edge_attr=graph.edges)

    Args:
      aggr: aggregation mode over incoming edges at a node ("sum" | "mean" | "max").
      flow: direction of message flow: "source_to_target" (PyG default) or "target_to_source".
      add_self_loops: if True, add (i -> i) edges before message passing.
    """

    aggr: Aggr = eqx.field(static=True)
    flow: Flow = eqx.field(static=True)
    add_self_loops: bool = eqx.field(static=True)

    def __init__(
        self,
        aggr: Aggr = "sum",
        flow: Flow = "source_to_target",
        add_self_loops: bool = False,
    ):
        if aggr not in ("sum", "mean", "max"):
            raise ValueError(f"Unsupported aggr={aggr}.")
        if flow not in ("source_to_target", "target_to_source"):
            raise ValueError(f"Unsupported flow={flow}.")
        object.__setattr__(self, "aggr", aggr)
        object.__setattr__(self, "flow", flow)
        object.__setattr__(self, "add_self_loops", add_self_loops)

    # --------------------------- public API ---------------------------

    def __call__(
        self,
        graph: jraph.GraphsTuple,
        x: jnp.ndarray,  # [N, F_node]
        edge_attr: Optional[jnp.ndarray] = None,  # [E, F_edge] or None
        **kwargs,
    ) -> jnp.ndarray:
        """Runs one message-passing layer."""
        return self.propagate(graph, x, edge_attr=edge_attr, **kwargs)

    # -------------------------- override points -----------------------

    def message(
        self,
        x_src: jnp.ndarray,  # [E, F_node]
        x_dst: jnp.ndarray,  # [E, F_node]
        e_attr: Optional[jnp.ndarray],  # [E, F_edge] or None
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Compute edge-wise messages m_{j->i}.
        Default: pass-through of source features.
        """
        return x_src

    def update(
        self,
        agg: jnp.ndarray,  # [N, F_msg]
        x: jnp.ndarray,  # [N, F_node]
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Update node-wise features with aggregated messages.
        Default: return aggregated messages.
        """
        return agg

    # -------------------------- core plumbing -------------------------

    def propagate(
        self,
        graph: jraph.GraphsTuple,
        x: jnp.ndarray,
        edge_attr: Optional[jnp.ndarray] = None,
        **kwargs,
    ) -> jnp.ndarray:
        """Gather-message-aggregate-update."""
        # Potentially augment with self loops (works on the concatenated/batched index space)
        if self.add_self_loops:
            graph, edge_attr = _add_self_loops(graph, edge_attr)

        # Decide flow direction
        if self.flow == "source_to_target":
            senders, receivers = graph.senders, graph.receivers
        else:
            senders, receivers = graph.receivers, graph.senders

        # Pull per-edge node features
        x_src = x[senders]
        x_dst = x[receivers]

        # Prefer explicit `edge_attr`; otherwise use graph.edges if present
        e_attr = edge_attr if edge_attr is not None else graph.edges

        # 1) Edge-wise messages
        m = self.message(x_src, x_dst, e_attr, graph=graph, **kwargs)  # [E, Fm]

        # 2) Aggregate to target nodes
        num_nodes = x.shape[0]
        agg = _segment_reduce(m, receivers, num_nodes, mode=self.aggr)  # [N, Fm]

        # 3) Node-wise update
        out = self.update(agg, x, graph=graph, **kwargs)  # [N, F_out]
        return out


# ------------------------- helpers: segment ops -------------------------


def _segment_reduce(
    data: jnp.ndarray,
    segment_ids: jnp.ndarray,
    num_segments: int,
    mode: Aggr,
) -> jnp.ndarray:
    """Segment reduction: sum/mean/max over segments defined by segment_ids."""
    if data.ndim == 1:
        data = data[:, None]

    if mode == "sum":
        return jraph.segment_sum(data, segment_ids, num_segments)
    if mode == "mean":
        # Note: segment_mean already handles division by counts.
        return jraph.segment_mean(data, segment_ids, num_segments)
    if mode == "max":
        # jraph.segment_max returns -inf for empty segments; replace with 0.
        out = jraph.segment_max(data, segment_ids, num_segments)
        # Replace -inf with 0 to avoid NaNs downstream when a node has no in-edges:
        return jnp.where(jnp.isneginf(out), jnp.zeros_like(out), out)

    raise ValueError(f"Unknown aggregation mode: {mode}")


def _add_self_loops(
    graph: jraph.GraphsTuple,
    edge_attr: Optional[jnp.ndarray],
) -> tuple[jraph.GraphsTuple, Optional[jnp.ndarray]]:
    """Add (i->i) for every node in the (possibly batched) GraphsTuple."""
    N = (
        graph.nodes.shape[0]
        if isinstance(graph.nodes, jnp.ndarray)
        else int(jnp.sum(graph.n_node))
    )
    self_edges = jnp.arange(N)

    senders = jnp.concatenate([graph.senders, self_edges], axis=0)
    receivers = jnp.concatenate([graph.receivers, self_edges], axis=0)

    new_edges = graph.edges
    if edge_attr is not None:
        # Add zero edge features for self-loops with the same feature size
        zeros = jnp.zeros((N, edge_attr.shape[-1]), dtype=edge_attr.dtype)
        edge_attr = jnp.concatenate([edge_attr, zeros], axis=0)
        new_edges = edge_attr
    elif graph.edges is not None:
        zeros = jnp.zeros((N, graph.edges.shape[-1]), dtype=graph.edges.dtype)
        new_edges = jnp.concatenate([graph.edges, zeros], axis=0)

    graph = graph._replace(senders=senders, receivers=receivers, edges=new_edges)
    return graph, (edge_attr if edge_attr is not None else new_edges)


class GCNConv(MessagePassing):
    """Graph Convolutional Network (GCN) layer.

    See https://arxiv.org/abs/1609.02907

    Args:
      feature_units: dimensionality of node features.
      aggr: aggregation mode over incoming edges at a node ("sum" | "mean" | "max").
      flow: direction of message flow: "source_to_target" (PyG default) or "target_to_source".
      add_self_loops: if True, add (i -> i) edges before message passing.
    """

    nn: eqx.Module

    def __init__(
        self,
        feature_units: int,
        *,
        aggr: Aggr = "sum",
        flow: Flow = "source_to_target",
        add_self_loops: bool = True,
        key: jax.random.PRNGKey,
    ):
        super().__init__(aggr=aggr, flow=flow, add_self_loops=add_self_loops)
        key1, key2 = jax.random.split(key)
        self.nn = eqx.nn.Linear(feature_units, feature_units, key=key1)

    def gcn_norm(
        self,
        graph: jraph.GraphsTuple,
    ) -> jnp.ndarray:
        """Compute GCN normalization factor."""
        num_nodes = graph.nodes.shape[0]
        deg = jraph.segment_sum(
            jnp.ones(graph.senders.shape[0], dtype=jnp.float32),
            graph.senders,
            num_nodes,
        )
        deg = deg.astype(jnp.float32) + 1e-12  # avoid division by zero
        deg_inv_sqrt = jax.lax.rsqrt(deg)  # deg^{-1/2}
        norm = deg_inv_sqrt[graph.senders] * deg_inv_sqrt[graph.receivers]  # [E]
        return norm

    def message(
        self,
        x_src: jnp.ndarray,  # [E, F_node]
        x_dst: jnp.ndarray,  # [E, F_node]
        e_attr: Optional[jnp.ndarray],  # [E, F_edge] or None
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Compute edge-wise messages m_{j->i}."""
        norm = self.gcn_norm(graph)
        norm = norm[:, None]  # [E, 1]
        msg = norm * x_src
        return msg  # [E, F_node]

    def update(
        self,
        agg: jnp.ndarray,  # [N, F_msg]
        x: jnp.ndarray,  # [N, F_node]
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Update node-wise features with aggregated messages."""
        out = agg  # [N, F_node]
        out = jax.vmap(self.nn)(out)
        out = jax.nn.relu(out)
        return out


class GINEConv(MessagePassing):
    """Graph Isomorphism Network with Edge features (GINEConv) layer.
    Args:
      feature_units: dimensionality of node and edge features.
      aggr: aggregation mode over incoming edges at a node ("sum" | "mean" | "max").
      flow: direction of message flow: "source_to_target" (PyG default) or "target_to_source".
      add_self_loops: if True, add (i -> i) edges before message passing.
      eps: initial value for the learnable epsilon in the update step.
    """

    nn: eqx.Module
    eps: jnp.ndarray = eqx.field()

    def __init__(
        self,
        feature_units: int,
        *,
        aggr: Aggr = "sum",
        flow: Flow = "source_to_target",
        add_self_loops: bool = True,
        eps: float = 0.0,
        key: jax.random.PRNGKey,
    ):
        super().__init__(aggr=aggr, flow=flow, add_self_loops=add_self_loops)
        object.__setattr__(self, "eps", jnp.array(eps))
        # MLP with two hidden layers
        key1, key2, key3 = jax.random.split(key, 3)
        self.nn = eqx.nn.Sequential(
            [
                eqx.nn.Linear(feature_units, feature_units, key=key1),
                jax.nn.relu,
                eqx.nn.Linear(feature_units, feature_units, key=key2),
                jax.nn.relu,
                eqx.nn.Linear(feature_units, feature_units, key=key3),
            ]
        )

    def message(
        self,
        x_src: jnp.ndarray,  # [E, F_node]
        x_dst: jnp.ndarray,  # [E, F_node]
        e_attr: Optional[jnp.ndarray],  # [E, F_edge] or None
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Compute edge-wise messages m_{j->i}."""
        if e_attr is None:
            raise ValueError("GINEConv requires edge features.")
        return x_src + e_attr  # [E, F_node]

    def update(
        self,
        agg: jnp.ndarray,  # [N, F_msg]
        x: jnp.ndarray,  # [N, F_node]
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Update node-wise features with aggregated messages."""
        out = (1 + self.eps) * x + agg  # [N, F_node]
        out = jax.vmap(self.nn)(out)  # [N, F_node]
        out = jax.nn.relu(out)
        return out


class GATv2Conv(MessagePassing):
    """Graph Attention Network v2 (GATv2) layer.
    Args:
        in_channels: input feature dimensionality.
        out_channels: output feature dimensionality.
        num_heads: number of attention heads.
        concat: if True, concatenate head -> [N, out_channels * num_heads];
                else average over heads -> [N, out_channels].
        negative_slope: LeakyReLU negative slope for attention coefficients.
        edge_dim: dimensionality of edge features (if any).
        bias: if True, add bias after linear layer.
        shared_weights: if True, use the same linear layer for source and target nodes.
        residual: if True, add residual connection.
        add_self_loops, flow : see MessagePassing.
    """
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    concat: bool = eqx.field(static=True)
    negative_slope: float = eqx.field(static=True)
    shared_weights: bool = eqx.field(static=True)
    residual: bool = eqx.field(static=True)

    lin_src: eqx.nn.Linear
    lin_dst: eqx.nn.Linear

    lin_edge: Optional[eqx.nn.Linear]

    att: jnp.ndarray  

    res_lin: Optional[eqx.nn.Linear]
    bias: Optional[jnp.ndarray]
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        edge_dim: Optional[int] = None,
        bias: bool = True,
        share_weights: bool = False,
        residual: bool = False,
        add_self_loops: bool = True,
        flow: str = "source_to_target",
        key: "jax.random.PRNGKey" = jax.random.PRNGKey(0),
    ):
        # Initialize the MessagePassing base with sum aggregation.
        super().__init__(aggr="sum", flow=flow, add_self_loops=add_self_loops)

        object.__setattr__(self, "in_channels", in_channels)
        object.__setattr__(self, "out_channels", out_channels)
        object.__setattr__(self, "num_heads", heads)
        object.__setattr__(self, "concat", concat)
        object.__setattr__(self, "negative_slope", negative_slope)
        object.__setattr__(self, "shared_weights", share_weights)
        object.__setattr__(self, "residual", residual)

        
        
        H, C = heads, out_channels
        total_out_channels = out_channels * heads if concat else out_channels
        object.__setattr__(self, "total_out_channels", total_out_channels)
        k_lin_src, k_lin_dst, k_edge, k_att, k_res = jax.random.split(key, 5)

        lin_src = eqx.nn.Linear(in_channels, H * C, key=k_lin_src, use_bias=False)
        object.__setattr__(self, "lin_src", lin_src)

        if share_weights:
            lin_dst = lin_src
        else:
            lin_dst = eqx.nn.Linear(in_channels, H * C, key=k_lin_dst, use_bias=False)
        object.__setattr__(self, "lin_dst", lin_dst)
        if edge_dim is not None:
            lin_edge = eqx.nn.Linear(edge_dim, H * C, key=k_edge, use_bias=False)
            object.__setattr__(self, "lin_edge", lin_edge)
        else:
            object.__setattr__(self, "lin_edge", None)

        # Attention parameters
        att = jax.random.normal(k_att, (H, C)) / jnp.sqrt(C)  # [H, C]
        object.__setattr__(self, "att", att)

        # Residual connection
        if residual:
            res_lin = eqx.nn.Linear(
                in_features=in_channels,
                out_features=total_out_channels,
                use_bias=False,
                key=k_res,
            )
        else:
            res_lin = None
        object.__setattr__(self, "res_lin", res_lin)
        if bias:
            bias_param = jnp.zeros((total_out_channels,))
        else:
            bias_param = None
        object.__setattr__(self, "bias", bias_param)


    def propagate(
    self,
    graph: jraph.GraphsTuple,
    x: jnp.ndarray, # [N, F_node]
    edge_attr: Optional[jnp.ndarray] = None, # [E, F_edge] or None
    **kwargs,
):
        """
        GATv2 message passing:
        1) Linear projections of node features.
        2) Compute attention logits per edge.
        3) Softmax over incoming edges per node.
        4) Weighted sum of neighbor features.
        5) Optional concat/mean over heads, residual, bias.
        """
        H, C = self.num_heads, self.out_channels
        N = x.shape[0]

        # 0 ) Optionally add self-loops
        if self.add_self_loops:
            graph, edge_attr = _add_self_loops(graph, edge_attr)

        # 1) Decide flow direction
        if self.flow == "source_to_target":
            senders, receivers = graph.senders, graph.receivers
        else:
            senders, receivers = graph.receivers, graph.senders

        E = senders.shape[0]

        # 2) Linear projections： [N, F_node] -> [N, H * C] -> [N, H, C]
        h_src = jax.vmap(self.lin_src)(x) # [N, H * C]
        h_src = h_src.reshape(N, H, C)  # [N, H, C]
        if self.shared_weights:
            h_dst = h_src
        else:
            h_dst = jax.vmap(self.lin_dst)(x)  # [N, H * C]
            h_dst = h_dst.reshape(N, H, C)  # [N, H, C]

        # 3) Gather information for edges
        h_j = h_src[senders]  # [E, H, C]
        h_i = h_dst[receivers]  # [E, H, C]

        # 4) Compute attention logits
        x_ij = h_i + h_j  # [E, H, C]
        if self.lin_edge is not None and edge_attr is not None:
            e_ij = jax.vmap(self.lin_edge)(edge_attr)  # [E, H * C]
            e_ij = e_ij.reshape(E, H, C)  # [E, H, C]
            x_ij = x_ij + e_ij  # [E, H, C]
        x_ij = jax.nn.leaky_relu(x_ij, negative_slope=self.negative_slope)  # [E, H, C]
        attn_logits = jnp.einsum("ehc,hc->eh", x_ij, self.att)  # [E, H]

        attn_logits = _segment_softmax(attn_logits, receivers, num_segments=N)  # [E, H]
        attn_logits = attn_logits[:, :, None]  # [E, H, 1]
        # 5) Weighted sum of neighbor features
        m_ij = attn_logits * h_j  # [E, H, C]

        m_flat = m_ij.reshape(E, H * C)  # [E, H * C]
        agg = _segment_reduce(m_flat, receivers, N, mode="sum")  # [N, H * C]

        agg = agg.reshape(N, H, C)  # [N, H, C]
        # 6) Optional concat/mean over heads
        if self.concat:
            out = agg.reshape(N, H * C)  # [N, H * C]
        else:
            out = jnp.mean(agg, axis=1)  # [N, C]
        # 7) Optional residual connection
        if self.residual:
            res = jax.vmap(self.res_lin)(x)  # [N, H * C] or [N, C]
            out = out + res
        # 8) Optional bias
        if self.bias is not None:
            out = out + self.bias
        return out
    

class NNConv(MessagePassing):
    """Neural Network Convolution (NNConv) layer.
        For a graph with node features x and edge features e_ij:

        x'_i = Θ x_i + sum_{j in N(i)}  W(e_ij) x_j

        where W(e_ij) is produced by a neural network `nn`.


        Args:
        in_channels:   node feature dimension (F_in).
        out_channels:  output node feature dimension (F_out).
        nn:            Equinox module taking edge_attr [E, F_edge]
                        -> [E, in_channels * out_channels].
        aggr:          aggregation mode ("sum", "mean", "max").
        root_weight:   if True, add Θ x_i as a root term.
        bias:          if True, add a learnable bias.
        add_self_loops: passed to MessagePassing (usually False here).
        flow:          "source_to_target" or "target_to_source".
    """
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    root_weight: bool = eqx.field(static=True)

    lin_root: Optional[eqx.nn.Linear]
    bias: Optional[jnp.ndarray]
    nn: eqx.Module # edge MLP: e_attr [E, F_edge] -> [E, in_ch * out_ch]


    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        nn: eqx.Module,
        *,
        aggr: Aggr = "sum",
        root_weight: bool = True,
        bias: bool = True,
        add_self_loops: bool = False,
        flow: str = "source_to_target",
        key: jax.random.PRNGKey,
    ):
        super().__init__(aggr=aggr, flow=flow, add_self_loops=add_self_loops)
        object.__setattr__(self, "in_channels", in_channels)
        object.__setattr__(self, "out_channels", out_channels)
        object.__setattr__(self, "root_weight", root_weight)
        object.__setattr__(self, "nn", nn)

        k_root, k_bias = jax.random.split(key, 2)
        # Root transform Θ x_i:
        if root_weight:
            lin_root = eqx.nn.Linear(
                in_features=in_channels,
                out_features=out_channels,
                use_bias=False,
                key=k_root,
            )
        else:
            lin_root = None
        object.__setattr__(self, "lin_root", lin_root)

        # Bias parameter:
        if bias:
            b = jnp.zeros((out_channels,))
        else:
            b = None
        object.__setattr__(self, "bias", b)
    
    def message(
        self,
        x_src: jnp.ndarray,  # [E, F_node]
        x_dst: jnp.ndarray,  # [E, F_node]
        e_attr: Optional[jnp.ndarray],  # [E, F_edge] or None
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Compute edge-wise messages m_{j->i}."""
        if e_attr is None:
          raise ValueError("NNConv requires edge features.")
        E = x_src.shape[0]
        F_in = self.in_channels
        F_out = self.out_channels

        # 1) Compute per-edge weight matrices W(e_ij):
        W_flat = jax.vmap(self.nn)(e_attr)  # [E, F_in * F_out]
        W = W_flat.reshape(E, F_in, F_out)  # [E, F_in, F_out]

        # 2) Compute messages: m_ij = W(e_ij) x_j
        msg = jnp.einsum("eio,ei->eo", W, x_src)  # [E, F_out]
        return msg  # [E, F_out]
    def update(
        self,
        agg: jnp.ndarray,  # [N, F_msg]
        x: jnp.ndarray,  # [N, F_node]
        graph: jraph.GraphsTuple,
        **kwargs,
    ) -> jnp.ndarray:
        """Update node-wise features with aggregated messages."""
        out = agg  # [N, F_out]
        # Add root term Θ x_i
        if self.root_weight:
            out = out + jax.vmap(self.lin_root)(x)  # [N, F_out]
        # Add bias
        if self.bias is not None:
            out = out + self.bias  # [N, F_out]
        return out

class GraphAttentionLayer(eqx.Module):
    in_features: int
    head_dim: int
    num_heads: int

    # modules
    ln_attn: eqx.nn.LayerNorm          # pre-LN on input x
    linear_qkv: eqx.nn.Linear          # x_norm -> [Q,K,V]
    out_proj: eqx.nn.Linear            # concat heads -> in_features

    def __init__(
        self,
        in_features: int,
        n_hidden: int,
        num_heads: int,
        key: jax.random.PRNGKey,
    ):
        """
        Pre-LN graph attention block:

            x_norm = LN(x)
            attn_out = Attention(x_norm)
            y = x + OutProj(attn_out)

        in_features: node feature dimension
        n_hidden: per-head dimension (head_dim)
        num_heads: number of attention heads
        """
        self.in_features = in_features
        self.head_dim = n_hidden
        self.num_heads = num_heads

        k1, k2, k3 = jax.random.split(key, 3)

        # Pre-LN over node features [*, in_features]
        self.ln_attn = eqx.nn.LayerNorm(
            in_features,
        )

        # Linear to produce Q, K, V from normalized x
        self.linear_qkv = eqx.nn.Linear(
            in_features,
            n_hidden * num_heads * 3,
            use_bias=False,
            key=k1,
        )

        # Final projection back to in_features
        self.out_proj = eqx.nn.Linear(
            n_hidden * num_heads,
            in_features,
            key=k2,
        )

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------
    def __call__(
        self,
        x: jnp.ndarray,                     # [N, in_features]
        graph: jraph.GraphsTuple,
        node_mask: Optional[jnp.ndarray] = None,  # [N,] 1.0 real, 0.0 padded
    ) -> jnp.ndarray:
        N = x.shape[0]

        # --- Pre-LN on the input (per node) ---
        x_norm = jax.vmap(self.ln_attn)(x)        # [N, in_features]

        # --- Q, K, V from normalized input ---
        qkv = jax.vmap(self.linear_qkv)(x_norm)   # [N, 3*H*D]
        qkv = qkv.reshape(N, self.num_heads, 3 * self.head_dim)  # [N, H, 3D]
        Q, K, V = jnp.split(qkv, 3, axis=-1)      # each [N, H, D]

        # adjacency + self-loops
        adj = self._to_dense(graph.senders, graph.receivers, N)  # [N, N]

        # --- Multi-head attention ---
        h = self._attention(Q, K, V, adj, node_mask)  # [N, H, D]
        h = h.reshape(N, self.num_heads * self.head_dim)  # [N, H*D]

        # --- Output projection ---
        h = jax.vmap(self.out_proj)(h)  # [N, in_features]

        # Mask padded nodes in the residual branch
        if node_mask is not None:
            h = h * node_mask[:, None]

        # --- Residual connection (pre-LN block) ---
        y = x + h
        return y

    # -------------------------------------------------------------------------
    # Attention core
    # -------------------------------------------------------------------------
    def _attention(
        self,
        Q: jnp.ndarray,          # [N, H, D]
        K: jnp.ndarray,          # [N, H, D]
        V: jnp.ndarray,          # [N, H, D]
        adj: jnp.ndarray,        # [N, N] 1 if edge, 0 otherwise (self-loops included)
        node_mask: Optional[jnp.ndarray],
    ) -> jnp.ndarray:
        d_k = Q.shape[-1]

        # scores[n, h, m] = <Q[n,h], K[m,h]>
        scores = jnp.einsum("nhd,mhd->nhm", Q, K) / jnp.sqrt(d_k)  # [N, H, N]

        # 1) Mask non-edges via adjacency (additive mask)
        scores = jnp.where(adj[:, None, :] > 0.0, scores, -1e9)    # [N, H, N]

        # 2) Mask out padded keys (m dimension)
        if node_mask is not None:
            key_mask = 1.0 - node_mask          # 1 for padded, 0 for real
            scores = scores + key_mask[None, None, :] * -1e9

        # softmax over keys
        attn = jax.nn.softmax(scores, axis=-1)  # [N, H, N]

        # 3) Weighted sum over keys to produce values
        h = jnp.einsum("nhm,mhd->nhd", attn, V)  # [N, H, D]

        # 4) Zero-out outputs for padded query nodes
        if node_mask is not None:
            h = h * node_mask[:, None, None]

        return h

    # -------------------------------------------------------------------------
    # Utility: dense adjacency with self-loops
    # -------------------------------------------------------------------------
    def _to_dense(self, senders: jnp.ndarray, receivers: jnp.ndarray, num_nodes: int) -> jnp.ndarray:
        adj = jnp.zeros((num_nodes, num_nodes), dtype=jnp.float32)
        adj = adj.at[senders, receivers].set(1.0)
        # add self-loops
        idx = jnp.arange(num_nodes)
        adj = adj.at[idx, idx].set(1.0)
        return adj

    # -------------------------------------------------------------------------
    # Get attention weights (also pre-LN and masked)
    # -------------------------------------------------------------------------
    def get_attention_weights(
        self,
        x: jnp.ndarray,
        graph: jraph.GraphsTuple,
        node_mask: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        N = x.shape[0]

        # Pre-LN for consistency with forward pass
        x_norm = jax.vmap(self.ln_attn)(x)            # [N, in_features]
        qkv = jax.vmap(self.linear_qkv)(x_norm)       # [N, 3*H*D]
        qkv = qkv.reshape(N, self.num_heads, 3 * self.head_dim)
        Q, K, _ = jnp.split(qkv, 3, axis=-1)          # [N, H, D] each

        adj = self._to_dense(graph.senders, graph.receivers, N)
        d_k = Q.shape[-1]

        scores = jnp.einsum("nhd,mhd->nhm", Q, K) / jnp.sqrt(d_k)  # [N, H, N]

        # adjacency mask
        scores = jnp.where(adj[:, None, :] > 0.0, scores, -1e9)

        if node_mask is not None:
            key_mask = 1.0 - node_mask
            scores = scores + key_mask[None, None, :] * -1e9

        attn = jax.nn.softmax(scores, axis=-1)        # [N, H, N]
        return attn

    def __repr__(self):
        return (
            f"GraphAttentionLayer("
            f"in_features={self.in_features}, "
            f"head_dim={self.head_dim}, num_heads={self.num_heads})"
        )

class L2WeightedNetChargeProjector(eqx.Module):
    """
    Enforce per-graph net charge via L2-weighted projection.
    For each graph g (over REAL nodes only):
        delta_g = sum_i q_i - Q_g
        alpha_g = delta_g / sum_i q_i^2
        q_i' = q_i - pm_i * q_i * alpha_g

        where pm_i is the pad mask (1 for real atoms, 0 for pads).
    Usage:
        q_adj = reserve(graph, q_raw, pad_mask=pad_mask)
    Args:
        graph: jraph.GraphsTuple (batched or single)
        q_raw: [N] or [N,1] raw per-node scalars (charges before projection)
        pad_mask (optional):
            - [N] with 1 for real atoms, 0 for pads, OR
            - [B, P] (will be flattened). If omitted:
                * for single, unpadded graphs -> all ones
                * for general batched graphs -> falls back to graph.n_node (treats all nodes as real)
                  (pass pad_mask when using padded graphs to exclude pads)
    Returns:
        q_proj: [N] per-node charges after exact per-graph mean-shift.
    """

    eps: float = 0.0  # kept for API symmetry; not used

    def __call__(
        self,
        graph: jraph.GraphsTuple,
        q_raw: jnp.ndarray,
        pad_mask: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        # --- normalize shapes ---
        if q_raw.ndim == 2 and q_raw.shape[-1] == 1:
            q = q_raw.squeeze(-1)
        else:
            q = q_raw  # [N]

        N = q.shape[0]

        # --- fetch per-graph net charges Q ---
        if graph.globals is None:
            raise ValueError(
                "graph.globals must contain per-graph net charges (shape [B] or [B, ...])."
            )
        ggl = graph.globals
        if ggl is None:
            raise ValueError("graph.globals must contain per-graph net charges.")
        Q_full = ggl.reshape(-1)  # shape [G], where G could be B or 2B

        # If we see [real, dummy, real, dummy, ...] with dummy zeros, collapse to B
        if (Q_full.shape[0] % 2 == 0) and jnp.all(jnp.isclose(Q_full[1::2], 0.0)):
            Q = Q_full[::2]  # keep only real-graph charges
        else:
            Q = Q_full  # already [B]

        B = int(Q.shape[0])

        # --- build/flatten pad mask and batch ids ---
        # Preferred path: user supplies pad_mask from the dataloader (shape [B,P] -> flattened).
        if pad_mask is not None:
            pm = pad_mask
            if pm.ndim == 2:
                pm = pm.reshape(-1)
            if pm.shape[0] != N:
                raise ValueError(f"pad_mask length {pm.shape[0]} != N {N}")
            # With a fixed padded_nodes P, the ordering is [item0 (len=P), item1 (len=P), ...]
            # So batch ids are simply 0..B-1 repeated P times.
            if N % B != 0:
                raise ValueError(
                    "Cannot infer per-example block size from (N, B). Provide a valid pad_mask."
                )
            P = N // B
            batch_ids = jnp.repeat(jnp.arange(B, dtype=jnp.int32), P)  # [N]
        else:
            # Fallback:
            # If single graph (common in inference) -> treat all nodes as real.
            if int(graph.n_node.shape[0]) == 1:
                pm = jnp.ones((N,), dtype=jnp.float32)
                batch_ids = jnp.zeros((N,), dtype=jnp.int32)
            else:
                # Multi-graph fallback using n_node: treat every node as real.
                # (Recommended: pass pad_mask in training to ignore padded positions.)
                pm = jnp.ones((N,), dtype=jnp.float32)
                # Build per-node batch ids from n_node
                batch_ids = jnp.repeat(
                    jnp.arange(graph.n_node.shape[0], dtype=jnp.int32),
                    graph.n_node.astype(jnp.int32),
                )
                # If there are extra “dummy graphs” from padding, this still works:
                # they’ll each get their own (often zero-length) segment.
                # Q must have the same B as real graphs; if not, user should pass pad_mask.

                # If sizes disagree (rare), make a best effort by truncating/expanding batch_ids to N.
                if batch_ids.shape[0] != N:
                    batch_ids = (
                        batch_ids[:N]
                        if batch_ids.shape[0] > N
                        else jnp.pad(
                            batch_ids,
                            (0, N - batch_ids.shape[0]),
                            constant_values=(
                                batch_ids[-1] if batch_ids.size > 0 else 0,
                            ),
                        )
                    )

        # --- per-graph sums and counts over REAL nodes only ---
        sums = jraph.segment_sum(q * pm, batch_ids, B)  # [B]
        counts = jraph.segment_sum(pm, batch_ids, B)  # [B]
        counts = jnp.maximum(counts, 1.0)  # avoid div by zero

        # --- mean-shift per graph: subtract (sum - Q)/count from real nodes only ---
        shift = (sums - Q) / counts  # [B]
        q_proj = q - shift[batch_ids] * pm  # keep pads unchanged
        return q_proj


class L1WeightedNetChargeProjector(eqx.Module):
    """Enforce per-graph net charge via L1-weighted projection.

    For each graph g (over REAL nodes only):
      delta_g = sum_i q_i - Q_g
      alpha_g = delta_g / sum_i |q_i|
      q_i' = q_i - pm_i * |q_i| * alpha_g

    Args:
      eps: small numeric for safe division.

    Call:
      q_proj = layer(graph, q_raw, pad_mask)
        graph: jraph.GraphsTuple (batched or single; may include dummy graphs)
        q_raw: [N] or [N,1]
        pad_mask: [N] with 1 for real atoms, 0 for pads
    """

    eps: float = 1e-12

    def __call__(
        self,
        graph: jraph.GraphsTuple,
        q_raw: jnp.ndarray,
        pad_mask: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        # ----- normalize q shape -----
        squeezed = False
        if q_raw.ndim == 2 and q_raw.shape[-1] == 1:
            q = q_raw.squeeze(-1)
            squeezed = True
        elif q_raw.ndim == 1:
            q = q_raw
        N = q.shape[0]

        # ----- Extract Q [B] -----
        Q_full = graph.globals.reshape(-1)
        if Q_full.shape[0] % 2 == 0 and jnp.allclose(Q_full[1::2], 0.0):
            Q = Q_full[::2]
        else:
            Q = Q_full
        B = int(Q.shape[0])

        # ----- Build batch_ids using node_graph_idx -----
        batch_ids = node_graph_idx(graph)  # [N], JIT-friendly

        # ----- mask -----
        pm = pad_mask if pad_mask is not None else jnp.ones((N,), dtype=jnp.float32)

        # ----- compute alpha_g = (sum q - Q) / sum |q|  (mask-aware) -----
        sum_q = jraph.segment_sum(q * pm, batch_ids, B)  # [B]
        sum_abs = jraph.segment_sum(jnp.abs(q) * pm, batch_ids, B)  # [B]
        sum_abs_safe = jnp.where(sum_abs > 0.0, sum_abs, 1.0)  # avoid div-by-zero
        delta = sum_q - Q  # [B]
        alpha = delta / sum_abs_safe  # [B]

        # ----- apply node-wise correction -----
        q_proj = q - pm * jnp.abs(q) * alpha[batch_ids]

        # return in same shape as input
        return q_proj[:, None] if squeezed else q_proj


class LearnedAttentionChargeReadout(eqx.Module):
    """Learned attention-based readout for per-node charges with exact per-graph constraint.
    For each graph g (over REAL nodes only):
      delta_g = sum_i q_i - Q_g
      w_i = softmax_j (a^T h_j)  (sums to 1 over real nodes j in g)
      q_i' = q_i - w_i * delta_g
    where h_j are node embeddings, a is a learned vector, and Q_g is the target net charge.
    Usage:
      q_adj = layer(graph, h, pad_mask=pad_mask)
    Args:
      d_model: dimensionality of node embeddings h.
      out_dim: output dimensionality (use 1 for charges).
    Call:
        graph: jraph.GraphsTuple (batched or single; may include dummy graphs)
        h: [N, d_model] node embeddings (e.g., from your GNN trunk)
        pad_mask (optional):
            - [N] with 1 for real atoms, 0 for pads (flattened across batch)
            If omitted, treats all nodes as real
    Returns:
      q_adj: [N, out_dim] per-node charges after exact per-graph correction.
    """

    d_model: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    q_proj: eqx.nn.Linear
    w_proj: eqx.nn.Linear
    eps: float = eqx.field(static=True, default=1e-12)

    def __init__(
        self,
        d_model: int,
        out_dim: int = 1,
        key: jax.random.PRNGKey = jax.random.PRNGKey(0),
    ):
        object.__setattr__(self, "d_model", d_model)
        object.__setattr__(self, "out_dim", out_dim)
        object.__setattr__(self, "eps", 1e-12)
        k1, k2 = jax.random.split(key)
        self.q_proj = eqx.nn.Linear(d_model, out_dim, key=k1)
        self.w_proj = eqx.nn.Linear(d_model, 1, key=k2)

    def __call__(
        self,
        graph: jraph.GraphsTuple,
        h: jnp.ndarray,
        pad_mask: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        # ---- shapes ----
        N = h.shape[0]  # total nodes including padding

        # ---- Q: extract target net charges [B] ----
        Q_full = graph.globals.reshape(-1)

        Q = Q_full

        B = int(Q.shape[0])

        # ---- Build batch_ids using node_graph_idx -----
        batch_ids = node_graph_idx(graph)  # [N]

        # ---- mask: [N] with 1=real, 0=padding ----
        if pad_mask is not None:
            pm = pad_mask.astype(jnp.bool_)  # [N] boolean mask
        else:
            # No mask provided: treat all as real (for inference/single-graph cases)
            pm = jnp.ones((N,), dtype=jnp.bool_)

        pmf = pm.astype(h.dtype)  # float version for multiplication

        # ---- Channel 1: h -> q_raw ----
        q_lin = jax.vmap(self.q_proj)(h)  # [N, out_dim]

        # Zero out padded positions
        q_lin = q_lin * pmf[:, None]  # [N, out_dim]

        # Sum charges over real nodes only per graph
        sum_q = jraph.segment_sum(q_lin.sum(-1), batch_ids, B)  # [B]
        delta = sum_q - Q  # [B]

        # ---- Channel 2: h -> logits -> w (masked softmax over real nodes) ----
        w_logits = jax.vmap(self.w_proj)(h).squeeze(-1)  # [N]
        w = _segment_softmax(
            w_logits, batch_ids, B, mask=pm
        )  # [N], sums to 1 on real nodes

        # ---- Projection: q' = q - w * δ_g   ----
        q_adj = q_lin - (w * delta[batch_ids])[:, None]  # [N, out_dim]

        # Zero out padding in output 
        q_adj = q_adj * pmf[:, None]

        return q_adj


if __name__ == "__main__":
    pass
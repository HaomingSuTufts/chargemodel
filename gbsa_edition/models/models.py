# define the GNN for the charge model
import jax
import jax.numpy as jnp
import jraph
import equinox as eqx
from typing import Callable, List, Union, Optional

try:
    from .layers import (
        GCNConv,
        GATv2Conv,
        GraphAttentionLayer,
        L2WeightedNetChargeProjector,
        L1WeightedNetChargeProjector,
        LearnedAttentionChargeReadout,
    )
except ImportError:
    from layers import (
        GCNConv,
        GATv2Conv,
        GraphAttentionLayer,
        L2WeightedNetChargeProjector,
        L1WeightedNetChargeProjector,
        LearnedAttentionChargeReadout,
    )


class ChargeGNN(eqx.Module):
    """Graph Neural Network for charge prediction."""

    num_layers: int
    node_dim: int
    edge_dim: int
    hidden_dim: int
    out_dim: int
    eps: float = 1e-6
    nn: Callable = eqx.nn.Linear
    embedding: eqx.nn.Linear
    layers: List[GCNConv]
    charge_reserve: Optional[eqx.Module] = LearnedAttentionChargeReadout

    def __init__(
        self,
        num_layers: int,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        out_dim: int,
        key: jax.random.PRNGKey,
    ):
        """Initialize the GNN with the specified parameters."""
        self.num_layers = num_layers
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.eps = 1e-6

        # Initialize layers
        key, *subkeys = jax.random.split(key, num_layers + 3)
        self.embedding = eqx.nn.Linear(
            node_dim, hidden_dim, key=subkeys[0]
        )  # Node feature embedding
        self.layers: List[GCNConv] = [
            GCNConv(feature_units=hidden_dim, key=subkeys[i + 1])
            for i in range(num_layers)
        ]
        self.nn = eqx.nn.Linear(hidden_dim, out_dim, key=subkeys[-2])
        self.charge_reserve = LearnedAttentionChargeReadout(
            d_model=hidden_dim, key=subkeys[-1]
        )

    def __call__(self, graph: jraph.GraphsTuple, mask=None) -> jraph.GraphsTuple:
        """Forward pass through the GNN."""
        # Embed node features
        x = jax.vmap(self.embedding)(graph.nodes)
        x = jax.nn.gelu(x)  # Apply GELU activation
        # Iterate through GNN layers
        for layer in self.layers:
            x = layer(graph, x)
        # Apply final linear layer
        # x = jax.vmap(self.nn)(x)  # [N, out_dim]
        if self.charge_reserve is not None:
            if mask is None:
                mask = jnp.ones((graph.nodes.shape[0],))  # All atoms valid

            x = self.charge_reserve(graph, x, mask)  # Apply charge reserve
        graph = graph._replace(nodes=x)  # Update graph nodes with new features
        return graph


class ChargeGNNV2(eqx.Module):
    """Graph Neural Network for charge prediction."""

    num_layers: int
    node_dim: int
    edge_dim: int
    hidden_dim: int
    out_dim: int
    eps: float = 1e-6
    nn: Callable = eqx.nn.Linear
    embedding: eqx.nn.Linear
    layers: List[GCNConv]
    charge_reserve: Optional[eqx.Module] = LearnedAttentionChargeReadout

    def __init__(
        self,
        num_layers: int,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        out_dim: int,
        key: jax.random.PRNGKey,
    ):
        """Initialize the GNN with the specified parameters."""
        self.num_layers = num_layers
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.eps = 1e-6

        # Initialize layers
        key, *subkeys = jax.random.split(key, num_layers + 3)
        self.embedding = eqx.nn.Linear(
            node_dim, hidden_dim, key=subkeys[0], use_bias=False
        )  # Node feature embedding
        self.layers: List[GCNConv] = [
            GCNConv(feature_units=hidden_dim, key=subkeys[i + 1])
            for i in range(num_layers)
        ]
        self.nn = eqx.nn.Linear(hidden_dim, out_dim, key=subkeys[-2])
        self.charge_reserve = LearnedAttentionChargeReadout(
            d_model=hidden_dim, key=subkeys[-1]
        )

    def __call__(self, graph: jraph.GraphsTuple, mask=None) -> jraph.GraphsTuple:
        """Forward pass through the GNN."""
        # Embed node features
        x = jax.vmap(self.embedding)(graph.nodes)
        x = jax.nn.gelu(x)  # Apply GELU activation
        # Iterate through GNN layers
        for layer in self.layers:
            x = layer(graph, x)
        # Apply final linear layer
        # x = jax.vmap(self.nn)(x)  # [N, out_dim]
        if self.charge_reserve is not None:
            if mask is None:
                mask = jnp.ones((graph.nodes.shape[0],))  # All atoms valid

            x = self.charge_reserve(graph, x, mask)  # Apply charge reserve
        graph = graph._replace(nodes=x)  # Update graph nodes with new features
        return graph


class ChargeGAT(eqx.Module):
    """Graph Neural Network for charge prediction."""

    num_layers: int
    node_dim: int
    edge_dim: int
    hidden_dim: int
    num_heads: int
    out_dim: int
    eps: float = 1e-6
    nn: Callable = eqx.nn.Linear
    embedding: eqx.nn.Linear
    layers: List[GATv2Conv]
    charge_reserve: Optional[eqx.Module] = LearnedAttentionChargeReadout

    def __init__(
        self,
        num_layers: int,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_heads: int,
        out_dim: int,
        key: jax.random.PRNGKey,
    ):
        """Initialize the GNN with the specified parameters."""
        self.num_layers = num_layers
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.eps = 1e-6

        # Initialize layers
        key, *subkeys = jax.random.split(key, num_layers + 3)
        self.embedding = eqx.nn.Linear(
            node_dim, hidden_dim, key=subkeys[0], use_bias=False
        )  # Node feature embedding
        self.layers: List[GATv2Conv] = [
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                key=subkeys[i + 1],
            )
            for i in range(num_layers)
        ]
        self.nn = eqx.nn.Linear(hidden_dim, out_dim, key=subkeys[-2])
        self.charge_reserve = LearnedAttentionChargeReadout(
            d_model=hidden_dim, key=subkeys[-1]
        )

    def __call__(self, graph: jraph.GraphsTuple, mask=None) -> jraph.GraphsTuple:
        """Forward pass through the GNN."""
        # Embed node features
        x = jax.vmap(self.embedding)(graph.nodes)
        x = jax.nn.gelu(x)  # Apply GELU activation
        # Iterate through GNN layers
        for layer in self.layers:
            x = layer(graph, x)
            x = jax.nn.gelu(x)
        # Apply final linear layer
        # x = jax.vmap(self.nn)(x)  # [N, out_dim]
        if self.charge_reserve is not None:
            if mask is None:
                mask = jnp.ones((graph.nodes.shape[0],))  # All atoms valid

            x = self.charge_reserve(graph, x, mask)  # Apply charge reserve
        graph = graph._replace(nodes=x)  # Update graph nodes with new features
        return graph


class ChargeAttention(eqx.Module):
    """Graph Neural Network for charge prediction."""

    num_layers: int
    node_dim: int
    edge_dim: int
    hidden_dim: int
    num_heads: int
    out_dim: int
    eps: float = 1e-6
    nn: Callable = eqx.nn.Linear
    embedding: eqx.nn.Linear
    layers: List[GraphAttentionLayer]
    charge_reserve: Optional[eqx.Module] = LearnedAttentionChargeReadout

    def __init__(
        self,
        num_layers: int,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_heads: int,
        out_dim: int,
        key: jax.random.PRNGKey,
    ):
        """Initialize the GNN with the specified parameters."""
        self.num_layers = num_layers
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.eps = 1e-6

        # Initialize layers
        key, *subkeys = jax.random.split(key, num_layers + 3)
        self.embedding = eqx.nn.Linear(
            node_dim, hidden_dim, key=subkeys[0], use_bias=False
        )  # Node feature embedding
        self.layers: List[GraphAttentionLayer] = [
            GraphAttentionLayer(
                in_features=hidden_dim,
                n_hidden=hidden_dim,
                num_heads=num_heads,
                key=subkeys[i + 1],
            )
            for i in range(num_layers)
        ]
        self.nn = eqx.nn.Linear(hidden_dim, out_dim, key=subkeys[-2])
        self.charge_reserve = LearnedAttentionChargeReadout(
            d_model=hidden_dim, key=subkeys[-1]
        )

    def __call__(self, graph: jraph.GraphsTuple, mask=None) -> jraph.GraphsTuple:
        """Forward pass through the GNN."""
        # Embed node features
        x = jax.vmap(self.embedding)(graph.nodes)
        x = jax.nn.gelu(x)  # Apply GELU activation
        # Iterate through GNN layers
        for layer in self.layers:
            x = layer(x, graph, mask)
        # Apply final linear layer
        # x = jax.vmap(self.nn)(x)  # [N, out_dim]
        if self.charge_reserve is not None:
            if mask is None:
                mask = jnp.ones((graph.nodes.shape[0],))  # All atoms valid

            x = self.charge_reserve(graph, x, mask)  # Apply charge reserve
        graph = graph._replace(nodes=x)  # Update graph nodes with new features
        return graph


if __name__ == "__main__":
    ...

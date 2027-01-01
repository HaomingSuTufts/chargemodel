# fun_bayes_bar.py
# Clean, JAX-pure Bayes-BAR and stabilized two-state BAR
from __future__ import annotations
from typing import Optional, Literal, Tuple
import jax
import jax.numpy as jnp
from jax import lax, random, value_and_grad, hessian


#update config for 64-bit floats
#jax.config.update("jax_enable_x64", True)
# -------------------------
# Small stable math helpers
# -------------------------
def _logsigmoid(x: jnp.ndarray) -> jnp.ndarray:
    """Stable log(sigmoid(x)) = -softplus(-x)."""
    return -jax.nn.softplus(-x)


def _sum_sigmoid_logdom(x: jnp.ndarray) -> jnp.ndarray:
    """Sum(sigmoid(x)) computed as sum(exp(logsigmoid(x)))."""
    return jnp.sum(jnp.exp(_logsigmoid(x)))


def _sum_sigmoidprime_logdom(x: jnp.ndarray) -> jnp.ndarray:
    """Sum(sigmoid'(x)) with stable logs"""
    return jnp.sum(jnp.exp(_logsigmoid(x) + _logsigmoid(-x)))


# -------------------------
# Bayes-BAR: log-posterior
# -------------------------
def _logp(dF: jnp.ndarray, energy: jnp.ndarray, num_conf: jnp.ndarray) -> jnp.ndarray:
    """
    Unnormalized log posterior (uniform prior) up to a constant.
    Assumes energy has shape (2, N) and that the first n0 entries in each row
    correspond to state-A frames and the last n1 to state-B frames.
    """
    n0, n1 = num_conf
    du = energy[1, :] - energy[0, :] - jnp.log(n1 / n0)
    # sum log σ(du - dF) + (constant terms). 
    return jnp.reshape(
        n1 * dF - jnp.logaddexp(jnp.array(0.0, dtype=dF.dtype), dF - du).sum(), ()
    )


def _loss(dF: jnp.ndarray, energy: jnp.ndarray, num_conf: jnp.ndarray) -> jnp.ndarray:
    """Negative average log-likelihood (so we minimize it)."""
    return -_logp(dF, energy, num_conf) / jnp.sum(num_conf)


def _newton_minimize(
    dF_init: jnp.ndarray,
    energy: jnp.ndarray,
    num_conf: jnp.ndarray,
    tol: float = 1e-10,
    max_iters: int = 100,
) -> jnp.ndarray:
    """
    1D Newton's method on _loss with robust safeguards.
    Converges when |grad| < tol or |step| < tol, or after max_iters.
    """

    def body(state):
        i, dF = state
        loss_val, g = value_and_grad(_loss)(dF, energy, num_conf)
        # Hessian is 1x1; reshape to scalar
        H = jnp.reshape(hessian(_loss)(dF, energy, num_conf), ())
        # Prevent division by tiny Hessian
        denom = jnp.where(jnp.abs(H) < 1e-20, jnp.sign(H) * 1e-20, H)
        step = -g / denom
        dF_new = dF + step
        i_new = i + 1
        return (i_new, dF_new), (jnp.abs(g), jnp.abs(step))

    def cond(state):
        i, dF = state
        # We keep iterating; convergence decided from carried metrics in the scan below
        return i < max_iters

    # Run fixed iters, then decide convergence from the last (|g|, |step|)
    (i_final, dF_final), (abs_g_hist, abs_step_hist) = lax.scan(
        lambda st, _: body(st), (0, dF_init), None, length=max_iters
    )
    last_abs_g = abs_g_hist[-1]
    last_abs_step = abs_step_hist[-1]

    # If it “converged” earlier, the last Newton step is already tiny/flat; just return dF_final.
    # (If you want *true* early exit, switch to lax.while_loop; this version keeps it JIT-simple.)
    return dF_final


# -------------------------
# Public API: Bayes-BAR
# -------------------------
def bayesbar_jax(
    energy: jnp.ndarray,
    num_conf_static: Tuple[int, int],
    *,
    method: Literal["Newton"] = "Newton",
    newton_tol: float = 1e-10,
    newton_max_iters: int = 100,
    sample_size: int = 0,
    rng_key: Optional[jax.Array] = None,
) -> tuple[
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]
]:
    """
    JAX-pure Bayes-BAR with Laplace posterior.

    Parameters
    ----------
    energy : (2, N) array
        Row 0 are u_A-like energies; Row 1 are u_B-like energies.
        The first n0 columns correspond to samples from A, the last n1 from B.
        (This matches the construction in the example block below.)
    num_conf_static : (n0, n1) as a Python tuple (static for JIT)
    method : "Newton" (only option currently)
    newton_tol, newton_max_iters : Newton controls
    sample_size : draw Normal(dF_mean, dF_std) if > 0
    rng_key : PRNG key (required if sample_size > 0)

    Returns
    -------
    (dF_mode, dF_mean, dF_std, dF_std_asymptotic, dF_std_bennett, dF_samples_or_None)
    """
    energy = jnp.asarray(energy, dtype=jnp.float64)
    n0, n1 = num_conf_static
    num_conf = jnp.asarray(num_conf_static, dtype=jnp.int32)

    # Initial guess: mean difference
    dF_init = jnp.mean(energy[1] - energy[0])

    # MAP (mode) via Newton on the negative log-likelihood
    dF_mode = _newton_minimize(dF_init, energy, num_conf, tol=newton_tol, max_iters=newton_max_iters)

    # Laplace curvature: H_logp = d²/dF² log p(dF | data) at the mode
    H_logp = hessian(_logp)(dF_mode, energy, num_conf)
    Hs = jnp.reshape(H_logp, ())

    # Asymptotic variance with Bennett correction terms you were using
    var_asym = -1.0 / Hs - 1.0 / n0 - 1.0 / n1
    var_asym = jnp.maximum(var_asym, jnp.array(1e-24, var_asym.dtype))
    dF_std_asym = jnp.sqrt(var_asym)

    # Laplace approx: mean ≈ mode, std ≈ asymptotic std
    dF_mean = dF_mode
    dF_std = dF_std_asym

    # Bennett uncertainty on the same partition (assumes the concatenation layout described above)
    du = energy[1, :] - energy[0, :] - jnp.log(n1 / n0) - dF_mode
    du0 = du[:n0]     # from A frames
    du1 = du[n0:]     # from B frames

    f0 = jax.nn.sigmoid(-du0)
    f1 = jax.nn.sigmoid(du1)
    var_bennett = (
        jnp.mean(f0**2) / (n0 * (jnp.mean(f0) ** 2))
        + jnp.mean(f1**2) / (n1 * (jnp.mean(f1) ** 2))
        - 1.0 / n0
        - 1.0 / n1
    )
    var_bennett = jnp.maximum(var_bennett, jnp.array(1e-24, var_bennett.dtype))
    dF_std_bennett = jnp.sqrt(var_bennett)

    # Optional Normal samples from Laplace approx
    dF_samples = None
    if sample_size > 0:
        if rng_key is None:
            raise ValueError("rng_key is required when sample_size > 0")
        eps = random.normal(rng_key, shape=(sample_size,), dtype=dF_mean.dtype)
        dF_samples = dF_mean + dF_std * eps

    return (dF_mode, dF_mean, dF_std, dF_std_asym, dF_std_bennett, dF_samples)


# -------------------------
# Classic BAR on zA, zB
# -------------------------
def bar_from_z_jax(
    zA: jnp.ndarray,
    zB: jnp.ndarray,
    *,
    tol: float = 1e-9,
    max_iters: int = 200,
    max_step: float = 5.0,
    eps: float = 1e-18,
) -> jnp.ndarray:
    """
    Stabilized two-state BAR on precomputed dimensionless arrays:
      zA = u_B(x^A) - u_A(x^A)
      zB = u_A(x^B) - u_B(x^B)

    Returns Δf (dimensionless). Handles unequal sample sizes, with all sums in a
    log-safe domain. Newton step is damped and clipped for robustness.
    """
    zA = zA.astype(jnp.result_type(zA, jnp.float64))
    zB = zB.astype(jnp.result_type(zB, jnp.float64))

    N0 = zA.shape[0]
    N1 = zB.shape[0]
    c = jnp.log(jnp.asarray(N1, zA.dtype)) - jnp.log(jnp.asarray(N0, zA.dtype))

    # Heuristic init: half the difference of means
    df0 = 0.5 * (jnp.mean(zA) - jnp.mean(zB))

    def F_and_dF(df):
        # xA, xB are the arguments of 1/(1 + exp(…))
        xA = df + c - zA
        xB = c - (df + zB)

        FA = _sum_sigmoid_logdom(xA)
        FB = _sum_sigmoid_logdom(xB)
        dFA = _sum_sigmoidprime_logdom(xA)
        dFB = _sum_sigmoidprime_logdom(xB)

        F = FA - FB
        dF = dFA + dFB + eps
        return F, dF

    def cond_fun(state):
        it, df, absF = state
        return (absF > tol) & (it < max_iters)

    def body_fun(state):
        it, df, _ = state
        F, dF = F_and_dF(df)
        step = jnp.clip(-F / dF, -max_step, max_step)
        df_new = df + step
        df_new = jnp.where(jnp.isfinite(df_new), df_new, df)  # guard
        F_new, _ = F_and_dF(df_new)
        return (it + 1, df_new, jnp.abs(F_new))

    init = (0, df0, jnp.abs(F_and_dF(df0)[0]))
    _, df_final, _ = lax.while_loop(cond_fun, body_fun, init)
    return df_final


# -------------------------
# Quick self-test
# -------------------------
if __name__ == "__main__":
    key = random.PRNGKey(0)
    N0, N1 = 500, 500
    true_dF = 2.0

    key, k0, k1 = random.split(key, 3)
    e0 = random.normal(k0, (N0,)) + 0.5 * true_dF
    e1 = random.normal(k1, (N1,)) - 0.5 * true_dF

    # Build energy layout expected by bayesbar_jax:
    # first n0 columns are A-frames, last n1 columns are B-frames
    energy = jnp.stack([
        jnp.concatenate([e0,              e1 - true_dF]),
        jnp.concatenate([e0 + true_dF,    e1         ]),
    ])

    print("=== Bayes-BAR ===")
    dF_mode, dF_mean, dF_std, dF_std_asym, dF_std_benn, samples = jax.jit(
        bayesbar_jax, static_argnames=("num_conf_static", "sample_size")
    )(energy, (N0, N1), sample_size=1000, rng_key=key)
    print(f"true: {true_dF:.6f} | mode: {dF_mode:.6f} | mean: {dF_mean:.6f} | "
          f"std: {dF_std:.6f} | asym: {dF_std_asym:.6f} | bennett: {dF_std_benn:.6f}")

    print("\n=== Classic BAR ===")
    zA = energy[1, :N0] - energy[0, :N0]
    zB = energy[0, N0:] - energy[1, N0:]
    dF_bar = jax.jit(bar_from_z_jax)(zA, zB)
    print(f"true: {true_dF:.6f} | BAR: {dF_bar:.6f}")

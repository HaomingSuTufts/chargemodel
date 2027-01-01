# bar_uncertainty.py
# Sampling uncertainty for two-state BAR estimates, shared by the explicit-
# solvent validation (explicit_solvent/validate_full_md_single_molecule.py) and
# the implicit-solvent one (evaluate/evaluate_implicit_uncertainty.py), so both
# report the same error bars computed the same way:
#   - statistical inefficiency g of each state's reduced-work series (frames
#     are correlated; BAR's error assumes independent samples)
#   - BayesBAR (bayesmbar package) posterior std on frames subsampled every
#     ceil(g) -- the primary error bar; also its asymptotic std
#   - a circular block bootstrap of the classic BAR estimate
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

try:
    from fun_bayes_bar import bar_from_z_jax
except ImportError:  # imported as gbsa_edition.bar_uncertainty
    from gbsa_edition.fun_bayes_bar import bar_from_z_jax  # type: ignore


def statistical_inefficiency(x: np.ndarray, mintime: int = 3) -> float:
    """
    g = 1 + 2 Σ_t (1 - t/N) C(t), summed until the normalized autocorrelation
    C(t) first drops to <= 0 (after `mintime` lags) -- the same estimator as
    pymbar.timeseries.statistical_inefficiency. Number of effectively
    independent samples is N/g.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    dx = x - x.mean()
    var = float(np.dot(dx, dx)) / n
    if n < 2 or var == 0.0:
        return 1.0
    g = 1.0
    for t in range(1, n - 1):
        c = float(np.dot(dx[: n - t], dx[t:])) / ((n - t) * var)
        if c <= 0.0 and t > mintime:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(g, 1.0)


def block_bootstrap_std(
    zA: np.ndarray, zB: np.ndarray, block: int, n_rep: int = 200, seed: int = 0
) -> float:
    """
    Circular block bootstrap of the BAR Δf, resampling each state's frames in
    blocks of `block` so within-block correlation is preserved. Not FastMBAR's
    bootstrap: it seeds every replicate from int(time()*1000), so replicates
    solved within the same millisecond reuse one resample and the std collapses
    toward 0 (0.0006 vs 0.03 kcal/mol analytic on CC(C)C, job 4547950).
    """
    rng = np.random.default_rng(seed)

    def resample(z):
        n = z.size
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        return z[idx]

    bar = jax.jit(bar_from_z_jax)
    dfs = [float(bar(jnp.asarray(resample(zA)), jnp.asarray(resample(zB))))
           for _ in range(n_rep)]
    return float(np.std(dfs, ddof=1))


def bar_uncertainty(zA: np.ndarray, zB: np.ndarray) -> dict:
    """
    BAR Δf(A→B) uncertainty (dimensionless, kT units) from the reduced work
    values zA = u_B(x^A) - u_A(x^A), zB = u_A(x^B) - u_B(x^B).
    """
    from bayesmbar import BayesBAR

    def energy(za, zb):
        # Only u_B - u_A matters to BAR: row 0 = u_A = 0, row 1 = u_B - u_A,
        # A-frames first, then B-frames (bayesmbar's layout).
        return np.stack([np.zeros(za.size + zb.size), np.concatenate([za, -zb])])

    gA, gB = statistical_inefficiency(zA), statistical_inefficiency(zB)
    sA, sB = int(np.ceil(gA)), int(np.ceil(gB))
    zA_d, zB_d = zA[::sA], zB[::sB]

    full = BayesBAR(energy(zA, zB), np.array([zA.size, zB.size]), sample_size=0)
    decor = BayesBAR(energy(zA_d, zB_d), np.array([zA_d.size, zB_d.size]), sample_size=0)
    block = max(sA, sB)
    return {
        "g_A": gA, "g_B": gB,
        "n_eff_A": zA.size / gA, "n_eff_B": zB.size / gB,
        "df_bayesbar_mean": float(full.DeltaF_mean),
        "df_std_asymptotic_all_frames": float(full._dF_std_asymptotic),
        "df_bayesbar_mean_decorrelated": float(decor.DeltaF_mean),
        "df_std_asymptotic_decorrelated": float(decor._dF_std_asymptotic),
        "df_std_posterior_decorrelated": float(decor.DeltaF_std),
        "df_std_block_bootstrap": block_bootstrap_std(zA, zB, block),
        "bootstrap_block_size": block,
    }

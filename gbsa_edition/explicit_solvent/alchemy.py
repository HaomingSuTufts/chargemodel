# explicit_solvent/alchemy.py
# Alchemical decoupling of a solute from explicit water: the solute-solvent
# interactions are switched off in steps (electrostatics, then softcore
# Lennard-Jones). Intramolecular interactions stay on in every window, so no
# vacuum leg is needed and dG_hyd = -dG_decouple.
from __future__ import annotations

import itertools

import numpy as np
import openmm as mm
from openmm import unit as u

KB = 0.0083144621  # kJ/(mol K)
PV_KJMOL_PER_BAR_NM3 = 0.0602214076  # 1 bar * 1 nm^3 * N_A in kJ/mol

LAMBDA_ELEC = "lambda_electrostatics"
LAMBDA_STERICS = "lambda_sterics"

_ELEC = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
_STERICS = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5,
            0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]


def decoupling_schedule() -> list[tuple[float, float]]:
    """31 windows (lambda_electrostatics, lambda_sterics), fully coupled first."""
    return [(e, 1.0) for e in _ELEC] + [(0.0, s) for s in _STERICS]


def make_decoupled_system(system: mm.System, n_solute: int, softcore_alpha: float = 0.5) -> mm.System:
    """Copy of a PME system whose first `n_solute` atoms (the solute) are coupled
    to the water through the global parameters lambda_electrostatics and
    lambda_sterics (both 1 = fully coupled)."""
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    solute = range(n_solute)

    # Make every solute-solute pair an exception with its full parameters:
    # exceptions ignore lambda.
    excluded = {tuple(sorted(nb.getExceptionParameters(k)[:2])) for k in range(nb.getNumExceptions())}
    par = [nb.getParticleParameters(i) for i in solute]
    for i, j in itertools.combinations(solute, 2):
        if (i, j) not in excluded:
            (qi, si, ei), (qj, sj, ej) = par[i], par[j]
            nb.addException(i, j, qi * qj, 0.5 * (si + sj), u.sqrt(ei * ej))
            excluded.add((i, j))

    n = system.getNumParticles()
    lj = [nb.getParticleParameters(i) for i in range(n)]
    sigma = np.array([p[1].value_in_unit(u.nanometer) for p in lj])
    epsilon = np.array([p[2].value_in_unit(u.kilojoule_per_mole) for p in lj])

    # Electrostatics: solute charge = lambda * q. Solute LJ leaves NonbondedForce.
    nb.addGlobalParameter(LAMBDA_ELEC, 1.0)
    for i in solute:
        q = lj[i][0].value_in_unit(u.elementary_charge)
        nb.setParticleParameters(i, 0.0, sigma[i], 0.0)
        if q != 0.0:
            nb.addParticleParameterOffset(LAMBDA_ELEC, i, q, 0.0, 0.0)

    # Solute-water LJ with a softcore.
    sc = mm.CustomNonbondedForce(
        f"{LAMBDA_STERICS}*4*epsilon*x*(x - 1.0);"
        f"x = 1.0/(softcore_alpha*(1.0 - {LAMBDA_STERICS}) + (r/sigma)^6);"
        "sigma = 0.5*(sigma1 + sigma2); epsilon = sqrt(epsilon1*epsilon2)"
    )
    sc.addGlobalParameter(LAMBDA_STERICS, 1.0)
    sc.addGlobalParameter("softcore_alpha", softcore_alpha)
    sc.addPerParticleParameter("sigma")
    sc.addPerParticleParameter("epsilon")
    for i in range(n):
        sc.addParticle([sigma[i], epsilon[i]])
    for i, j in excluded:
        sc.addExclusion(i, j)
    sc.addInteractionGroup(list(solute), range(n_solute, n))
    sc.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    sc.setCutoffDistance(nb.getCutoffDistance())
    sc.setUseSwitchingFunction(nb.getUseSwitchingFunction())
    sc.setSwitchingDistance(nb.getSwitchingDistance())
    sc.setUseLongRangeCorrection(nb.getUseDispersionCorrection())
    system.addForce(sc)
    return system


def set_window(context: mm.Context, window: tuple[float, float]) -> None:
    context.setParameter(LAMBDA_ELEC, window[0])
    context.setParameter(LAMBDA_STERICS, window[1])


def reduced_potentials(context: mm.Context, windows, current, temperature_K: float,
                       pressure_bar: float = 1.0) -> np.ndarray:
    """u_k = (U_k + pV) / kT of the current configuration in every window; restores `current`."""
    box = context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
    pv = pressure_bar * box * PV_KJMOL_PER_BAR_NM3
    out = []
    for window in windows:
        set_window(context, window)
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        out.append((energy.value_in_unit(u.kilojoule_per_mole) + pv) / (KB * temperature_K))
    set_window(context, current)
    return np.array(out)

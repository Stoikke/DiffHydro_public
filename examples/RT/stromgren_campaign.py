"""Reproducible Stromgren validation campaign.

This is the maintained Stromgren runner.  It executes either the historical
``original`` flux configuration or the corrected, isolated-block
configuration with exactly the same physical and numerical parameters.

The analytic comparison uses the volume-equivalent ionized radius

    R_V = [3 / (4 pi) int x_HII dV]^(1/3),

because the analytic solution follows directly from the number of ionized
atoms.  ``R50`` (the x_HII=0.5 contour) and its directional components are
reported separately as resolution-sensitive shape diagnostics.

Examples
--------
Run the two variants with identical parameters::

    for variant in original corrected; do
      CUDA_VISIBLE_DEVICES='' python examples/RT/stromgren_campaign.py \
        --variant "$variant" --n 32 --tend-rec 0.10 --rsla 0.02 --cfl 0.10 \
        --output "validation_results/stromgren/${variant}_N32"
    done
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import diffhydro as dh
from diffhydro.equationmanager_radiative_transf_no_chat_copy import EquationManager as EquationManagerRT
from diffhydro.physics import hydrogen_chemistry as hchem
from diffhydro.physics.fraction_xHII import HydrogenPhotoChemistryForce
from diffhydro.physics.radiative_transfer_fixed import StellarRadiationForce
from diffhydro.units import CodeUnits
from diffhydro.utils.diagnostics.stromgren import (
    directional_radius_50,
    relative_axis_asymmetry,
    volume_equivalent_radius,
)


GAMMA = 5.0 / 3.0
N_H_CGS = 1.0e-3
T_K = 1.0e4
Q_PHOT_S = 5.0e48


class StateBlockFlux:
    """Apply a flux only to its block in the RT+hydro state tensor."""

    def __init__(self, base_flux: Any, state_slice: slice, legacy_accumulator: bool) -> None:
        self.base_flux = base_flux
        self.state_slice = state_slice
        self.legacy_accumulator = legacy_accumulator
        self.dx_o = base_flux.dx_o

    def flux(self, state: Any, axis: int, params: Any, accumulator: Any) -> Any:
        block = state[self.state_slice]
        # The historical runner passed the full-state accumulator into a
        # block-local flux.  The corrected path gives it a local zero block;
        # this removes accidental cross-block coupling if a flux uses that
        # argument in a future solver implementation.
        local_accumulator = accumulator if self.legacy_accumulator else jnp.zeros_like(block)
        local = self.base_flux.flux(block, axis, params, local_accumulator)
        return jnp.zeros_like(state).at[self.state_slice].set(local)

    def timestep(self, state: Any) -> Any:
        return self.base_flux.timestep(state[self.state_slice])


class ZeroFlux:
    """Fixed-density gas required by the classical Iliev Test-1 solution."""

    def __init__(self, dx: float) -> None:
        self.dx_o = dx

    def flux(self, state: Any, axis: int, params: Any, accumulator: Any) -> Any:
        return jnp.zeros_like(state)

    def timestep(self, state: Any) -> Any:
        return jnp.inf


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--variant", choices=("original", "corrected"), required=True)
    result.add_argument("--n", type=int, default=32, help="cubic grid resolution")
    result.add_argument("--tend-rec", type=float, default=0.10, help="end time in recombination times")
    result.add_argument("--rsla", type=float, default=2.0e-2, help="reduced light speed / c")
    result.add_argument("--cfl", type=float, default=0.10)
    result.add_argument("--snapshots", type=int, default=12)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--no-plot", action="store_true")
    return result


def _json_number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.n < 8:
        raise ValueError("--n must be at least 8")
    if not (0.0 < args.rsla <= 1.0):
        raise ValueError("--rsla must be in (0, 1]")
    if args.tend_rec <= 0.0 or args.cfl <= 0.0:
        raise ValueError("--tend-rec and --cfl must be positive")

    alpha_b = float(hchem.alpha_B_HII_cgs(T_K))
    radius_stromgren = (3.0 * Q_PHOT_S / (4.0 * np.pi * alpha_b * N_H_CGS**2)) ** (1.0 / 3.0)
    t_rec = 1.0 / (alpha_b * N_H_CGS)
    box_cgs = 4.0 * radius_stromgren / 1.4
    dx_cgs = box_cgs / args.n
    c_red_cgs = args.rsla * hchem.C_LIGHT_CGS
    units = CodeUnits.from_config(
        {"length": f"{dx_cgs} cm", "mass": f"{N_H_CGS * hchem.MH_CGS * dx_cgs**3} g", "velocity": f"{c_red_cgs} cm/s"},
        {"gamma": GAMMA, "mu": 1.0},
    )
    dt_code = args.cfl / 3.0
    n_steps = int(math.ceil((args.tend_rec * t_rec / units.T_cgs) / dt_code))
    center = args.n // 2

    eq_rt = EquationManagerRT(light_speed=1.0, mesh_shape=(args.n,) * 3, eps=1e-30, debug=False)
    eq_hydro = dh.EquationManager(
        gamma=GAMMA, n_cons=6, passive_names=("x_HII",), mesh_shape=(args.n,) * 3, eps=1e-30
    )

    if args.variant == "original":
        rt_riemann = dh.HLL_Radiative_transfer_Local(eq_rt, dh.signal_speed_Rusanov)
        legacy_accumulator = True
    else:
        rt_riemann = dh.LaxFriedrichs_Radiative_transfer(eq_rt, dh.signal_speed_Rusanov)
        legacy_accumulator = False
    rt_flux = StateBlockFlux(
        dh.ConvectiveFlux_Radiative_transfer(eq_rt, rt_riemann, dh.PLM(limiter="VANLEER"), dx=1.0),
        slice(0, eq_rt.n_cons),
        legacy_accumulator=legacy_accumulator,
    )
    stellar = StellarRadiationForce(
        dx=1.0,
        injection_mode="stromgren",
        stromgren_rate=Q_PHOT_S * units.T_cgs,
        injection_momentum=False,
        injection_geometry="radial_3D",
        gaussian_star=True,
        eq=eq_rt,
        hydro_eq=eq_hydro,
        cu=units,
        chemistry=False,
    )
    chemistry = HydrogenPhotoChemistryForce(
        stellar,
        case="B",
        collisional=False,
        max_frac=0.9,
        include_heating=False,
        include_cooling=False,
        fixed_temperature_K=T_K,
    )
    simulation = dh.hydro(
        n_super_step=n_steps + 2,
        fluxes=[ZeroFlux(1.0), rt_flux],
        forces=[stellar, chemistry],
        dx=1.0,
        max_dt=dt_code,
    )

    rho_code = N_H_CGS * hchem.MH_CGS / units.rho_cgs
    pressure_code = N_H_CGS * hchem.KB_CGS * T_K / units.P_cgs
    state = jnp.zeros((eq_rt.n_cons + eq_hydro.n_cons, args.n, args.n, args.n), dtype=jnp.float64)
    state = state.at[4].set(rho_code)
    state = state.at[8].set(pressure_code / (GAMMA - 1.0))
    params = {
        "star_masses": jnp.array([1.0]),
        "star_ages": jnp.array([0.0]),
        "star_metallicities": jnp.array([0.02]),
        "star_positions": jnp.array([[center, center, center]], dtype=jnp.int32),
    }

    @jax.jit
    def advance(current_state: Any, current_params: Any, start: Any, count: Any) -> tuple[Any, Any]:
        def body(index: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
            return simulation._hydrostep(start + index, carry, dt_code)

        return jax.lax.fori_loop(0, count, body, (current_state, current_params))

    snapshots = max(1, min(args.snapshots, n_steps))
    boundaries = np.linspace(0, n_steps, snapshots + 1, dtype=int)[1:]
    previous = 0
    history: list[dict[str, float]] = []
    for boundary in boundaries:
        count = int(boundary - previous)
        state, params = advance(state, params, jnp.asarray(previous), jnp.asarray(count))
        previous = int(boundary)
        x_hii = np.asarray(chemistry.view.xHII(state), dtype=np.float64)
        time_s = previous * dt_code * units.T_cgs
        rv = volume_equivalent_radius(x_hii, dx_cgs)
        analytic = radius_stromgren * (-np.expm1(-time_s / t_rec)) ** (1.0 / 3.0)
        history.append(
            {
                "step": float(previous),
                "time_s": time_s,
                "time_over_trec": time_s / t_rec,
                "radius_volume_cm": rv,
                "radius_analytic_cm": analytic,
                "relative_error": abs(rv - analytic) / max(analytic, np.finfo(float).tiny),
                "xHII_max": float(x_hii.max()),
            }
        )

    x_final = np.asarray(chemistry.view.xHII(state), dtype=np.float64)
    rv = volume_equivalent_radius(x_final, dx_cgs)
    r50 = directional_radius_50(x_final, dx_cgs, (center, center, center))
    r50_mean = float(np.nanmean(r50)) if np.isfinite(r50).any() else float("nan")
    metrics = {
        "variant": args.variant,
        "backend": jax.default_backend(),
        "n": args.n,
        "rsla": args.rsla,
        "cfl": args.cfl,
        "n_steps": n_steps,
        "tend_rec_requested": args.tend_rec,
        "tend_rec_reached": history[-1]["time_over_trec"],
        "stromgren_radius_cm": radius_stromgren,
        "reference_radius_definition": "volume_equivalent_integral_xHII",
        "reference_radius_cm": rv,
        "r50_definition": "mean of linearly interpolated x_HII=0.5 crossings on +/- coordinate axes",
        "r50_cm": _json_number(r50_mean),
        "rx50_cm": _json_number(r50[0]),
        "ry50_cm": _json_number(r50[1]),
        "rz50_cm": _json_number(r50[2]),
        "relative_axis_asymmetry": _json_number(relative_axis_asymmetry(r50)),
        "final_relative_error_volume_radius": history[-1]["relative_error"],
        "mean_relative_error_volume_radius": float(np.mean([row["relative_error"] for row in history])),
        "front_speed_margin_at_one_cell": c_red_cgs / (Q_PHOT_S / (4.0 * np.pi * dx_cgs**2 * N_H_CGS)),
        "static_gas": True,
        "isothermal": True,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")
    np.savez_compressed(
        args.output / "final_state.npz",
        x_HII=x_final,
        photon_density_cgs=np.asarray(chemistry.view.photon_density_cgs(state)),
    )

    if not args.no_plot:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        times = np.array([row["time_over_trec"] for row in history])
        radii = np.array([row["radius_volume_cm"] / radius_stromgren for row in history])
        analytic = np.array([row["radius_analytic_cm"] / radius_stromgren for row in history])
        axes[0].plot(times, analytic, "k-", label="analytic")
        axes[0].plot(times, radii, "o--", label=f"{args.variant}, N={args.n}")
        axes[0].set(xlabel=r"t / t_rec", ylabel=r"R_V / R_S", title="Reference radius")
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        extent = [-box_cgs / (2.0 * 3.085677581e18), box_cgs / (2.0 * 3.085677581e18)] * 2
        image = axes[1].imshow(x_final[:, :, center].T, origin="lower", vmin=0.0, vmax=1.0, cmap="magma", extent=extent)
        axes[1].set(xlabel="x [pc]", ylabel="y [pc]", title=r"Final $x_{HII}$")
        axes[1].set_aspect("equal")
        figure.colorbar(image, ax=axes[1], label=r"$x_{HII}$")
        figure.tight_layout()
        figure.savefig(args.output / "stromgren.png", dpi=150)
        plt.close(figure)

    return metrics


def main() -> None:
    args = parser().parse_args()
    metrics = run(args)
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()

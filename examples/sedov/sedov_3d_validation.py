"""Run and archive the 3-D Sedov blast validation with visual diagnostics.

Run from the repository root with the project GPU environment::

    XLA_PYTHON_CLIENT_PREALLOCATE=false \
      python examples/sedov/sedov_3d_validation.py \
      --n 100 --steps 100 --output validation_results/raw/2026-11-24/sedov_3d_N100

The run evolves the point-explosion initial condition from ``sedov``. It is
distinct from ``test_shapes_MOL`` in ``tests/test_sedov.py``, which uses a
Gaussian thermal blob. Snapshots are written during the compiled solve; plots
and GIFs are generated afterwards from those snapshots and the final state.
Default JAX backend selection keeps the CPU device available for callbacks
while selecting CUDA for the simulation.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import diffhydro as dh
from diffhydro.prob_gen import sedov


ENERGY = 1.0e7
AMBIENT_DENSITY = 0.1
GAMMA = 5.0 / 3.0
VARIABLES = ("density", "pressure", "speed", "total_energy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100, help="cells per dimension")
    parser.add_argument("--steps", type=int, default=100, help="hydrodynamic steps")
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument(
        "--limiter",
        choices=("KOREN", "MINMOD", "SUPERBEE", "VANALBADA", "VANLEER", "MC"),
        default="SUPERBEE",
        help="MUSCL3 slope limiter",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("validation_results/raw/sedov_3d_N100"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove and replace the requested output directory",
    )
    return parser.parse_args()


def primitive_fields(state: np.ndarray) -> dict[str, np.ndarray]:
    rho = state[0]
    momentum = state[1:4]
    safe_rho = np.maximum(rho, np.finfo(np.float64).tiny)
    speed = np.sqrt(np.sum(momentum**2, axis=0)) / safe_rho
    kinetic = 0.5 * np.sum(momentum**2, axis=0) / safe_rho
    pressure = (GAMMA - 1.0) * (state[4] - kinetic)
    return {
        "density": rho,
        "pressure": pressure,
        "speed": speed,
        "total_energy": state[4],
    }


def radial_profile(
    field: np.ndarray, bins: int, center: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = [np.arange(n, dtype=np.float64) for n in field.shape]
    x, y, z = np.meshgrid(*coordinates, indexing="ij")
    radius = np.sqrt(
        (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2
    )
    max_radius = np.sqrt(
        sum(
            max(source, size - 1 - source) ** 2
            for source, size in zip(center, field.shape)
        )
    )
    bin_edges = np.linspace(0.0, max_radius, bins + 1)
    labels = np.clip(np.digitize(radius.ravel(), bin_edges) - 1, 0, bins - 1)
    sums = np.bincount(labels, weights=field.ravel(), minlength=bins)
    counts = np.bincount(labels, minlength=bins)
    means = np.divide(sums, counts, out=np.full(bins, np.nan), where=counts > 0)
    return 0.5 * (bin_edges[:-1] + bin_edges[1:]), means


def centered_isotropy_score(field: np.ndarray, center: tuple[int, int]) -> float:
    """Measure 2-D angular isotropy around the actual Sedov injection cell."""
    nx, ny = field.shape
    x = np.arange(nx, dtype=np.float64) - center[0]
    y = np.arange(ny, dtype=np.float64) - center[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    radius = np.sqrt(X**2 + Y**2)
    theta = (np.arctan2(Y, X) + 2.0 * np.pi) % (2.0 * np.pi)
    baseline = float(np.median(field))
    threshold = baseline + 0.1 * (float(np.max(field)) - baseline)
    mask = field >= threshold
    edges = np.linspace(0.0, 2.0 * np.pi, 37)
    radii = [
        np.percentile(radius[(theta >= lo) & (theta < hi) & mask], 95)
        for lo, hi in zip(edges[:-1], edges[1:])
        if np.any((theta >= lo) & (theta < hi) & mask)
    ]
    if len(radii) < 3:
        return float("inf")
    return float(np.std(radii) / (np.mean(radii) + 1.0e-12))


def trilinear_sample(field: np.ndarray, point: np.ndarray) -> float:
    lower = np.floor(point).astype(int)
    fraction = point - lower
    result = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                offset = np.array((i, j, k))
                index = np.minimum(lower + offset, np.asarray(field.shape) - 1)
                weight = np.prod(np.where(offset, fraction, 1.0 - fraction))
                result += float(field[tuple(index)]) * float(weight)
    return result


def density_shell_radius(
    density: np.ndarray,
    source_center: tuple[int, int, int],
    direction: tuple[float, float, float],
    threshold: float,
) -> float:
    unit_direction = np.asarray(direction, dtype=np.float64)
    unit_direction /= np.linalg.norm(unit_direction)
    max_radius = min(
        (size - 1 - source if component > 0 else source) / abs(component)
        for size, source, component in zip(density.shape, source_center, unit_direction)
        if component != 0
    )
    radii = np.arange(0.0, max_radius + 1.0e-12, 0.25)
    values = np.array(
        [
            trilinear_sample(density, np.asarray(source_center) + unit_direction * radius)
            for radius in radii
        ]
    )
    shocked = radii[values > threshold]
    return float(shocked[-1]) if shocked.size else 0.0


def save_figures(
    initial: dict[str, np.ndarray],
    snapshots: list[tuple[int, dict[str, np.ndarray]]],
    final: dict[str, np.ndarray],
    output: Path,
    source_center: tuple[int, int, int],
) -> tuple[dict[str, float], list[dict[str, float]]]:
    n = final["density"].shape[0]
    center = source_center
    steps = [0] + [step for step, _ in snapshots]
    fields_by_step = [initial] + [fields for _, fields in snapshots]
    isotropy = {
        name: centered_isotropy_score(
            final[name][:, center[1], :], (center[0], center[2])
        )
        for name in ("density", "pressure")
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, name in zip(axes.flat, VARIABLES):
        image = ax.imshow(
            np.asarray(final[name][:, :, center[2]]).T,
            origin="lower",
            cmap="magma" if name != "speed" else "viridis",
        )
        ax.set(
            title=f"Final {name}, z={center[2]} (source cell)",
            xlabel="x cell",
            ylabel="y cell",
        )
        fig.colorbar(image, ax=ax, label=name)
    fig.suptitle(f"3-D Sedov blast, N={n}, final step")
    fig.savefig(output / "sedov_final_slices.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, name in zip(axes.flat, VARIABLES):
        initial_slice = np.asarray(initial[name][:, :, center[2]]).T
        final_slice = np.asarray(final[name][:, :, center[2]]).T
        if name in {"density", "pressure", "total_energy"}:
            floor = max(float(np.nanmax(final_slice)) * 1.0e-12, np.finfo(float).tiny)
            image = ax.imshow(
                np.log10(np.maximum(final_slice, floor))
                - np.log10(np.maximum(initial_slice, floor)),
                origin="lower",
                cmap="coolwarm",
            )
            label = "log10(final / initial)"
        else:
            image = ax.imshow(final_slice - initial_slice, origin="lower", cmap="coolwarm")
            label = "final - initial"
        ax.set(title=f"Change in {name}", xlabel="x cell", ylabel="y cell")
        fig.colorbar(image, ax=ax, label=label)
    fig.suptitle(f"3-D Sedov blast changes, N={n}")
    fig.savefig(output / "sedov_change_slices.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    sample_indices = sorted(
        set(np.linspace(0, len(steps) - 1, min(5, len(steps)), dtype=int))
    )
    for ax, name in zip(axes.flat, VARIABLES):
        for index in sample_indices:
            step, fields = steps[index], fields_by_step[index]
            radii, values = radial_profile(fields[name], n // 2, center)
            ax.plot(radii, values, label=f"step {step}")
        ax.set(title=f"Radial mean: {name}", xlabel="radius [cells]", ylabel=name)
        if name != "speed":
            ax.set_yscale("symlog", linthresh=max(float(np.nanmax(np.abs(values))) * 1e-4, 1e-30))
        ax.grid(alpha=0.25)
        ax.legend(fontsize="small", ncol=2)
    fig.suptitle(f"Radial profiles through the Sedov blast, N={n}")
    fig.savefig(output / "sedov_radial_profiles.png", dpi=180)
    plt.close(fig)

    with (output / "radial_profile_final.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["radius_cells", *VARIABLES])
        final_profiles = {
            name: radial_profile(final[name], n // 2, center)[1] for name in VARIABLES
        }
        radii = radial_profile(final["density"], n // 2, center)[0]
        for idx, radius in enumerate(radii):
            writer.writerow([radius, *(final_profiles[name][idx] for name in VARIABLES)])

    for name in VARIABLES:
        frames_dir = output / "frames" / name
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_paths: list[Path] = []
        all_values = [
            np.asarray(fields[name][:, :, center[2]]) for fields in fields_by_step
        ]
        if name in {"density", "pressure", "total_energy"}:
            positive = [array[array > 0] for array in all_values]
            floor = min(float(values.min()) for values in positive if values.size)
            transformed = [np.log10(np.maximum(array, floor)) for array in all_values]
        else:
            transformed = all_values
        low = min(float(np.nanmin(array)) for array in transformed)
        high = max(float(np.nanmax(array)) for array in transformed)
        for (step, _), array in zip(zip(steps, fields_by_step), transformed):
            fig, ax = plt.subplots(figsize=(6, 5))
            image = ax.imshow(
                array.T,
                origin="lower",
                cmap="magma" if name != "speed" else "viridis",
                vmin=low,
                vmax=high if high > low else low + 1.0,
            )
            ax.set(title=f"{name}, step {step}", xlabel="x cell", ylabel="y cell")
            fig.colorbar(image, ax=ax, label=f"log10({name})" if name != "speed" else name)
            fig.tight_layout()
            path = frames_dir / f"step_{step:04d}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            frame_paths.append(path)
        images = [Image.open(path).convert("P") for path in frame_paths]
        images[0].save(
            output / f"sedov_{name}.gif",
            save_all=True,
            append_images=images[1:],
            duration=180,
            loop=0,
        )
        for image in images:
            image.close()

    volume = 1.0 / n**3
    evolution: list[dict[str, float]] = []
    for step, fields in zip(steps, fields_by_step):
        evolution.append(
            {
                "step": int(step),
                "density_isotropy": centered_isotropy_score(
                    fields["density"][:, center[1], :], (center[0], center[2])
                ),
                "pressure_isotropy": centered_isotropy_score(
                    fields["pressure"][:, center[1], :], (center[0], center[2])
                ),
                "mass": float(np.sum(fields["density"]) * volume),
                "total_energy": float(np.sum(fields["total_energy"]) * volume),
                "density_min": float(np.min(fields["density"])),
                "density_max": float(np.max(fields["density"])),
                "pressure_min": float(np.min(fields["pressure"])),
                "pressure_max": float(np.max(fields["pressure"])),
                "speed_max": float(np.max(fields["speed"])),
            }
        )
    with (output / "evolution_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evolution[0]))
        writer.writeheader()
        writer.writerows(evolution)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    evolution_steps = [row["step"] for row in evolution]
    axes[0, 0].plot(evolution_steps, [row["mass"] for row in evolution], "o-")
    axes[0, 0].set(title="Total mass", xlabel="step", ylabel="mass")
    axes[0, 1].plot(evolution_steps, [row["total_energy"] for row in evolution], "o-")
    axes[0, 1].set(title="Total energy", xlabel="step", ylabel="energy")
    axes[1, 0].plot(
        evolution_steps, [row["density_isotropy"] for row in evolution], "o-", label="density"
    )
    axes[1, 0].plot(
        evolution_steps, [row["pressure_isotropy"] for row in evolution], "o-", label="pressure"
    )
    axes[1, 0].axhline(0.15, color="black", linestyle="--", label="test threshold 0.15")
    axes[1, 0].set(
        title="Central-slice isotropy",
        xlabel="step",
        ylabel="std(radius) / mean(radius)",
    )
    axes[1, 0].legend()
    axes[1, 1].plot(evolution_steps, [row["speed_max"] for row in evolution], "o-")
    axes[1, 1].set(title="Maximum speed", xlabel="step", ylabel="speed")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle("Sedov run diagnostics")
    fig.savefig(output / "sedov_evolution.png", dpi=180)
    plt.close(fig)
    return isotropy, evolution


def main() -> None:
    args = parse_args()
    if args.n < 8 or args.steps < 1 or args.snapshot_every < 1:
        raise ValueError("--n must be >=8; --steps and --snapshot-every must be positive")
    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {args.output}; choose another path or pass --overwrite"
            )
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    snapshot_dir = args.output / "snapshots"

    n = args.n
    eq = dh.EquationManager(gamma=GAMMA)
    eq.mesh_shape = [n, n, n]
    eq.cfl = 0.1
    eq.box_size = (1.0, 1.0, 1.0)
    dx = eq.box_size[0] / n
    riemann = dh.HLLC(equation_manager=eq, signal_speed=dh.signal_speed_Rusanov)
    flux = dh.ConvectiveFlux(
        eq, riemann, dh.MUSCL3(limiter=args.limiter), dx=dx
    )
    simulation = dh.hydro(
        n_super_step=args.steps,
        fluxes=[flux],
        use_mol=True,
        snapshot_every=args.snapshot_every,
        snapshot_dir=str(snapshot_dir),
        snapshot_prefix="sedov",
        dx=dx,
    )
    initial_state, characteristic_time = sedov(ENERGY, AMBIENT_DENSITY, eq)
    initial_host = np.asarray(initial_state)
    source_center = tuple(
        int(index) for index in np.unravel_index(np.argmax(initial_host[4]), initial_host[4].shape)
    )
    initial = primitive_fields(initial_host)
    params: dict[str, Any] = {}

    print(
        f"Backend={jax.default_backend()} devices={jax.devices()} "
        f"grid={n}^3 steps={args.steps} snapshot_every={args.snapshot_every}"
    )
    print(f"Initial energy={ENERGY:.8e}; characteristic_time={float(characteristic_time):.8e}")
    final_device, _, dt_history = simulation.evolve_with_callbacks(initial_state, params)
    jax.block_until_ready(final_device)
    final_state = np.asarray(final_device)
    dt_host = np.asarray(dt_history, dtype=np.float64)
    final = primitive_fields(final_state)

    snapshot_files = sorted(snapshot_dir.glob("sedov_step_*_device_0.npy"))
    snapshots: list[tuple[int, dict[str, np.ndarray]]] = []
    for path in snapshot_files:
        step = int(path.name.split("_step_")[1].split("_")[0]) + 1
        snapshots.append((step, primitive_fields(np.load(path))))
    if not snapshots or snapshots[-1][0] != args.steps:
        snapshots.append((args.steps, final))

    isotropy, evolution = save_figures(initial, snapshots, final, args.output, source_center)
    volume = 1.0 / n**3
    initial_mass = float(np.sum(initial_host[0]) * volume)
    final_mass = float(np.sum(final_state[0]) * volume)
    initial_energy = float(np.sum(initial_host[4]) * volume)
    final_energy = float(np.sum(final_state[4]) * volume)
    metrics = {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "grid": [n, n, n],
        "source_cell_index": list(source_center),
        "source_offset_from_geometric_center_cells": [
            source_center[axis] - (n - 1) / 2.0 for axis in range(3)
        ],
        "steps_requested": args.steps,
        "steps_completed": int(np.count_nonzero(dt_host)),
        "snapshot_every": args.snapshot_every,
        "snapshot_count": len(snapshots),
        "energy_injected": ENERGY,
        "ambient_density": AMBIENT_DENSITY,
        "gamma": GAMMA,
        "limiter": args.limiter,
        "dx": dx,
        "cfl": 0.1,
        "characteristic_time": float(characteristic_time),
        "simulated_time": float(np.sum(dt_host)),
        "dt_min": float(np.min(dt_host[dt_host > 0])),
        "dt_max": float(np.max(dt_host)),
        "mass_initial": initial_mass,
        "mass_final": final_mass,
        "relative_mass_change": (final_mass - initial_mass) / initial_mass,
        "energy_initial": initial_energy,
        "energy_final": final_energy,
        "relative_energy_change": (final_energy - initial_energy) / initial_energy,
        "density_min_final": float(np.min(final["density"])),
        "pressure_min_final": float(np.min(final["pressure"])),
        "pressure_max_final": float(np.max(final["pressure"])),
        "speed_max_final": float(np.max(final["speed"])),
        "isotropy_density": isotropy["density"],
        "isotropy_pressure": isotropy["pressure"],
        "isotropy_threshold": 0.15,
        "isotropy_pass": isotropy["density"] < 0.15,
        "density_shell_threshold": 1.1 * AMBIENT_DENSITY,
        "density_shell_radius_axis_cells": density_shell_radius(
            final["density"], source_center, (1.0, 0.0, 0.0), 1.1 * AMBIENT_DENSITY
        ),
        "density_shell_radius_face_diagonal_cells": density_shell_radius(
            final["density"], source_center, (1.0, 1.0, 0.0), 1.1 * AMBIENT_DENSITY
        ),
        "density_shell_radius_body_diagonal_cells": density_shell_radius(
            final["density"], source_center, (1.0, 1.0, 1.0), 1.1 * AMBIENT_DENSITY
        ),
        "all_snapshots_finite": all(
            np.isfinite(array).all()
            for fields in [initial, *(fields for _, fields in snapshots)]
            for array in fields.values()
        ),
    }
    if not np.isfinite(final_state).all():
        raise FloatingPointError("Final Sedov state contains NaN or infinite values")
    if metrics["density_min_final"] <= 0.0 or metrics["pressure_min_final"] <= 0.0:
        raise FloatingPointError("Final Sedov density or pressure is non-positive")
    np.savez_compressed(args.output / "final_state.npz", state=final_state)
    np.save(args.output / "dt_history.npy", dt_host)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "run_parameters.json").write_text(
        json.dumps(
            {
                "grid": [n, n, n],
                "steps": args.steps,
                "snapshot_every": args.snapshot_every,
                "energy": ENERGY,
                "ambient_density": AMBIENT_DENSITY,
                "gamma": GAMMA,
                "limiter": args.limiter,
                "dx": dx,
                "cfl": 0.1,
                "initial_condition": "diffhydro.prob_gen.sedov",
                "method": f"MOL + HLLC(Rusanov speed) + MUSCL3({args.limiter})",
                "boundary": "NoBoundary (solver default)",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Visual and numeric results written to {args.output}")
    if not metrics["all_snapshots_finite"]:
        raise FloatingPointError("At least one Sedov snapshot has non-finite diagnostics")


if __name__ == "__main__":
    main()

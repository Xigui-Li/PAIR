"""Generate periodic Navier–Stokes data with Py2D or convert existing snapshots.

See docs/data.md for the pinned revision and storage estimates. Use a fresh
checkout for simulation. A full simulation integrates 10 million steps per IC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

EXPECTED_PY2D_REVISION = "443b30833babd852add00ddba269eeade3b6dc07"
EXPECTED_IC_SHA256 = {
    1: "8fa5b805d6301f94c6a910049a3d5d0f570e2ef828d59622bea1b5248f546c83",
    2: "84b8e21808d7aa3ea0165267fbe4cc98fe7a9e8aa4e16bd3a86649bd4753018a",
}

REYNOLDS = 5000.0
FKX = 0
FKY = 4
ALPHA = 0.1
BETA = 0
DNS_RESOLUTION = 512
TARGET_RESOLUTION = 256
SOLVER_DT = 1.0e-4
SAVE_INTERVAL = 0.05
TOTAL_TIME = 1000.0
TOTAL_FRAMES = 20_000
PART_SIZE = 2_000
DOMAIN_LENGTH = 2.0 * np.pi


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(repository: Path) -> str:
    process = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return process.stdout.strip()


def validate_py2d(py2d_root: Path, allow_revision_mismatch: bool) -> str:
    solver = py2d_root / "py2d/Py2D_solver.py"
    if not solver.is_file():
        raise FileNotFoundError(f"Py2D solver not found at {solver}")
    revision = git_revision(py2d_root)
    if revision != EXPECTED_PY2D_REVISION and not allow_revision_mismatch:
        raise RuntimeError(
            f"Py2D revision is {revision}, expected {EXPECTED_PY2D_REVISION}; "
            "pass --allow-revision-mismatch only for an intentional audit"
        )
    for ic, expected in EXPECTED_IC_SHA256.items():
        path = py2d_root / f"data/ICs/NX{DNS_RESOLUTION}/{ic}.mat"
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"IC{ic} hash mismatch: {actual}, expected {expected}")
    return revision


def source_directory(py2d_root: Path, ic: int) -> Path:
    return (
        py2d_root
        / "results"
        / f"Re5000_fkx{FKX}fky{FKY}_r{ALPHA}_b{BETA}"
        / "NoSGS"
        / f"NX{DNS_RESOLUTION}"
        / f"dt{SOLVER_DT}_IC{ic}"
        / "data"
    )


def run_dns(py2d_root: Path, initial_conditions: list[int], frames: int) -> None:
    sys.path.insert(0, str(py2d_root))
    from py2d.Py2D_solver import Py2D_solver  # pylint: disable=import-error

    previous_directory = Path.cwd()
    os.chdir(py2d_root)
    try:
        for ic in initial_conditions:
            print(
                f"Running Py2D IC{ic}; this integrates {frames * SAVE_INTERVAL / SOLVER_DT:.0f} steps"
            )
            Py2D_solver(
                Re=REYNOLDS,
                fkx=FKX,
                fky=FKY,
                alpha=ALPHA,
                beta=BETA,
                NX=DNS_RESOLUTION,
                forcing_filter=None,
                SGSModel_string="NoSGS",
                eddyViscosityCoeff=0,
                dt=SOLVER_DT,
                dealias=True,
                saveData=True,
                tSAVE=SAVE_INTERVAL,
                tTotal=frames * SAVE_INTERVAL,
                readTrue=False,
                ICnum=ic,
                resumeSim=False,
            )
    finally:
        os.chdir(previous_directory)


def reconstruct_velocity(
    vorticity: np.ndarray, domain_length: float = DOMAIN_LENGTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``u, v, psi`` using the convention omega=-Laplacian(psi)."""
    height, width = vorticity.shape
    kx = 2.0 * np.pi * np.fft.fftfreq(width, d=domain_length / width)
    ky = 2.0 * np.pi * np.fft.fftfreq(height, d=domain_length / height)
    ky_grid, kx_grid = np.meshgrid(ky, kx, indexing="ij")
    wave_number_squared = kx_grid**2 + ky_grid**2
    wave_number_squared[0, 0] = 1.0

    omega_hat = np.fft.fft2(vorticity)
    psi_hat = omega_hat / wave_number_squared
    psi_hat[0, 0] = 0.0
    u_hat = 1j * ky_grid * psi_hat
    v_hat = -1j * kx_grid * psi_hat
    return (
        np.fft.ifft2(u_hat).real,
        np.fft.ifft2(v_hat).real,
        np.fft.ifft2(psi_hat).real,
    )


def validate_source(source: Path, frame_count: int) -> None:
    for frame in (1, frame_count):
        path = source / f"{frame}.mat"
        if not path.is_file():
            raise FileNotFoundError(f"missing Py2D snapshot {path}")
    first = loadmat(source / "1.mat")
    if first["Omega"].shape != (DNS_RESOLUTION, DNS_RESOLUTION):
        raise RuntimeError(f"unexpected DNS field shape {first['Omega'].shape}")


def write_part(
    source: Path,
    output_path: Path,
    frame_numbers: range,
    target_resolution: int,
) -> None:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"remove incomplete temporary file {temporary}")

    count = len(frame_numbers)
    with h5py.File(temporary, "w") as handle:
        vorticity_set = handle.create_dataset(
            "w",
            (count, target_resolution, target_resolution, 1),
            dtype=np.float64,
            chunks=(1, target_resolution, target_resolution, 1),
        )
        velocity_set = handle.create_dataset(
            "u",
            (count, target_resolution, target_resolution, 2),
            dtype=np.float64,
            chunks=(1, target_resolution, target_resolution, 2),
        )
        streamfunction_set = handle.create_dataset(
            "psi",
            (count, target_resolution, target_resolution, 1),
            dtype=np.float64,
            chunks=(1, target_resolution, target_resolution, 1),
        )
        time_set = handle.create_dataset("timestamp", (count,), dtype=np.float64)

        for local_index, frame in enumerate(frame_numbers):
            snapshot = loadmat(source / f"{frame}.mat")
            omega_high = np.asarray(snapshot["Omega"], dtype=np.float64)
            step_y = omega_high.shape[0] // target_resolution
            step_x = omega_high.shape[1] // target_resolution
            if omega_high.shape != (
                target_resolution * step_y,
                target_resolution * step_x,
            ):
                raise RuntimeError(
                    f"frame {frame} shape {omega_high.shape} is not divisible by "
                    f"target {target_resolution}"
                )
            omega_low = omega_high[::step_y, ::step_x]
            u_low, v_low, psi_low = reconstruct_velocity(omega_low)
            timestamp = float(np.asarray(snapshot["time"]).reshape(-1)[0])

            vorticity_set[local_index, :, :, 0] = omega_low
            velocity_set[local_index, :, :, 0] = u_low
            velocity_set[local_index, :, :, 1] = v_low
            streamfunction_set[local_index, :, :, 0] = psi_low
            time_set[local_index] = timestamp

            if (local_index + 1) % 100 == 0 or local_index + 1 == count:
                print(
                    f"  {output_path.name}: {local_index + 1}/{count}, "
                    f"source frame {frame}, t={timestamp:.6f}",
                    flush=True,
                )
    os.replace(temporary, output_path)


def convert_trajectory(
    source: Path,
    output_root: Path,
    ic: int,
    frame_count: int,
    part_size: int,
    target_resolution: int,
) -> list[Path]:
    validate_source(source, frame_count)
    output_directory = output_root / f"IC{ic}"
    output_directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for part_index, first_frame in enumerate(range(1, frame_count + 1, part_size)):
        stop = min(first_frame + part_size, frame_count + 1)
        path = output_directory / f"trajectory_IC{ic}_part{part_index:02d}.h5"
        write_part(source, path, range(first_frame, stop), target_resolution)
        outputs.append(path)
    return outputs


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("simulate", "convert", "all"), default="convert"
    )
    parser.add_argument(
        "--py2d-root",
        type=Path,
        default=project_root / "vendor/py2d",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "data/ns",
    )
    parser.add_argument("--ics", type=int, nargs="+", choices=(1, 2), default=[1, 2])
    parser.add_argument("--frames", type=int, default=TOTAL_FRAMES)
    parser.add_argument("--part-size", type=int, default=PART_SIZE)
    parser.add_argument("--target-resolution", type=int, default=TARGET_RESOLUTION)
    parser.add_argument("--allow-revision-mismatch", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py2d_root = args.py2d_root.resolve()
    output_root = args.output_root.resolve()
    manifest_path = output_root / "generation_manifest.json"
    if args.stage == "simulate":
        manifest_path = output_root / "simulation_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {manifest_path}")
    revision = validate_py2d(py2d_root, args.allow_revision_mismatch)
    if args.frames < 1 or args.frames > TOTAL_FRAMES:
        raise ValueError(f"--frames must lie in [1,{TOTAL_FRAMES}]")
    if args.part_size < 1:
        raise ValueError("--part-size must be positive")
    if args.target_resolution <= 0 or DNS_RESOLUTION % args.target_resolution:
        raise ValueError("target resolution must divide the DNS resolution")

    if args.stage in {"simulate", "all"}:
        for ic in args.ics:
            if source_directory(py2d_root, ic).parent.exists():
                raise FileExistsError(
                    f"IC{ic} results directory exists. Use --stage convert or a fresh checkout."
                )
        run_dns(py2d_root, args.ics, args.frames)

    outputs: dict[str, list[str]] = {}
    if args.stage in {"convert", "all"}:
        for ic in args.ics:
            paths = convert_trajectory(
                source_directory(py2d_root, ic),
                output_root,
                ic,
                args.frames,
                args.part_size,
                args.target_resolution,
            )
            outputs[f"IC{ic}"] = [str(path) for path in paths]

    manifest = {
        "py2d_root": str(py2d_root),
        "py2d_revision": revision,
        "initial_condition_sha256": {
            str(key): value for key, value in EXPECTED_IC_SHA256.items()
        },
        "configuration": {
            "Re": REYNOLDS,
            "fkx": FKX,
            "fky": FKY,
            "alpha": ALPHA,
            "beta": BETA,
            "dns_resolution": DNS_RESOLUTION,
            "target_resolution": args.target_resolution,
            "solver_dt": SOLVER_DT,
            "save_interval": SAVE_INTERVAL,
            "duration": args.frames * SAVE_INTERVAL,
            "dealias": True,
            "sgs_model": "NoSGS",
            "conversion": "point sampling, then target-grid spectral reconstruction",
        },
        "converted_frames": args.frames if outputs else 0,
        "outputs": outputs,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()

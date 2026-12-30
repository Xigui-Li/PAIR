"""Fetch the original public HDF5 files. Requires curl with HTTPS support."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def fetch(url, path, algorithm, expected):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    target = path if path.exists() else tmp
    if target == tmp:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "4",
                "--continue-at",
                "-",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
    digest = hashlib.new(algorithm)
    with target.open("rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch. Inspect {target} before retrying.")
    if target == tmp:
        tmp.replace(path)
    print("Verified", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["rd", "acoustic"])
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.task == "rd":
        fetch(
            "https://darus.uni-stuttgart.de/api/access/datafile/133017",
            args.root / "rd.h5",
            "md5",
            "b8d0b86064193195ddc30c33be5dc949",
        )
    else:
        info = json.loads(Path(__file__).with_name("acoustic.json").read_text())
        url = (
            "https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous/resolve/"
            + info["revision"]
        )
        for file, sha in info["files"].items():
            fetch(f"{url}/{file}", args.root / "acoustic" / file, "sha256", sha)

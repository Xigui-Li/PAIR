"""Rebuild the training tensor from the pinned PDEBench Parquet conversion."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from download import fetch


def trajectories(path):
    # The source-cell to (x, y) permutation is the identity for this revision.
    # Each channel contains 101 complete contiguous frames in C order.
    keys = ["Base_2_2/Zone/CellData/" + name for name in ["activator", "inhibitor"]]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1, columns=keys, use_threads=False
    ):
        fields = [
            batch.column(batch.schema.get_field_index(key))[0].values.to_numpy(
                zero_copy_only=False
            )
            for key in keys
        ]
        data = np.stack(fields, -1).reshape(101, 128, 128, 2).astype("f4")
        if not np.isfinite(data).all():
            raise ValueError(f"Invalid field in {path}")
        yield data


def main(root):
    output = root / "rd.h5"
    if output.exists():
        raise FileExistsError(output)
    info = json.loads(Path(__file__).with_name("rd.json").read_text())
    src = root / "rd_parquet"
    url = (
        "https://huggingface.co/datasets/Nionio/PDEBench_2D_diff-react/resolve/"
        + info["revision"]
    )
    for file, sha in info["files"].items():
        fetch(url + "/" + file, src / file, "sha256", sha)
    tmp = output.with_suffix(".h5.partial")
    with h5py.File(tmp, "x") as h:
        h.attrs["source_revision"] = info["revision"]
        a = h.create_dataset(
            "tensor",
            (1000, 101, 128, 128, 2),
            dtype="f4",
            chunks=(1, 1, 128, 128, 2),
            compression="lzf",
        )
        count = 0
        for file in sorted(info["files"]):
            for item in trajectories(src / file):
                a[count] = item
                if not np.array_equal(a[count], item):
                    raise ValueError(f"Round trip failed at {count}")
                count += 1
            print(count, "of 1000 trajectories")
        if count != 1000:
            raise ValueError(f"Expected 1000 trajectories, found {count}")
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    main(p.parse_args().root)

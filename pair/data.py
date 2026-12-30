"""Lazy physical fields. Each sample spans a contiguous window of one trajectory."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

STATS = json.loads(Path(__file__).with_name("stats.json").read_text())
EPOCHS = {"ns": 1000, "rd": 200, "acoustic": 100, "demo": 1}
CANDIDATES = {"rd": [10, 50, 100, 200], "acoustic": [10, 25, 50, 75, 100]}
HORIZONS = {"ns": 100, "rd": 99, "acoustic": 101, "demo": 4}


def rd_ids(split):
    ids = np.random.default_rng(20260909).permutation(1000)
    return np.sort(
        {"train": ids[:800], "valid": ids[800:900], "test": ids[900:]}[split]
    )


def generate_demo(path):
    """Small translated Taylor–Green vortices for offline CPU tests."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y = np.mgrid[:32, :32] * (2 * np.pi / 32)
    t = np.arange(9)[:, None, None] * 0.1
    with h5py.File(path, "x") as f:
        for i, split in enumerate(("train", "valid", "test")):
            a = x - 0.4 * t + i
            b = y - 0.2 * t - i / 2
            decay = np.exp(-0.02 * t)
            f[split] = np.stack(
                [
                    0.4 + decay * np.sin(a) * np.cos(b),
                    0.2 - decay * np.cos(a) * np.sin(b),
                ],
                -1,
            ).astype("f4")


def split_ns(root, split):
    ic = 2 if split == "test" else 1
    parts = range(1, 7) if split == "train" else (8, 9)
    paths = [root / f"IC{ic}/trajectory_IC{ic}_part{i:02}.h5" for i in parts]
    for path in paths:
        with h5py.File(path, "r") as h:
            if h["u"].shape != (2000, 256, 256, 2):
                raise ValueError(
                    f"Incomplete paper data in {path}. For a small run use demo."
                )
    return paths


class Windows(Dataset):
    """Returns normalized x [C,H,W] and dynamic targets [steps,C,H,W]."""

    def __init__(self, task, root, split):
        if split not in ("train", "valid", "test"):
            raise ValueError(split)
        self.task, self.split = task, split
        self.files = {}
        self.pid = None
        root = Path(root)
        self.steps = HORIZONS[task] if split == "test" else 1
        if task in STATS:
            self.mean = torch.tensor(STATS[task]["mean"])[:, None, None]
            self.std = torch.tensor(STATS[task]["std"])[:, None, None]
            if split == "valid":
                self.steps = 20
        if task == "ns":
            self.paths = split_ns(root, split)
            n = len(self.paths) * 2000
            self.starts = (
                np.linspace(0, n - 101, 100, dtype=int)
                if split == "test"
                else range(n - 1)
            )
            self.ids = [0]
        elif task == "demo":
            self.paths = [root]
            self.starts = range(9 - self.steps)
            self.ids = [0]
        elif task == "rd":
            self.paths = [root]
            self.ids = rd_ids(split)
            self.starts = {
                "train": range(1, 100),
                "valid": [1, 10, 30, 50],
                "test": [1],
            }[split]
            with h5py.File(root, "r") as h:
                if "tensor" in h:
                    if h["tensor"].shape != (1000, 101, 128, 128, 2):
                        raise ValueError("Expected PDEBench RD tensor")
                elif len(h) != 1000 or h["0000/data"].shape != (101, 128, 128, 2):
                    raise ValueError("Expected DaRUS file 133017")
        elif task == "acoustic":
            self.paths = sorted((root / "data" / split).glob("*.hdf5"))
            if len(self.paths) != (16 if split == "train" else 2):
                raise ValueError(f"Incomplete The Well split: {split}")
            self.ids = range(len(self.paths) * 100)
            self.starts = {"train": range(101), "valid": [0, 10, 30, 50], "test": [0]}[
                split
            ]
        else:
            raise ValueError(task)

    def __len__(self):
        return len(self.ids) * len(self.starts)

    def close(self):
        for f in self.files.values():
            f.close()
        self.files = {}

    def __getstate__(self):
        return dict(vars(self), files={}, pid=None)

    def file(self, k):
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        if k not in self.files:
            self.files[k] = h5py.File(self.paths[k], "r")
        return self.files[k]

    def fields(self, trajectory, start, stop):
        """Read unnormalized dynamic frames and optional static maps, channels last."""
        s = slice(start, stop)
        if self.task == "ns":
            chunks = []
            while start < stop:
                k, i = divmod(start, 2000)
                n = min(stop - start, 2000 - i)
                chunks.append(self.file(k)["u"][i : i + n])
                start += n
            return np.concatenate(chunks).astype("f4"), None
        if self.task == "demo":
            return self.file(0)[self.split][s], None
        if self.task == "rd":
            f = self.file(0)
            x = (
                f["tensor"][trajectory, s]
                if "tensor" in f
                else f[f"{trajectory:04d}/data"][s]
            )
            return x.astype("f4"), None
        k, i = divmod(trajectory, 100)
        f = self.file(k)
        p = f["t0_fields/pressure"][i, s]
        v = f["t1_fields/velocity"][i, s]
        maps = np.stack(
            [f["t0_fields/" + key][i] for key in ("density", "speed_of_sound")], -1
        )
        return np.concatenate([p[..., None], v], -1).astype("f4"), maps.astype("f4")

    def __getitem__(self, index):
        i, j = divmod(index, len(self.starts))
        start = int(self.starts[j])
        raw, maps = self.fields(int(self.ids[i]), start, start + self.steps + 1)
        y = torch.from_numpy(raw).permute(0, 3, 1, 2)
        if self.task in STATS:
            c = y.shape[1]
            y = (y - self.mean[:c]) / self.std[:c]
        x = y[0]
        if maps is not None:
            static = (
                torch.from_numpy(maps).permute(2, 0, 1) - self.mean[3:]
            ) / self.std[3:]
            x = torch.cat((x, static))
        return x, y[1:]

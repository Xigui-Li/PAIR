"""Plot four frames of a fixed trajectory in physical units."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Windows


def gallery(root, out):
    rows = [
        ("ns", "Navier–Stokes", "Velocity  $u$", 0, [0, 10, 50, 100]),
        ("rd", "Reaction–diffusion", "Activator  $u$", 0, [1, 11, 51, 100]),
        ("acoustic", "Acoustic scattering", "Pressure  $p$", 0, [0, 10, 50, 100]),
    ]
    fig = plt.figure(figsize=(10.8, 6.6))
    for row, (task, label, variable, ch, frames) in enumerate(rows):
        ds = Windows(task, root / ("rd.h5" if task == "rd" else task), "test")
        fields = [ds.fields(int(ds.ids[0]), t, t + 1)[0][0, ..., ch] for t in frames]
        ds.close()
        lim = np.max(np.abs(fields))
        print(task, "trajectory", ds.ids[0], "frames", frames, "color limit", lim)
        y = 0.674 - row * 0.323
        fig.text(0.174, y + 0.154, label, weight="bold", ha="right", fontsize=11)
        fig.text(0.174, y + 0.113, variable, ha="right", fontsize=10, color="#455766")
        for col, (image, t) in enumerate(zip(fields, frames)):
            ax = fig.add_axes([0.193 + 0.175 * col, y, 0.168, 0.275])
            norm = (
                matplotlib.colors.AsinhNorm(linear_width=0.1, vmin=-lim, vmax=lim)
                if task == "acoustic"
                else matplotlib.colors.Normalize(-lim, lim)
            )
            im = ax.imshow(
                image, origin="lower", cmap="RdBu_r", norm=norm, interpolation="none"
            )
            ax.axis("off")
            ax.set_title(f"Frame {t}", fontsize=10, pad=4)
        c = fig.colorbar(
            im,
            cax=fig.add_axes([0.901, y + 0.008, 0.009, 0.259]),
            ticks=([-lim, -0.2, 0, 0.2, lim] if task == "acoustic" else [-lim, 0, lim]),
            format="%.2g",
        )
        c.outline.set_visible(False)
        c.ax.tick_params(length=2, labelsize=9)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=175, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("assets/datasets.png"))
    args = parser.parse_args()
    gallery(args.root, args.out)

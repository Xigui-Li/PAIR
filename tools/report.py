"""Aggregate step errors across separate training runs after averaging cases."""

import argparse
import json
import statistics as st
from pathlib import Path


def report(runs=None):
    paper = json.loads(
        (Path(__file__).resolve().parents[1] / "results/table1.json").read_text()
    )
    for task, data in paper.items():
        steps = data["steps"]
        print(task, "steps", *steps)
        means = []
        for model in ("unet", "pair"):
            values = data[model]
            if runs is not None:
                values = []
                for seed in data["seeds"]:
                    r = json.loads(
                        (runs / task / model / str(seed) / "test.json").read_text()
                    )
                    cfg = r["config"]
                    if (cfg["task"], cfg["model"], cfg["seed"]) != (task, model, seed):
                        raise ValueError(cfg)
                    values.append([r["curve"][step - 1] for step in steps])
            columns = list(zip(*values, strict=True))
            print(
                model,
                *[f"{st.mean(x):.5g} ± {st.stdev(x):.3g}" for x in columns],
                sep="  ",
            )
            means.append(st.mean(columns[-1]))
        print(f"Endpoint reduction {100 * (1 - means[1] / means[0]):.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs", type=Path, help="Use new test.json files instead of Table 1"
    )
    report(p.parse_args().runs)

![PAIR — Prediction with Additive Intermediate Readouts for Long-Horizon PDE Forecasting. ICLR 2027.](assets/cover.png)

<p align="center">
  Xigui&nbsp;Li<sup>*</sup>, Hongwei&nbsp;Zhang<sup>*</sup>, Ruoxi&nbsp;Jiang<sup>†</sup>, Deshu&nbsp;Chen, Limei&nbsp;Han, Yuan&nbsp;Qi, Xin&nbsp;Guo<sup>†</sup>, Yuan&nbsp;Cheng<sup>†</sup><br>
  <sub>* Equal contribution &nbsp; · &nbsp; † Corresponding authors</sub>
</p>
<p align="center">
  <a href="https://xigui-li.github.io/PAIR/"><b>Project page</b></a> &nbsp; · &nbsp;
  <a href="https://openreview.net/pdf?id=4cITfILl6d"><b>Paper</b></a> &nbsp; · &nbsp;
  <a href="https://openreview.net/forum?id=4cITfILl6d">OpenReview</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#code-guide">Code guide</a> &nbsp; · &nbsp;
  <a href="docs/data.md">Datasets</a> &nbsp; · &nbsp;
  <a href="docs/reproduction.md">Reproduction</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**PAIR** adds an intermediate prediction to the final U-Net output. The training and evaluation code covers the U-Net comparisons in Table 1 for Navier–Stokes flow, reaction–diffusion and acoustic scattering.

## Quick start

Run from the repository root with Python 3.10 or 3.11. The CPU demo generates a Taylor–Green flow, trains two small models for one epoch each and forecasts four steps.

```bash
python -m pip install -e '.[test]'
python -m pair.run demo --device cpu
python -m pair.run demo --model unet --device cpu
```

Compare `runs/demo/pair/42/test.json` and `runs/demo/unet/42/test.json`. Use `--evaluate` to load a completed run, or `python -m pytest -q` to run the tests.

## Navier–Stokes forecasts

![100-step Navier–Stokes rollout showing reference, U-Net and U-Net with PAIR on a fixed speed scale from 0 to 4.25.](assets/rollout.gif)

All three panels share one speed scale (0 to 4.25) for the entire rollout. At [step 100](assets/rollout.png), the reference has a blue low-speed core near the center. PAIR captures the core and the red arc around it. U-Net predicts a broad high-speed region there.

Open [index.html](index.html) locally to play all three forecasts offline and compare the same location across models.

## Code guide

| File | Purpose |
| --- | --- |
| [pair/model.py](pair/model.py) | U-Net, intermediate readout and upsampling |
| [pair/data.py](pair/data.py) | Trajectory windows, splits and normalization |
| [pair/run.py](pair/run.py) | Training, checkpoint selection, resume and evaluation |
| [pair/metrics.py](pair/metrics.py) | Rollout and task-specific errors |
| [tools/generate_ns.py](tools/generate_ns.py) | Py2D simulation and HDF5 conversion |
| [tools/table1.sh](tools/table1.sh) | Run both models on three tasks with three seeds each |

## Main results

Table 1 reports the mean error over three training runs. Each run averages the full test set. The figure above shows one example.

| Task | Metric | Step | U-Net | U-Net + PAIR | Reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Navier–Stokes | nMSE | 100 | 1.395e−2 | 3.801e−3 | **72.8%** |
| Reaction–diffusion | Physical MSE | 99 | 1.027e−4 | 1.288e−5 | **87.5%** |
| Acoustic scattering | Standardized MSE | 100 | 4.460e−2 | 1.221e−2 | **72.6%** |

Run `python tools/report.py` to recover the means and sample standard deviations from [per-seed errors](results/table1.json). [Reproduction notes](docs/reproduction.md) describe the full training sweep, evaluation metrics and validation checks. Pretrained weights, other backbones and appendix ablations are outside this release.

## How PAIR works

![The original decoder and the intermediate prediction share features. Their outputs are added before the loss.](assets/pair.png)

A 3 × 3 convolution reads a physical field from the last 64 × 64 decoder block. PAIR lifts that field to the output grid and adds it to the full-resolution prediction. One loss trains both paths. Their sum becomes the next input during forecasting.

<details>
<summary><strong>Use PAIR in PyTorch</strong></summary>

```python
import torch
from pair.model import UNet

model = UNet(task="ns", pair=True).eval()
x = torch.randn(1, 2, 256, 256)
with torch.no_grad():
    final, lifted = model(x, parts=True)
    prediction = final + lifted
    torch.testing.assert_close(prediction, model(x))
```

Set `pair=False` for the matched baseline. See [model.py](pair/model.py) for the readout, grid transfer and forward pass.

</details>

## Datasets and training

![Four reference frames each from the periodic flow, reaction–diffusion and acoustic test sets](assets/datasets.png)

Rows show horizontal velocity, activator concentration and pressure. Colors are shared across time within each row. Pressure uses an inverse hyperbolic sine scale to reveal weak scattered waves. The [data guide](docs/data.md) identifies the trajectories, sources, splits and generation settings.

| Task | Source | Grid | Forecast | Preparation |
| --- | --- | --- | --- | --- |
| Periodic Navier–Stokes | [Py2D](https://github.com/envfluids/py2d) | 256 × 256 | 100 steps | [Run the solver and convert snapshots](docs/data.md#periodic-navierstokes) |
| Reaction–diffusion | [PDEBench](https://darus.uni-stuttgart.de/api/access/datafile/133017) | 128 × 128 | 99 steps | `python tools/download.py rd` |
| Acoustic scattering | [The Well](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous) | 256 × 256 | 101 steps | `python tools/download.py acoustic` |

The full datasets require substantial storage. Read the data guide before running the downloads. After preparing all three, regenerate the gallery with `python -m pair.preview`.

### Train and evaluate

For one periodic-flow experiment, prepare the data first and then run

```bash
python -m pair.run ns --model unet --seed 42
python -m pair.run ns --model pair --seed 42
python -m pair.run ns --model pair --seed 42 --evaluate
```

Use `rd` or `acoustic` for the other tasks. See [reproduction instructions](docs/reproduction.md) for distributed training, resuming, the full seed sweep and numerical checks.

## Citation

```bibtex
@inproceedings{li2027pair,
  title     = {{PAIR}: Prediction with Additive Intermediate Readouts for Long-Horizon {PDE} Forecasting},
  author    = {Li, Xigui and Zhang, Hongwei and Jiang, Ruoxi and Chen, Deshu and Han, Limei and Qi, Yuan and Guo, Xin and Cheng, Yuan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=4cITfILl6d}
}
```

Please also cite the datasets and solver you use. See [references](docs/references.bib) and [data credits](docs/data.md).

## License

The authors have not selected a software license yet. Third-party data and tools retain their original terms.

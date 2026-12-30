# Reproducing the U-Net comparisons

Run all commands from the project root after [preparing the datasets](data.md). Each command trains both prediction paths jointly when `--model pair` is set. Use `--model unet` to remove the intermediate contribution and retain the same backbone.

## Experiments

```bash
python -m pair.run ns --model pair --workers 4 --seed 42
python -m pair.run rd --model pair --workers 4 --seed 42
torchrun --standalone --nproc-per-node=2 -m pair.run acoustic --model pair --workers 4 --seed 42
```

The last command splits the global batch of 32 across two GPUs. The single-process command also works for acoustic data with sufficient memory. Reducing `--batch-size` or `--epochs` changes the training protocol. Give exploratory runs a separate `--out` directory.

The default directory is `runs/<task>/<model>/<seed>/`. Each epoch writes training and validation logs in `train.jsonl`, the most recent state in `last.pt` and any improved EMA checkpoint in `best.pt`. Add `--resume` to the original command to continue at the next epoch using the same configuration. Use `--evaluate` to run the selected checkpoint on test data. The resulting `test.json` includes the error curve, chosen epoch and reported endpoint. The first element of the curve is forecast step 1.

For **all 18 training runs** in this subset of Table 1, run `bash tools/table1.sh` on a two-GPU machine. This is an expensive sweep. The script skips completed runs and resumes from existing epoch checkpoints. Use the default run directories only for this protocol.

## Protocol

| Task | Training pairs | Epochs | EMA selection | Evaluation |
| --- | ---: | ---: | --- | --- |
| Periodic flow | 11,999 | 1,000 | IC1 one-step prediction loss, every 5 epochs starting at zero-based index 5 | IC2 full-window nMSE, 100 steps |
| Reaction–diffusion | 79,200 | 200 | Epochs 10/50/100/200, starts 1/10/30/50 | Physical MSE, 99 steps |
| Acoustic scattering | 161,600 | 100 | Epochs 10/25/50/75/100, starts 0/10/30/50 | Standardized MSE, 101 steps, Table 1 reports step 100 |

RD and acoustic selection use standardized MSE over 20-step validation rollouts, averaged over all validation trajectories and starts. Use the same data split for seeds 42, 43 and 44. The report first averages cases within each run and then computes mean and sample SD over runs.

* **U-Net.** Width 16, multipliers 1/2/4/8/8/8, two encoder blocks and three decoder blocks per resolution. GroupNorm, SiLU, dropout 0.2 and two positional channels are used throughout the backbone.
* **PAIR.** A 3 × 3 readout follows the last 64² decoder block. Only its center and bias are nonzero at initialization. Periodic flow uses circular readout padding and native-index rFFT transfer. RD and acoustic models use replicate padding and bilinear interpolation with aligned corners disabled.
* **Optimization.** AdamW with peak learning rate 5e−5, betas (0.99, 0.999), weight decay 0.03, ten warmup epochs, cosine decay, gradient clipping at norm 1 and EMA decay 0.9995. Periodic flow minimizes six times the mean of squared plus absolute error. Other tasks minimize standardized MSE. CUDA training enables mixed precision. Test evaluation uses FP32 with TF32 disabled.
* **Scoring.** Periodic flow divides the stepwise spatial and channel MSE for each test window by the squared range of both reference channels across the initial frame and all 100 future frames. RD converts standardized residuals to physical units before squaring. Acoustic scoring uses only the three standardized dynamic fields. Density and sound speed are fixed.

## Validation of the release

The following checks were run locally with Python 3.10, PyTorch 2.4.1, NumPy 1.26.4, h5py 3.12.1, SciPy 1.14.1 and Matplotlib 3.9.2. Py2D used JAX 0.6.2 on CPU.

- A short 512² Py2D run of 500 solver steps produced a first observed velocity frame within 2.3e−15 maximum absolute error of the archived IC1 data. Conversions of the first two saved snapshots of both initial conditions were checked separately.
- For both models on all three tasks, the CPU forward pass using the original seed-42 weights matched the original implementation exactly on one input per model. A separate training check verified finite gradients and an optimizer update on real samples in each of those six configurations.
- Each of these checkpoints completed a full rollout on the first test case. At steps 1, 10, 50 and the reported endpoint, the largest relative discrepancy in error from the archived case was below 0.04%. These checks used original checkpoints held by the authors.
- All 72 archived errors in [table1.json](../results/table1.json) were checked against the original case arrays. The repository does not bundle the original checkpoints or case arrays. A separate check recovered all 101 frames of the first RD trajectory from its archived Parquet shard exactly.
- The offline CPU demo exercises data generation, training, validation, checkpointing and rollout. Two-process CPU distributed training was also exercised. The release checks did not repeat the full 18-run training sweep or the full DNS. GPU training, hardware, data order and the refactored training loop can change retrained results.

Run `python -m pytest -q` for the portable tests and `python tools/report.py` for the archived numbers. The end-to-end demos use small synthetic fields and provide a functional test only.

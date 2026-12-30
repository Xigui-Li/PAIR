# Data preparation

Run the commands from the project root. Training reads HDF5 lazily. The repository contains dataset illustrations and summary statistics. Raw trajectories and training checkpoints are excluded.

## Periodic Navier–Stokes

Use a fresh checkout of [Py2D](https://github.com/envfluids/py2d) at the revision used by the experiments. The generator checks the Git revision and the SHA-256 digests of both initial conditions.

```bash
python -m pip install -e '.[dns]'
git clone https://github.com/envfluids/py2d.git vendor/py2d
git -C vendor/py2d checkout 443b30833babd852add00ddba269eeade3b6dc07
```

For a **short CPU check**, use a separate checkout so it cannot collide with production results. This simulates 500 solver steps, writes one snapshot and converts it to HDF5.

```bash
git clone --local vendor/py2d vendor/py2d-check
JAX_PLATFORMS=cpu python tools/generate_ns.py --stage all --ics 1 --frames 1 \
  --py2d-root vendor/py2d-check --output-root data/check
```

For the **full benchmark**, each of two initial conditions requires ten million solver steps. Configure JAX for the intended accelerator first. Budget about 78 GiB for converted HDF5 files plus roughly 78 GiB for raw vorticity snapshots, additional solver restart files and the Py2D checkout. Monitor disk usage during simulation.

```bash
python tools/generate_ns.py --stage all --py2d-root vendor/py2d --output-root data/ns
```

With existing Py2D results, use `--stage convert` in place of `--stage all`. The converter refuses to replace an existing part. It writes a generation manifest next to IC1 and IC2. A short simulation cannot supply the paper splits.

* Reynolds number 5,000, linear drag 0.1, forcing −4 cos(4y), periodic 512² DNS with dealiasing and no subgrid model.
* Solver time step 0.0001, saved interval 0.05, duration 1,000. Each trajectory contains 20,000 saved frames.
* Point-sample vorticity at stride two in both spatial axes. Recover velocity and streamfunction spectrally on the 256² grid. Training uses the two channels of `u` in physical units.
* Each `data/ns/IC1/trajectory_IC1_part00.h5` style file stores 2,000 frames. IC2 uses the corresponding IC2 directory and file prefix. Indices below are zero-based.

| Split | Trajectory | Parts | Samples |
| --- | --- | --- | ---: |
| Train | IC1 | 01–06 | 11,999 adjacent pairs |
| Validation | IC1 | 08–09 | 3,999 adjacent pairs |
| Test | IC2 | 08–09 | 100 overlapping windows |

Training pairs can cross contiguous part boundaries. IC1 part 07 is a gap. The 100 test starts are `np.linspace(0, 3899, 100, dtype=int)` relative to the concatenated test segment.

## Reaction–diffusion

```bash
python tools/download.py rd
```

This fetches [DaRUS file 133017](https://darus.uni-stuttgart.de/api/access/datafile/133017) to `data/rd.h5` (13.24 GB) and checks the catalog MD5. A system installation of curl is required for downloads. The loader reads the official `0000/data` layout or a repacked `tensor` array of shape [1000, 101, 128, 128, 2]. The paper used an HDF5 repack of [these Parquet files](https://huggingface.co/datasets/Nionio/PDEBench_2D_diff-react/tree/8f5ac9c55f233a8c3bad0f7793d4e6b4ef1c665c). The original data audit found exact agreement for trajectory 0000 and selected frames of four additional trajectories. That check covered a subset.

To rebuild the training tensor from the exact Parquet revision instead, use an empty data directory and run `python -m pip install -e ".[parquet]"` followed by `python tools/repack_rd.py`. This alternative verifies 51 shards (26.6 GB) and writes the same `data/rd.h5` destination (allow an additional 13.3 GB). It checks each trajectory after writing. The bundled [checksums](../tools/rd.json) and grid ordering are specific to this revision.

The fields are activator and inhibitor with zero-flux boundaries. NumPy generator seed 20260909 permutes all 1,000 trajectories. Sort the first 800, next 100 and last 100 IDs within each split. Training uses transitions 1→2 through 99→100. The test input is frame 1. Frozen channel statistics in [stats.json](../pair/stats.json) use all 101 frames from training trajectories. For the underlying simulator see [PDEBench](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_gen/src/sim_diff_react.py).

## Acoustic scattering

```bash
python tools/download.py acoustic
```

This downloads 20 HDF5 files from [The Well](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous) to `data/acoustic/data/{train,valid,test}/` (about 162 GB). The [manifest](../tools/acoustic.json) pins the revision and SHA-256 values. Rerun the same command after a network interruption. The original [generation scripts](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous/tree/1103c80a2975647674a07e08bcf5be0fe4c71ea1/generation) use Clawpack.

Retain 16/2/2 files for training, validation and testing. Each file contains 100 trajectories with 102 frames. Inputs contain pressure, both velocity components, density and sound speed. The last two fields stay fixed at every step. Train on all adjacent pairs. Frozen normalization uses trajectories 0, 25, 50 and 75 in every training file, frames 0, 25, 50, 75 and 101, and every eighth point on each spatial axis. Training uses the full spatial grid.

## Figure and data credits

The [gallery](../assets/datasets.png) plots the first test case in each loader. The top row uses IC2 and local frames 0/10/50/100. The middle row uses PDEBench trajectory 2 and frames 1/11/51/100. The bottom row uses trajectory 0 of The Well chunk 18 and frames 0/10/50/100. The pressure scale uses an asinh transform with linear width 0.1. Tick labels remain in physical units.

Credit Py2D (Jakhar et al.), PDEBench (Takamoto et al.) and The Well (Ohana et al.) when using the associated data. The acoustic gallery row adapts The Well data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by selecting four pressure frames and applying a color map. See [bibliographic records](references.bib) and the linked source repositories for attribution and terms.

## Homepage forecasts

The [project page](../index.html) uses saved predictions and reference fields from the three main examples in Figure 4. Open the file locally with its `assets/` directory in place. The README animation shows step 1 and every even step through 100. The interactive player contains every step, including odd steps. The acoustic comparison ends at the Table 1 endpoint of 100. The evaluation protocol also measures step 101.

At steps 1, 10, 50 and the reported endpoint we use the paper's archived reconstructions. The other steps come from CPU replays of the original checkpoints. The reference and predicted scalar fields were checked against the saved snapshots at steps 1, 10, 50 and the reported endpoint. Before color mapping, the maximum relative L2 discrepancy across predicted snapshots was below 0.32%. No intermediate time points are interpolated. The GIF and WebP frames are for visualization only.

| Task | Case ID | Training seed | Steps | Display |
| --- | ---: | ---: | --- | --- |
| Periodic Navier–Stokes | 0 | 42 | 1–100 | Speed |
| Reaction–diffusion | 922 | 43 | 1–99 | Activator |
| Acoustic scattering | 10 | 43 | 1–100 | Speed |

The three animations use the paper’s `RdBu_r` colormap. Each task has one fixed scale shared by the reference, U-Net and U-Net + PAIR at every displayed step. The bounds cover all three fields over the complete sequence without clipping.

| Animation | Quantity | Minimum | Midpoint (white) | Maximum |
| --- | --- | ---: | ---: | ---: |
| Navier–Stokes | Speed | 0 | 2.125 | 4.25 |
| Reaction–diffusion | Activator | −0.5 | 0 | 0.5 |
| Acoustic scattering | Speed | 0 | 0.3 | 0.6 |

Speed is the magnitude of the two velocity components. For the activator the limits are symmetric about zero. In Figure 4 the limits follow the reference at the final step only. The same numerical values can therefore appear in a different shade in the static paper figure. The images show one case per task. Table 1 averages the full test sets.

The acoustic reference images adapt The Well data (Ohana et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) by computing speed and applying the reference color scale. The reaction–diffusion reference uses PDEBench data (Takamoto et al.). See [references](references.bib).

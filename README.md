# Structural Language modelling for Autoregressive Inverse Design

**GenMMC** is a framework for performance-driven structural inverse design with variable structural complexity. It tokenizes structures represented by Moving Morphable Components (MMC) into sequences encoding component-level geometric parameters and structural hierarchy. A decoder-only Transformer learns the conditional distribution of these sequences given prescribed design targets, enabling autoregressive generation of candidate structures.

GenMMC generates 3D unit cells with up to **432 components**, achieving **mean relative errors below 5% for all four prescribed targets**, and is further applied to multiscale lumbar implant design. Decoding recovers explicit MMC parameters for direct reconstruction of solid geometries in CAD software.

[Method](#method) · [Getting started](#getting-started) · [CAD reconstruction](#cad-reconstruction) · [Copyright](#copyright)

## Method

<p align="center">
  <a href="assets/figures/model_overview.pdf">
    <img src="assets/figures/model_overview.png" alt="Structural language model architecture: mechanical-property conditioning, autoregressive component-token generation, probabilistic sampling, and CAD reconstruction." width="100%">
  </a>
</p>

**Overview of GenMMC.** An MLP encodes the target properties $[V_f, C_{1111}, C_{1122}, C_{1212}]$ into conditioning-prefix embeddings. The decoder-only structural language model combines this prefix with embedded structure tokens and positional embeddings to predict and sample the next token autoregressively. Starting from BOS, generation proceeds component by component: EOC completes each MMC component, and EOS completes the structure. The resulting variable-length sequence is decoded into explicit MMC parameters for CAD reconstruction.

[View the architecture figure as a PDF](assets/figures/model_overview.pdf).

## Repository structure

```text
.
├── GenMMC/
│   ├── train.py                # Training CLI
│   ├── sample.py               # Batch sampling CLI
│   ├── prepare_split.py        # Optional grouped-split CLI
│   └── genmmc/                 # Model, training, and sampling implementation
├── FPPM/                       # Voxel property predictor: model and configuration
├── baselines/
│   ├── models/                 # Conditional GRU and Encoder–Decoder
│   ├── training/               # Shared training, data, and checkpoints
│   ├── generation/             # Autoregressive sampling utilities
│   ├── token_diffusion/        # Token diffusion with DDPM1000 sampling
│   ├── parameter_diffusion/    # Nine-parameter diffusion with DDPM1000 sampling
│   ├── voxel_gd/               # Voxel-GD model source (see its README)
│   ├── scripts/                # Direct training and sampling entrypoints
│   ├── diffusion_support/      # Diffusion data and token utilities
│   ├── data_indices/           # Fixed split and kept indices
│   ├── generate_ddpm.py        # Unified DDPM1000 generation entrypoint
│   └── configs/
├── geometry/                   # Token decoding and FreeCAD export
├── lumbar_implant/             # Tensor optimization and Abaqus coupling
├── configs/                    # Main model configuration and run records
├── assets/figures/              # Architecture figure: PNG and PDF
├── tests/                      # Package and entrypoint checks
└── requirements.txt
```

## Getting started

### Installation

GenMMC supports Windows for single-device training and sampling. Use Python 3.11 with the dependencies in [requirements.txt](requirements.txt), which pins PyTorch to `2.9.0+cu126` (CUDA 12.6). The recorded training runs used BF16. FreeCAD and Abaqus are installed separately for their respective workflows.

On Windows, run the following in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

See the [environment guide](docs/environment/dependency-inventory.md) for FreeCAD, Abaqus, and optional Voxel-GD dependencies. Baseline commands are documented in [baselines/README.md](baselines/README.md).

Run the following commands from the repository root. On Linux, activate the virtual environment with `source .venv/bin/activate`. The distributed training workflows require Linux and a compatible NVIDIA GPU.

### Data

The dataset is available as [GenMMC_dataset.h5](Dataset/GenMMC_dataset.h5).

### Train the structural language model

Run from the repository root:

```bash
python GenMMC/train.py \
  --dataset Dataset/GenMMC_dataset.h5 \
  --split-dir inputs/split \
  --output-dir runtime/genmmc/embedding192_seed42
```

The entrypoint uses the selected embedding-192 / seed-42 settings by default. Add `--resume` to the same command to resume an existing run. View all available overrides with `python GenMMC/train.py --help`.

Outputs include validation-selected weights, the latest resumable checkpoint, training history, and metrics. See [GenMMC/README.md](GenMMC/README.md) for the training and sampling interfaces.

### Generate structure tokens

The sampler loads target conditions from the token dataset and uses the normalization statistics stored in the checkpoint:

```bash
python GenMMC/sample.py \
  --dataset-path Dataset/GenMMC_dataset.h5 \
  --checkpoint-path runtime/genmmc/embedding192_seed42/checkpoint_best_val.pt \
  --output-dir runtime/sampling \
  --max-samples 100 \
  --top-k 10 \
  --temperature 0.8
```

Results are saved as sharded HDF5 files containing generated and reference tokens, conditions, component-token rows, and format checks. `--top-k 1` selects greedy decoding. See [GenMMC/README.md](GenMMC/README.md) for output fields and sampling controls.

## CAD reconstruction

[geometry/build_freecad.py](geometry/build_freecad.py) decodes a full-component token sequence from HDF5 using that file's bin edges. It constructs periodic B-spline sections, lofts one BRep solid per component, and exports both `.FCStd` and `.step`.

```bash
python geometry/build_freecad.py \
  --dataset Dataset/GenMMC_dataset.h5 \
  --sample-id 252 \
  --freecadcmd "/path/to/FreeCADCmd" \
  --output-dir runtime/freecad/sample252
```

Replace the sample ID and FreeCAD executable with values available on your machine. The output is a Compound of individual component solids; overlapping components are not globally fused. See [geometry/README.md](geometry/README.md) for the geometry conventions and runtime requirements.

## Acknowledgements

Our structural language model implementation was developed with reference to Andrej Karpathy's open-source [nanoGPT](https://github.com/karpathy/nanoGPT) project. We thank the author for making the code publicly available.

## Copyright

Copyright (c) 2026 Zhenling Yang and Shan Tang. All rights reserved.

This code is provided solely for confidential peer review of the manuscript submitted to *Nature Communications*. See [COPYRIGHT.md](COPYRIGHT.md) for the copyright notice and restrictions on use.

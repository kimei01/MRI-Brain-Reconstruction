# Real- vs. Complex-Valued Vision Transformers for MRI Reconstruction

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-fastMRI-green)](https://fastmri.med.nyu.edu/)
A comparative study of real-valued and complex-valued Vision Transformers (ViTs) for accelerated brain MRI reconstruction using undersampled multi-coil k-space data from the [fastMRI dataset](https://fastmri.med.nyu.edu/).

[Overview](#overview) •
[Results](#results-showcase) •
[Models](#models) •
[Dataset](#dataset-and-preprocessing) •
[Scope](#scope-and-limitations) •
[Evaluation](#evaluation) •
[Installation](#environment) •
[Usage](#reproducing-the-experiments) •
[Project Structure](#project-structure) •
[Acknowledgements](#acknowledgements)

## Overview

MRI data are inherently complex-valued. This project investigates whether preserving complex-valued information affects reconstruction quality when using a Vision Transformer, compared with representing the same information using real-valued channels.

The study compares reconstruction quality and computational cost across real- and complex-valued models, with CNN-based U-Net models and a zero-filled reconstruction included as reference baselines.

## Results showcase

The figure below shows one representative reconstruction example. It compares the zero-filled input, real- and complex-valued U-Net and ViT variants, and the fully sampled RSS reference. The yellow box marks the zoomed region; the bottom row shows error maps.

![MRI reconstruction comparison](assets/reconstruction_comparison.webp)

*Example-slice PSNR / SSIM values are displayed above each reconstruction. This is a qualitative example, not the aggregate test-set result.*

## Models

The parameter counts reported for the trained models are:

| Model | Parameters |
|---|---:|
| Real ViT (D = 192) | 3,222,976 |
| Complex ViT (D = 138) | 3,277,460 |
| Complex ViT (D = 192) | 6,052,736 |
| Real U-Net | 4,371,361 |
| Complex U-Net | 3,882,498 |

The D = 138 complex ViT provides the closer parameter-count comparison to the D = 192 real ViT. The D = 192 complex ViT is included as an additional configuration.

## Dataset and preprocessing

- **Dataset:** fastMRI, multi-coil brain MRI, AXT2 subset.
- **Input source:** raw multi-coil k-space.
- **Coil handling:** coil compression to four virtual coils.
- **Reconstruction target:** root-sum-of-squares (RSS) image.
- **Image dimensions:** 384 × 384.
- **Model inputs:** four complex-valued coil images for the complex representation, or eight real-valued channels (real and imaginary components) for the real representation.
- **Undersampling:** Cartesian k-space masks; the main benchmark uses 4× acceleration. An 8× experiment is also included.
- **Data split:** volume-level train/validation/test split to avoid slices from the same volume crossing split boundaries.

**Dataset access:** Obtain the fastMRI brain dataset through the [official fastMRI site](https://fastmri.med.nyu.edu/). The raw data are not included in this repository; follow the dataset's access and usage requirements.

## Evaluation

Reconstruction quality is evaluated using:

- **PSNR** — peak signal-to-noise ratio
- **SSIM** — structural similarity index
- **NMSE** — normalized mean squared error
- **MAE** — mean absolute error

## Environment

The experiments were developed with:

- Python
- PyTorch 2.6.0
- CUDA 12.4
- NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)

The original development environment used Windows and Conda. Other operating systems and hardware may require different PyTorch/CUDA installation steps.

## Reproducing the experiments

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create and activate the environment

```bash
# Create the Conda environment
conda env create -f environment.yml

# Activate the environment
conda activate MRI-Brain-Reconstruction
```

### 3. Prepare the dataset

1. Download the required fastMRI multi-coil brain data.
2. Place the raw files in the archive dataset directory
3. Run 1) `scripts/split_dataset.py` and 2) `compress_dataset.py` once. 
4. Update the dataset path in the project configuration if necessary.

### 4. Train a Model

# Real U-Net
python -m scripts.train --model real_unet --acceleration 4 --epochs 30 --num_workers 0

# Complex U-Net
python -m scripts.train --model complex_unet --acceleration 4 --epochs 30 --num_workers 0

# Real ViT
python -m scripts.train --model real_vit --acceleration 4 --epochs 30 --num_workers 0

# Complex ViT
python -m scripts.train --model complex_vit --acceleration 4 --epochs 30 --num_workers 0


### 5. Evaluate a Checkpoint

# Example: Evaluate the Real ViT checkpoint
python -m scripts.evaluate --model real_vit --acceleration 4 --num_workers 0


### 6. Visualize Reconstruction Results

# Example: Visualize the Real ViT reconstruction
python -m scripts.visualize --model real_vit --acceleration 4 --num_workers 0

## Project structure

```text
MRI-Brain-Reconstruction/
├── datasets/                          # MRI datasets (git-ignored)
│   ├── archive/                       # Raw fastMRI .h5 volumes
│   ├── compressed/                    # Compressed dataset split by train/val/test
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── dataset/                       # Processed dataset split by train/val/test
│       ├── train/
│       ├── val/
│       └── test/
├── experiments/                       # Training runs, checkpoints, and logs (git-ignored)
├── models/                            # Reconstruction model architectures
│   ├── cnn/
│   │   └── complex_cnn/
│   │       └── cnn.py                 # Complex-valued CNN baseline
│   ├── complex_unet/
│   │   └── unet.py                    # Complex-valued U-Net baseline
│   ├── complex_vit/
│   │   ├── complex_attention.py       # Complex-valued multi-head attention
│   │   ├── complex_layers.py          # Complex linear, norm, and activation layers
│   │   ├── patch_embedding.py         # Complex patch embedding
│   │   ├── transformer_block.py       # Complex transformer encoder block
│   │   └── vit.py                     # Complex-valued Vision Transformer
│   ├── real_unet/
│   │   └── unet.py                    # Real-valued U-Net baseline
│   └── real_vit/
│       ├── patch_embedding.py         # Real patch embedding
│       ├── real_attention.py          # Real-valued multi-head attention
│       ├── transformer_block.py       # Real transformer encoder block
│       └── vit.py                     # Real-valued Vision Transformer
├── notebooks/
│   └── inspect_dataset.ipynb          # Dataset exploration and inspection
├── preprocessing/                     # MRI data & k-space preprocessing utilities
│   ├── cartesian_mask.py              # Equispaced Cartesian undersampling masks
│   ├── coil_processing.py             # Multi-coil to virtual single-coil processing
│   ├── data_processing.py             # Slice/volume processing pipeline
│   ├── data_representation.py         # Real/complex tensor representations
│   └── normalization.py               # Image and k-space normalization
├── reports/                           # Generated reports and figures (git-ignored)
├── scripts/                           # Entrypoint scripts for data, training, and evaluation
│   ├── compress_dataset.py            # Compress/prepare dataset files
│   ├── data_loader.py                 # PyTorch Dataset and DataLoader definitions
│   ├── evaluate.py                    # Model evaluation on test/val splits
│   ├── split_dataset.py               # Generate train/val/test splits
│   ├── train.py                       # Training loop
│   └── visualize.py                   # Reconstruction visualization
├── splits/                            # Train/val/test split manifests (git-ignored)
│   ├── T2.json
│   └── T2_raw.json
├── utils/                             # Shared utilities
│   ├── experiment_logger.py           # Experiment logging
│   ├── metrics.py                     # Reconstruction metrics (e.g., PSNR, SSIM, NMSE)
│   └── set_seed.py                    # Reproducibility seed helper
├── environment.yml                    # Conda environment specification
└── README.md                          # Project overview and documentation

### Scope and Limitations

This study is limited to multicoil brain MRI data from the fastMRI dataset, specifically AXT2 acquisitions satisfying the predefined spatial-dimension and slice-consistency requirements.

K-space dimensions: Raw multicoil k-space data were required to have spatial dimensions of 768 × 396, with the expected array structure (slices, coils, 768, 396).
Reference reconstruction dimensions: Corresponding RSS reference images were required to have spatial dimensions of 384 × 384, with the structure (slices, 384, 384).

The experiments focus on comparing real-valued and complex-valued representations using Vision Transformer and U-Net architectures under controlled undersampling conditions.

The study does not investigate:
- Other MRI contrasts, including T1-weighted, FLAIR, or other acquisition types.
- MRI scans with spatial dimensions incompatible with the selected dataset requirements.
- Generalization across different anatomical regions or MRI acquisition protocols.
- Generalization across different original coil configurations, as all inputs are compressed to four virtual coils.

Consequently, findings should be interpreted within the scope of the selected AXT2 dataset and experimental configuration rather than generalized to all MRI reconstruction tasks.

## Acknowledgements

This project uses data from the [fastMRI dataset](https://fastmri.med.nyu.edu/), introduced by the NYU fastMRI team.


# DeepfakeImpact: A Two-Stage Benchmark with Real-World Impact in Deepfake Detection

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-red.svg)

<div align="center">
  <img src="images/Fig1_SMI.jpg" width="80%">
</div>

## Overview

A fundamental yet overlooked limitation of current deepfake detection benchmark is the lack of evaluation frameworks that align technical accuracy with real-world impact. We argue that technical metrics may fail to capture models' actual capacity to mitigate real-world harm, as they treat all errors as equally significant. To bridge this gap, we introduce **DeepfakeImpact**, a two-stage benchmark that moves beyond pure technical evaluation toward societally-aware assessment. 

In Stage I, we establish standardized technical baselines by evaluating 33 SOTA detection baslines across 12 widely used datasets. In Stage II, we propose a novel metric (Social Misjudgment Impact, SMI) that quantifies the potential social harm of misclassified videos, and construct an SMI-critical dataset containing high-risk samples. By integrating SMI-aware performance metrics, we shift the evaluation focus from "how accurate" to "how socially beneficial" a detector is. DeepfakeImpact thus provides a more realistic and ethically-grounded foundation for assessing deepfake detectors, urging the community to rethink what truly constitutes progress in this field.

## Features

- **Unified Evaluation Framework**: Standardized pipeline for deepfake detection model assessment
- **Comprehensive Method Coverage**: Support for diverse state-of-the-art detection approaches
- **Flexible Configuration**: YAML-based system enabling easy experimentation
- **Modular Architecture**: Extensible design for integrating new methods and datasets

## Installation

Create environment from configuration file:

```bash
conda env create -f environment.yml
conda activate Gen-Deepfake_benchmark
```

## Quick Start

### Data Preprocessing

The preprocessing pipeline handles two types of datasets:

**For face-based deepfake videos:**

Extracts faces from videos with detection and alignment.

1. Configure parameters in `preprocessing/config.yaml`
2. Run preprocessing:

```bash
cd preprocessing
python preprocess.py
python rearrange.py
```

**For AI-generated videos:**

Extracts frames and resizes to uniform dimensions without face detection.

```bash
cd preprocessing
python preprocess_aig.py
python rearrange.py
```

The rearrangement step generates JSON files in `preprocessing/dataset_json/` for unified data loading.

### Training

Each detection method uses a configuration file in `train/config/`.

```bash
python train/train.py --config train/config/<method_name>.yaml
```

Checkpoints and logs will be saved to `train/logs/` and `train/wandb_logs/`.

### Evaluation

To test a trained model:

```bash
python train/test.py --config train/config/<method_name>.yaml --checkpoint <path_to_checkpoint>
```

Evaluation results are saved as JSON files in `train/results/`.

## Project Structure

```
DeepfakeImpact/
├── preprocessing/
│   ├── config.yaml              # Preprocessing configuration
│   ├── preprocess.py            # Face extraction pipeline
│   ├── preprocess_aig.py        # AI-generated video preprocessing
│   ├── rearrange.py             # Data organization
│   └── dataset_json/            # Dataset metadata
│
├── train/
│   ├── train.py                 # Training script
│   ├── test.py                  # Evaluation script
│   ├── config/                  # Method configurations
│   ├── backbone/                # Feature extractors
│   ├── dataset/                 # Data loaders
│   ├── adapters/                # Detection modules
│   ├── loss/                    # Loss functions
│   ├── metrics/                 # Evaluation metrics
│   └── logs/                    # Training outputs
│
└── datasets/                    # Data storage
```

## License

This work is licensed under a [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/).

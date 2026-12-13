# Two-Stage Multimodal Timed Up and Go (TUG) Assessment Framework

## Overview

This repository accompanies research on a two-stage multimodal framework for automated Timed Up and Go (TUG) assessment using CNN-BiLSTM and machine learning.

The proposed framework consists of two stages:

- **Stage 1 — TUG Phase Classification:** Identification of five TUG movement phases using skeleton-based CNN-BiLSTM models with contextual feature integration.
- **Stage 2 — Fall Risk Prediction:** Classification of TUG-derived fall risk categories using learned skeleton embeddings, environmental context, and physiological features, evaluated through fully nested Leave-One-Subject-Out Cross-Validation (LOSO-CV).

## Dataset Availability

The multimodal dataset used in this study is available through IEEE DataPort.

**TUG-STEP Multimodal Dataset**

The dataset includes skeletal motion, temporal, environmental, and participant-level data for TUG-based fall risk assessment.

[![IEEE DataPort](https://img.shields.io/badge/Dataset-IEEE%20DataPort-00629B)](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall)

For dataset access, detailed descriptions, data organization, and usage instructions, please visit:

**[Access the Dataset on IEEE DataPort](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall)**

## Citation

If you use this dataset in your research, please cite the corresponding dataset publication available on IEEE DataPort.

## Disclaimer

This framework is intended for research purposes. Fall risk categories are derived from TUG completion time rather than prospectively observed falls. The framework is not intended for clinical diagnosis.

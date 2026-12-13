# Two-Stage Multimodal Timed Up and Go (TUG) Assessment Framework

## Overview

This repository accompanies research on a **two-stage multimodal framework** for automated Timed Up and Go (TUG) assessment. The framework first identifies five TUG movement phases from skeletal motion sequences using a convolutional neural network–bidirectional long short-term memory (CNN-BiLSTM) model. It then combines learned skeletal representations with environmental and individual-level measurements to classify **TUG-derived risk categories** using conventional machine-learning classifiers.

**Important:** The HIGH and LOW/NO categories in this study are derived from a **13.5-second TUG completion-time threshold**, not from prospectively observed falls. Accordingly, the reported performance is for TUG-derived categorization and does **not** establish prospective fall prediction or clinical diagnostic validity.

## Framework Architecture

```mermaid
flowchart TD
    A[RGB TUG videos] --> B[MediaPipe Pose and skeleton preprocessing]
    C[Environmental context] --> D[Context preprocessing]
    E[Physiological and individual-level measurements]
    B --> F[Stage 1: CNN-BiLSTM phase classification]
    D --> F
    F --> G[Skeleton Only / Late Fusion / Attention Fusion]
    G --> H[Five TUG phases and Stage 1 evaluation]
    B --> O
    D --> O
    E --> O
    subgraph S2[Stage 2: TUG-derived fall risk prediction]
      subgraph O[Outer LOSO-CV: repeat for all 30 subjects]
        direction TB
        O1[29 training subjects and 1 held-out subject]
        subgraph IN[Inner loop: four-fold stratified subject-level CV]
          I1[Train separate Skeleton Only encoder on inner-training subjects]
          I2[Extract inner-training and validation embeddings]
          I3[Evaluate 5 classifiers and 4 feature configurations]
          I1 --> I2 --> I3
        end
        O1 --> I1
        I3 --> I4[Select configuration by pooled inner ROC-AUC]
        O1 --> O2[Train outer-fold Skeleton Only encoder on 29 training subjects]
        O2 --> O3[Extract outer-training and held-out embeddings]
        I4 --> O4[Fit selected classifier on outer-training data]
        O3 --> O4
        O3 --> O5[Fit all 20 fixed candidates separately]
        O4 --> O6[Predict held-out subject]
        O5 --> O7[Predict held-out subject for each candidate]
      end
      O6 --> R1[Adaptive evaluation and selection frequency]
      O7 --> R2[Fixed-candidate evaluation]
      R1 --> Q[Select configuration for exploratory SHAP]
      R2 --> Q
      Q --> SH[Fold-specific SVM-RBF: Skeleton + Physiological]
      SH --> GL[Global SHAP]
      SH --> LO[Local SHAP]
    end
```

### Stage 1 — TUG phase classification

- Input: skeletal motion sequences from TUG recordings.
- Model: CNN-BiLSTM evaluated in three configurations: **Skeleton Only**, **Skeleton + Context (Late Fusion)**, and **Skeleton + Context (Attention Fusion)**.
- Phase labels: **Sit-to-Stand (STS), Walk Out (WO), Turn (TR), Walk In (WI), and Stand-to-Sit (STTS)**.
- Intermediate output used downstream: **64-dimensional learned skeletal embeddings**. Stage 2 uses the Skeleton Only encoder, trained separately within each inner and outer fold.
- Intended data split: **70% training, 20% validation, and 10% testing**, using `GroupShuffleSplit` with participant identifiers as groups, **provided this matches the released Stage 1 implementation**. Group splitting does not itself guarantee stratification by phase.

### Stage 2 — TUG-derived risk classification

Five classifiers are compared: Logistic Regression (LR), radial-basis-function Support Vector Machine (SVM-RBF), Random Forest (RF), Gradient Boosting (GB), and Multi-Layer Perceptron (MLP). Evaluation uses **fully nested Leave-One-Subject-Out Cross-Validation (LOSO-CV)** across 30 participants, with four-fold stratified subject-level inner CV for adaptive model and feature selection.

Four feature configurations are evaluated:

| Configuration | Inputs | Number of features |
|---|---|---:|
| Skeleton | Learned skeletal embeddings | 64 |
| Skeleton + Context | Skeletal embeddings + environmental context | 68 |
| Skeleton + Physiological | Skeletal embeddings + Physiological, Demographic & Anthropometric Data variables | 69 |
| All Features | Skeletal embeddings + context + Physiological, Demographic & Anthropometric Data variables | 73 |

The name **Physiological** is retained for consistency with the experiment, although this group includes physiological, anthropometric, and demographic measurements.

## Dataset Information

The dataset used in this study is available through IEEE DataPort:

**TUG-STEP: Multimodal Dataset for Fall Risk Assessment**

The dataset comprises skeletal motion, temporal, environmental, and participant-level data collected during the Timed Up and Go (TUG) test.

[![IEEE DataPort](https://img.shields.io/badge/Dataset-IEEE%20DataPort-00629B)](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall)

For detailed dataset descriptions, data organization, access requirements, and usage instructions, please refer to:

**[TUG-STEP Multimodal Dataset – IEEE DataPort](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall)**

For Stage 2, phase durations and total TUG completion time are excluded from the predictor variables to prevent target leakage. Skeleton embeddings are generated independently within the corresponding cross-validation folds using training-only encoders. Data-dependent preprocessing must be fitted on training data only.

## Repository Layout (Recommended)

The structure below is a **proposed organization**, not a claim that every file is already present in this repository:

```text
TUGT-CONTEXTAWARE-CNN-BiLSTM/
├── README.md
├── requirements.txt
├── LICENSE
├── dataset/
│   ├── README.md
│   └── ... (local data obtained from IEEE DataPort)
├── preprocessing and stage1_tug_classification/
│   └── context_skeleton_split_XYZ_midhip_shoulder3D
├── stage2_risk_classification/
│   └── Phase2_NestedLOSO_Inner4Fold
├── explainability/
│   └── SVM_RBF_FIX_22_11_2026
└── results/
    ├── stage1/
    ├── stage2/
    └── shap/
```

## Software Requirements

- Python 3.10 or later (**suggested; confirm against the actual training environment**).
- Core data and machine-learning packages: `numpy`, `pandas`, `scikit-learn`, `matplotlib`.
- Stage 1 deep-learning framework: install the **same TensorFlow/Keras or PyTorch versions used by the released CNN-BiLSTM implementation**.
- Explainability: `shap` and its compatible dependencies.
- Optional: Jupyter Notebook / Google Colab for interactive experiments.

**Reproducibility note:** The exact Python and library versions must be taken from the original working environment. A pinned `requirements.txt` or environment lock file should be committed before claiming that the repository is fully reproducible.

## Installation

```bash
git clone https://github.com/yudhiardiyanto/TUGT-CONTEXTAWARE-CNN-BiLSTM.git
cd TUGT-CONTEXTAWARE-CNN-BiLSTM
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Once a validated dependency file has been committed:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Do not run the last command until `requirements.txt` exists in the repository.

## Reproducing the Experiments

### 1. Prepare the data

1. Obtain the participant-level measurements and labeled skeletal sequence files from [IEEE DataPort](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall), subject to its access terms; the latter are required for fold-specific encoder training.
2. Verify that `subject` uniquely identifies each participant in the Stage 2 table.
3. Check column names and the target labels (`HIGH`, `LOW/NO`).
4. Exclude phase-duration and total-duration columns from Stage 2 feature matrices.

### 2. Run Stage 1

1. Preprocess skeletal sequences and construct labeled temporal windows.
2. Split participants into training, validation, and testing groups according to the **actual released implementation**; the intended target ratio is 70:20:10.
3. Train and evaluate the CNN-BiLSTM phase classifier.
4. Use the Skeleton Only architecture for Stage 2; regenerate embeddings within each Stage 2 fold rather than reusing a globally trained encoder.

**Command to add:** The Stage 1 training entry point and its arguments must be documented after the corresponding code is uploaded. Do not assume a script named `train.py` exists.

### 3. Run Stage 2

For each of the 30 outer LOSO folds, reserve one participant for testing and use the other 29 for model development.

**Adaptive model selection**

1. Split the outer-training participants into four stratified subject-level inner folds.
2. Train a separate Skeleton Only CNN-BiLSTM encoder on each inner-training partition and extract embeddings for its training and validation subjects.
3. Evaluate all 20 classifier–feature combinations. Fit data-dependent preprocessing using training data only.
4. Select the combination with the highest pooled inner out-of-fold ROC-AUC, using balanced accuracy and macro-F1 sequentially to resolve ties.
5. Train a separate outer-fold encoder using only the 29 outer-training subjects, with subject-grouped epoch selection followed by retraining on the outer-training data.
6. Extract outer-training and held-out embeddings, fit the selected classifier on outer-training data, and predict the held-out subject.
7. Repeat across all outer folds and pool the 30 predictions. Record configuration selection frequencies.

**Fixed-candidate evaluation**

Evaluate all 20 predefined combinations separately across the same 30 outer folds using fold-specific outer encoders and training-only preprocessing. Each combination produces 30 held-out predictions. Report these results separately from adaptive selection.

Encode LOW/NO as 0 and HIGH as 1. Apply a decision threshold of 0.50 to positive-class probabilities. Compute accuracy, balanced accuracy, sensitivity, specificity, macro-F1 and confusion matrices from binary predictions, and ROC-AUC from pooled continuous probabilities.

**Command to add:** Document the actual runnable scripts, arguments, seeds and output files after the final implementation is committed.

### 4. Generate SHAP explanations

The selected configuration is **SVM-RBF + Skeleton + Physiological (69 features)**, based on the highest observed fixed-candidate ROC-AUC (0.630) and the highest adaptive selection frequency (16/30 outer folds; 53.3%). SHAP explains the fixed configuration, not the heterogeneous adaptive predictions.

Use the corresponding fold-specific SVM-RBF model for each held-out subject and training-only background data (verify against the released SHAP implementation). Produce:

- Global modality importance using mean summed absolute SHAP values, with optional normalization by feature count.
- Physiological feature importance and global SHAP beeswarm plots.
- Local waterfall plots for representative TP, TN, FP and FN cases.

Interpret latent embedding dimensions collectively because independently trained encoders may not share a common latent basis. SHAP describes model attribution, not causality or clinical validity. The configuration was selected after evaluation; explanations are exploratory.

**Command to add:** Publish the validated SHAP script and figure reproduction instructions.

## Main Reported Results

### Stage 1 — TUG phase classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Skeleton Only | 0.917 | 0.911 | 0.918 | 0.912 |
| Late Fusion | 0.940 | 0.937 | 0.938 | 0.936 |
| Attention Fusion | 0.947 | 0.952 | 0.952 | 0.952 |

Attention Fusion improved these metrics over Skeleton Only by 3.0, 4.1, 3.4 and 4.0 percentage points, respectively, and over Late Fusion by 0.7, 1.5, 1.4 and 1.6 percentage points.

### Stage 2 — TUG-derived fall risk prediction

| Metric | Fixed SVM-RBF (Skeleton + Physiological) | Adaptive nested LOSO-CV |
|---|---:|---:|
| ROC-AUC | 0.630 | 0.415 |
| Accuracy | 0.700 | 0.600 |
| Balanced accuracy | 0.575 | 0.500 |
| Sensitivity | 0.950 | 0.800 |
| Specificity | 0.200 | 0.200 |
| TP / TN / FP / FN | 19 / 2 / 8 / 1 | 16 / 2 / 8 / 4 |

The fixed configuration had the highest observed ROC-AUC among 20 candidates; this is not an independent estimate of performance after model selection. SVM-RBF ROC-AUC values for Skeleton, Skeleton + Context, Skeleton + Physiological and All Features were 0.545, 0.555, 0.630 and 0.615, respectively. Environmental context did not improve performance beyond the best observed configuration.

Global SHAP analysis showed aggregated absolute importance of approximately 0.152 for skeleton embeddings and 0.010 for physiological features. Body temperature was the most influential physiological variable. Group totals are affected by feature dimensionality (64 versus 5). Findings remain exploratory given the small cohort, class imbalance and limited adaptive discrimination.

These are manuscript-reported results, not independently reproduced by executing this repository.

## Reproducibility Checklist

- [ ] Publish the final Stage 1 implementation and its input format.
- [ ] Publish the final nested and fixed-candidate Stage 2 evaluation scripts with configurable paths.
- [ ] Publish the validated SHAP analysis script.
- [x] Provide the IEEE DataPort dataset link.
- [ ] Verify dataset documentation and input compatibility with the released code.
- [ ] Pin dependency versions in `requirements.txt`.
- [ ] Record random seeds, splitting logic, model hyperparameters, and environment details.
- [ ] Verify that clean-environment execution reproduces the manuscript tables and figures.
- [ ] Add an appropriate code license and clarify dataset reuse terms.

## Data Availability

Dataset information and access instructions are provided in the [TUG-STEP dataset record on IEEE DataPort](https://ieee-dataport.org/documents/tug-step-multimodal-dataset-skeleton-temporal-environmental-and-participant-data-fall). Access and reuse are subject to the terms specified on IEEE DataPort.

## Citation

If this repository supports a published manuscript, please cite the corresponding paper. **Add the verified paper title, authors, journal, year, and DOI after publication.**

## Disclaimer

This is a research prototype for TUG-derived assessment. It is **not** a clinically validated fall prediction or diagnostic tool and should not be used as the sole basis for clinical decisions.

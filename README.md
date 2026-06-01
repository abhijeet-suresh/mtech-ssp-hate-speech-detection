# Multimodal Hierarchical Hate Speech Detection for Indian Languages

**MTech Semester 2 | Speech Signal Processing (SSP) Project**  
**Languages**: Malayalam · Tamil · Telugu  
**Modalities**: Audio (Mel-spectrogram) + Text (IndicBERT / XLM-RoBERTa)

---

## Overview

This project develops a **multimodal hierarchical hate speech classifier** for spoken Indian-language content. Given an audio utterance and its text transcript, the system performs two-stage classification:

1. **Binary stage** — Hate vs. Non-Hate  
2. **Subclass stage** (hate utterances only) — Gender · Political · Religious · Personal Defamation

Audio and text representations are fused using a selective cross-modal attention mechanism, and both IndicBERT and XLM-RoBERTa are explored as text encoders. The final model achieves **96.43% binary accuracy** and **53.8% subclass accuracy** on the Malayalam subset of the dataset.

A conference paper draft (`SELECT/paper/multilabel_ssp.pdf`) was produced as part of this work.

---

## Dataset

The dataset (`hatespeech_multi_lang/`) is **not included** in this repository — it requires a signed license agreement. It can be requested from the dataset authors.

| Language  | Hate | Non-Hate | Total |
|-----------|------|----------|-------|
| Malayalam | 517  | 416      | 933   |
| Tamil     | 262  | 297      | 559   |
| Telugu    | 393  | 208      | 601   |

**Hate subclasses (all languages combined):**

| Subclass              | Malayalam | Tamil | Telugu |
|-----------------------|-----------|-------|--------|
| Personal Defamation   | 196       | 75    | 132    |
| Political             | 128       | 43    | 68     |
| Religious             | 101       | 71    | 82     |
| Gender                | 92        | 73    | 111    |

**File naming convention:**  
`<BinaryClass>_<Language>_<SubjectID>_<ClassLabel>_<Gender>_<MainNum>_<SubNum>.WAV`  
Example: `H_ML_001_C_F_044_001.WAV` → Hate, Malayalam, Subject 001, Personal Defamation, Female speaker.

Each language folder contains:
- `Audio/` — `.wav` utterance files  
- `Text/` — Excel file with transcripts, file names, and class labels

---

## Architecture

The model is built in three modules:

### 1. Audio Encoder
- Mel-spectrogram extraction (16 kHz, 128 mel bins, 10s max duration)
- CNN-based encoder with attention pooling
- Output: 256-dim audio embedding

### 2. Text Encoder
- Tokenizer: **IndicBERTv2** (`ai4bharat/IndicBERTv2-MLM-only`) — best results  
- Also tested: **XLM-RoBERTa** (`xlm-roberta-base`)
- CLS-token or attention-pooled output: 768-dim text embedding

### 3. Selective Fusion + Hierarchical Classifier
- Cross-modal attention between audio and text embeddings (fusion dim: 512)
- **Stage 1**: Binary classification head (Hate / Non-Hate)
- **Stage 2**: Subclass head (4-class, applied only to predicted hate samples)
- Loss: Weighted cross-entropy for both stages

![Model Architecture](SELECT/paper/fig_architecture.png)

---

## Results

All results are on the **Malayalam** split (933 samples, 80/20 train-test split, evaluated on test set of 140 samples).

### Binary Classification — Hate vs. Non-Hate

| Model                          | Accuracy | F1 (macro) |
|-------------------------------|----------|------------|
| Baseline — Audio only (H2)    | 88.57%   | 0.886      |
| Selective Fusion — XLM-RoBERTa| —        | 0.886      |
| **Selective Fusion — IndicBERT** | **96.43%** | **0.964** |

Detailed report (best model):

|           | Precision | Recall | F1    | Support |
|-----------|-----------|--------|-------|---------|
| NON_HATE  | 0.925     | 1.000  | 0.961 | 62      |
| HATE      | 1.000     | 0.936  | 0.967 | 78      |
| **Macro avg** | **0.963** | **0.968** | **0.964** | 140 |

### Subclass Classification — Hate Type

| Subclass            | F1 Score |
|---------------------|----------|
| Gender              | 0.606    |
| Personal Defamation | 0.583    |
| Religious           | 0.524    |
| Political           | 0.424    |
| **Subclass Accuracy** | **53.8%** |

### Text Encoder Comparison (XLM-RoBERTa → IndicBERT)

| Metric           | XLM-RoBERTa | IndicBERT | Δ        |
|-----------------|-------------|-----------|----------|
| Binary F1        | 0.886       | 0.964     | +8.8%    |
| Subclass Acc     | 46.2%       | 53.8%     | +16.6%   |
| Religion F1      | 0.419       | 0.524     | +25.0%   |
| Political F1     | 0.091       | 0.424     | +366.2%  |

### Visualizations

| Figure | Description |
|--------|-------------|
| ![t-SNE](SELECT/tsne_multilabel.png) | t-SNE of multi-label embeddings |
| ![Overlap Heatmap](SELECT/overlap_heatmap.png) | Class overlap heatmap |
| ![Error t-SNE](SELECT/misclassifications_tsne.png) | Misclassification clusters |
| ![Confidence](SELECT/error_confidence_analysis.png) | Error confidence analysis |

---

## Repository Structure

```
SSP/
├── multimodal_pipeline.py                   # Full model pipeline (XLS-R + IndicBERT + CrossModalAttention)
│
├── SELECT/                                  # Final, clean implementation
│   ├── Hate_Speech_Final_Clean.ipynb        # Final clean model notebook
│   ├── Hate_Speech_Selective_Fusion_Clean.ipynb   # Selective fusion — XLM-RoBERTa
│   ├── Hate_Speech_Selective_Fusion_Clean1.ipynb  # Selective fusion — IndicBERT (BEST)
│   ├── error_analysis_report.xlsx
│   ├── misclassification_manual_review.xlsx
│   ├── tsne_multilabel.png
│   ├── overlap_heatmap.png
│   ├── error_confidence_analysis.png
│   ├── misclassifications_tsne.png
│   └── paper/
│       ├── multilabel_ssp.pdf               # Conference paper draft
│       ├── fig_architecture.png
│       ├── fig_tsne.png
│       ├── fig_overlap_heatmap.png
│       ├── fig_error_tsne.png
│       ├── fig_confidence.png
│       └── model_architecture.png
│
├── hate_speech_detection.ipynb              # Multimodal clean reference notebook
├── Hate_Speech_H2.ipynb                    # Hierarchical model v2 (with t-SNE)
├── Hate_Speech_H1.ipynb                    # Early hierarchical model
├── Hate_Speech_H1-IndicBERT.ipynb          # H1 with IndicBERT text encoder
├── Hate_Speech_H1-Copy1.ipynb              # H1 working copy
├── Hate_Speech_Project_Plan.html           # Project plan document
├── Speechprojectpipeline.docx              # Pipeline documentation
├── architecture_diagram.png
├── tsne_multilabel.png
├── overlap_heatmap.png
├── error_confidence_analysis.png
├── misclassifications_tsne.png
├── error_analysis_report.xlsx
├── misclassification_manual_review.xlsx
│
└── BASELINE WRITINGS/                      # Baseline model and early experiments
    ├── baseline.ipynb                       # Audio-only CNN baseline
    ├── BASELINE DOCUMENT.pdf
    ├── BASELINE 1.txt
    ├── Hierachial Classification.txt
    ├── hieclasscode.txt
    ├── Multimodal Hierarchical Hate Speech Classification for Indian Languages.pptx
    └── [result images]
```

**Not in repo (gitignored):**
- `hatespeech_multi_lang/` — raw dataset (requires license)
- `DATASETS/` — dataset zip archives
- `*.pth` — model checkpoints (1–2 GB)
- `*.pkl` — mel-spectrogram cache
- `TUTORIALS/` — course tutorial notebooks

---

## Setup & Requirements

### Hardware Used
- GPU: NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM)
- RAM: 24 GB

### Python Environment

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install librosa soundfile pandas numpy scikit-learn matplotlib seaborn
pip install transformers sentencepiece openpyxl
pip install accelerate tqdm
```

Key library versions:
- PyTorch ≥ 2.0
- Transformers ≥ 4.35
- librosa ≥ 0.10

### Data Setup

1. Obtain the dataset (`hatespeech_multi_lang/`) by signing the license agreement in `DATASETS/LICENSE_AGREEMENT_hatespeech_dataset.pdf`
2. Place it in the project root so the path matches the `Config` class in each notebook:
   ```
   SSP/hatespeech_multi_lang/
       Malayalam/
           Audio/   ← .wav files
           Text/    ← ML-AT-Mapping.xlsx
       Tamil/
       Telugu/
   ```

---

## How to Run

### Recommended entry point (best results)

Open `SELECT/Hate_Speech_Selective_Fusion_Clean1.ipynb` and run all cells.

This notebook:
- Loads the Malayalam dataset
- Builds mel-spectrogram cache on first run (saved as `mel_cache.pkl`)
- Trains the Selective Fusion model with IndicBERT text encoder for up to 100 epochs
- Evaluates binary and subclass classification
- Generates t-SNE and error analysis plots
- Saves the best model to `best_model.pth`

### Alternative notebooks

| Notebook | Purpose |
|----------|---------|
| `SELECT/Hate_Speech_Final_Clean.ipynb` | Minimal clean implementation |
| `SELECT/Hate_Speech_Selective_Fusion_Clean.ipynb` | Selective fusion with XLM-RoBERTa |
| `hate_speech_detection.ipynb` | Full multimodal reference with install instructions |
| `Hate_Speech_H2.ipynb` | Hierarchical model with t-SNE visualization |
| `BASELINE WRITINGS/baseline.ipynb` | Audio-only CNN baseline |

### Using the pipeline script

`multimodal_pipeline.py` provides a standalone, importable implementation of the full model (XLS-R audio encoder + IndicBERT text encoder + CrossModalAttention fusion) for use outside Jupyter:

```bash
python multimodal_pipeline.py
```

Update `DATA_ROOT` inside `main()` to point to your dataset path before running.

---

## Model Architecture Details

```
Input
  ├── Audio (.wav) ──→ Mel-spectrogram ──→ CNN Encoder ──→ Audio Embedding (256-dim)
  └── Text (transcript) ──→ IndicBERT Tokenizer ──→ IndicBERT ──→ Text Embedding (768-dim)
                                                          ↓
                                         Selective Cross-Modal Attention
                                              Fusion Layer (512-dim)
                                                          ↓
                              ┌───────────────────────────┤
                              ↓                           ↓
                    Binary Classifier             Subclass Classifier
                   (Hate / Non-Hate)    (Gender / Political / Religious / Defamation)
```

Total parameters: ~282M (dominated by IndicBERT)

---

## Key Findings

- **IndicBERT significantly outperforms XLM-RoBERTa** for this task — especially for the Political subclass (+366% F1), likely because IndicBERT is trained on Indian language corpora and better captures culturally specific political speech.
- **Binary classification is near-perfect** at 96.43% — the audio + text fusion reliably separates hate from non-hate.
- **Subclass classification remains challenging** (53.8%), particularly for Political content which often overlaps lexically with Personal Defamation.
- **Class imbalance** (Non-Hate is ~44% of data, Personal Defamation dominates hate subclasses at ~38%) was handled with weighted cross-entropy.
- The **t-SNE embeddings** show clear binary-class separation but significant overlap between hate subclasses, validating the difficulty of fine-grained classification.

---

## Acknowledgements

- Dataset sourced from YouTube videos under a restricted license for academic use
- Pretrained models: `ai4bharat/IndicBERTv2-MLM-only`, `xlm-roberta-base`, `facebook/wav2vec2-xls-r-300m` via HuggingFace
- Course: Speech Signal Processing, MTech Semester 2

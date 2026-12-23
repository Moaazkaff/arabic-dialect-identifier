# Arabic Dialect Identifier

Speech Processing course term project. The system takes a short Arabic voice recording and predicts its variety: **Egyptian, Levantine, Gulf, Maghrebi, or Modern Standard Arabic (MSA)**.

**Team:** Moaaz Abdelmonem Gouda, [teammate name]

## Dataset

[MADIS-5](https://huggingface.co/datasets/badrex/MADIS5-spoken-arabic-dialects) (Abdullah et al., Interspeech 2025).

- 4,854 recordings, about 11.8 hours, five classes
- Sources: Radio, TED Talks, TV Dramas, Theatre
- License: CC BY-NC-ND (non-commercial). The data is **not** included in this repo; the notebook downloads it from Hugging Face.

## Method

1. Load audio at 16 kHz mono, trim silence, cut or pad to 5 seconds (6 near-empty clips removed, 4,848 kept).
2. Split 70/15/15 (train/validation/test), stratified by dialect and source. The test set is used once.
3. Features: 40 MFCCs per frame (25 ms window, 10 ms hop), summarized over time with mean and standard deviation (80 features).
4. Models: SVM (RBF kernel, with `StandardScaler`) and Random Forest. Settings chosen on the validation set only.
5. Extra experiment: Egyptian vs. non-Egyptian (binary).

## Results (test set, 728 recordings)

| Experiment | Accuracy | Macro-F1 | Baseline |
|---|---|---|---|
| 5 dialects (SVM, C=10, gamma=0.03) | 89.3% | 0.890 | 23.8% |
| Egyptian vs. non-Egyptian (SVM) | 96.4% | 0.947 | 76.7% |

Binary model: Egyptian precision 0.993, recall 0.853. The margin of error is about ±2.3% for the 5-class result.

Feature ablation (best validation accuracy, SVM):

| Features | Val accuracy |
|---|---|
| MFCC mean + std (final) | 87.6% |
| MFCC mean | 84.6% |
| MFCC + delta + delta-delta, mean + std | 73.9% |
| MFCC + delta + delta-delta, mean only | 59.4% |

Random Forest on the final features: 80.2% (validation).

![Confusion matrix](confusion_matrix.png)

## Limitations

- **The recording source is tied to the dialect.** For example, most Maghrebi clips are Radio, and no Maghrebi or MSA clips are from TV Dramas.
- **Cross-source test:** training on three sources and testing on the fourth gave 11% to 26% accuracy (chance is 20%). The 89.3% result comes from a random split where all sources appear in both train and test, so part of it likely reflects the recording conditions and not only the dialect.
- Channel normalization (removing each clip's mean MFCC) did not fix this: validation accuracy fell to 65.5% and cross-source scores stayed near chance.
- No speaker IDs, so the same speaker may appear in train and test.
- Averaging over time discards rhythm and sequence information.
- Small dataset (about 11.8 hours).
- Non-commercial license.

## Repository

```
notebook.ipynb          full pipeline: data, features, models, evaluation, prediction
models/                 saved models (dialect_svm.joblib, egyptian_binary.joblib)
split_idx.npz           the train/validation/test split
labels.npy, domains.npy, seg_ids.npy, lengths.npy, features_240.npy
confusion_matrix.png
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Run the notebook from the top. It downloads the dataset and rebuilds the audio array (about 1.5 GB in memory, not stored in the repo).

To predict a new recording, use `predict_dialect("file.wav")` from the notebook.

## Reference

Abdullah, B. M., Baas, M., Möbius, B., Klakow, D. (2025). *Voice Conversion Improves Cross-Domain Robustness for Spoken Arabic Dialect Identification.* Interspeech 2025.
# Arabic Dialect Identifier

Speech Processing course term project. The system takes a short Arabic voice recording and predicts its variety: **Egyptian, Levantine, Gulf, Maghrebi, or Modern Standard Arabic (MSA)**.

**Team:** Moaaz Abdelmonem Gouda, Omar Said Ahmed

## Dataset

[MADIS-5](https://huggingface.co/datasets/badrex/MADIS5-spoken-arabic-dialects) (Abdullah et al., Interspeech 2025).

- 4,854 recordings, about 11.8 hours, five classes (4,848 kept after removing 6 near-empty clips)
- Four sources: Radio, TED Talks, TV Dramas, Theatre
- License: CC BY-NC-ND (non-commercial). The data is **not** included in this repo; the notebooks download it from Hugging Face.

The source is strongly tied to the dialect. For example, most Maghrebi clips are Radio, and no Maghrebi or MSA clips are from TV Dramas. This shaped the whole project (see below).

| Dialect | Radio | TED Talks | TV Dramas | Theatre |
|---|---|---|---|---|
| Egyptian | 97 | 391 | 316 | 327 |
| Gulf | 262 | 353 | 283 | 69 |
| Levantine | 191 | 398 | 286 | 278 |
| Maghrebi | 571 | 119 | 0 | 186 |
| MSA | 263 | 65 | 0 | 393 |

## Approach

The project has two pipelines. The first is the baseline, and the second fixes the problem the baseline revealed.

### Pipeline 1: MFCC baseline (`notebook.ipynb`)

1. 16 kHz mono, trim silence, cut or pad to 5 seconds.
2. Random 70/15/15 split, stratified by dialect and source.
3. 40 MFCCs, summarized over time with mean and standard deviation (80 features).
4. SVM (RBF, with `StandardScaler`) and Random Forest, tuned on validation only.

| Experiment (test, 728 clips) | Accuracy | Macro-F1 | Baseline |
|---|---|---|---|
| 5 dialects, SVM (C=10, gamma=0.03) | 89.3% | 0.890 | 23.8% |
| Egyptian vs. non-Egyptian, SVM | 96.4% | 0.947 | 76.7% |

Feature ablation (best validation accuracy, SVM): MFCC mean + std 87.6%, MFCC mean 84.6%, adding delta and delta-delta 73.9%. Random Forest on the best features: 80.2%.

**The problem.** The same features predict the recording **source** with 94.5% accuracy. When trained on three sources and tested on the fourth, accuracy dropped to **11% to 26%**, which is chance level (20%). Removing each clip's mean MFCC (channel normalization) did not help. So the 89.3% reflects a random split where all sources appear in both train and test, and it overstates how well the model identifies dialect on new recording conditions.

### Pipeline 2: Whisper embeddings, evaluated on an unseen source (`notebook_v2.ipynb`)

1. **Held-out test source: TED Talks.** It is the only large source with all five dialects. It is never used for training or tuning (1,326 test clips; 3,522 development clips from Radio, TV Dramas and Theatre).
2. **Features:** the encoder of a pretrained [Whisper](https://huggingface.co/openai/whisper-small) model. For every layer, mean and standard deviation over the frames that cover real speech.
3. **Model selection** used leave-one-source-out folds on the development sources only.
4. **Classifier:** logistic regression (`StandardScaler`, `C=0.01`, `class_weight="balanced"`).

Findings on the development folds (average macro-F1 over three held-out sources):

| Choice | Dev macro-F1 |
|---|---|
| MFCC statistics (baseline, cross-source) | at chance |
| Whisper-base, last layer, logistic regression | 0.423 |
| Whisper-base, last layer, balanced | 0.443 |
| Whisper-base, SVM (RBF) | 0.31 to 0.34 |
| Whisper-small, last layer (layer 12) | 0.467 |
| **Whisper-small, layer 9, balanced** | **0.547** |

The best layer is in the upper-middle of the encoder (layer 9 of 12), not the last one. The RBF SVM transferred worse than the linear model.

**Results on the held-out source (TED Talks, 1,326 clips):**

| Model | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| Whisper-base, last layer (first test) | 44.0% | 0.414 | 0.483 |
| **Whisper-small, layer 9, balanced (second test)** | **51.7%** | **0.480** | **0.531** |

Baselines: 30% (always guessing Levantine) and 20% (chance). The margin of error is about ±2.7%. The second model was chosen using the development folds only, but TED Talks was evaluated twice, so the first result is the untouched one. `C=0.003` and `C=0.01` tied on the development folds, and the test used `C=0.01`.

![Confusion matrix](confusion_matrix_v2_small.png)

Main error patterns on TED Talks: Gulf clips are often labeled MSA or Levantine (Gulf recall 32%), and MSA is over-predicted (precision 12.5%).

## Limitations

- **Accuracy on a new recording source is about 52%.** The 89.3% from the random split is not a fair estimate of real-world performance.
- The source is tied to the dialect in this dataset, so any model trained on it can learn recording conditions in addition to dialect.
- One held-out source only. A different held-out source would give a different number.
- Small test classes on TED Talks (65 MSA, 119 Maghrebi), so their individual scores are noisy.
- No speaker IDs, so the same speaker may appear in train and test in the random-split baseline.
- Dialect labels come from the dataset's authors and were not verified by us.
- Non-commercial license.

## Repository

```
notebook.ipynb              Pipeline 1: MFCC baseline
notebook_v2.ipynb           Pipeline 2: Whisper embeddings, held-out source
app.py                      Gradio app (Whisper-small, layer 9)
models/                     saved models
split_idx.npz, split_v2.npz train/validation/test splits
labels.npy, domains.npy, seg_ids.npy, lengths.npy, features_240.npy
confusion_matrix*.png
Dockerfile, docker-compose.yml, requirements-app.txt
k8s/                        Kubernetes namespace, deployment and service
requirements.txt            for the notebooks
```

The large arrays (`X_audio.npy`, the Whisper embeddings) are not in the repo. The notebooks rebuild them.

## How to run

**Notebooks**

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `notebook.ipynb` first. It builds the audio array (about 1.5 GB) that `notebook_v2.ipynb` loads. The Whisper embedding steps run best on a GPU (about 16 minutes for Whisper-small on an RTX A1000).

**App, locally**

```bash
pip install torch transformers gradio librosa soundfile scikit-learn joblib
python app.py
```

Open `http://localhost:7860`. The first start downloads the Whisper-small weights (about 1 GB). Record with the microphone or upload a file.

**App, with Docker**

```bash
docker compose up --build
```

The image includes the Whisper weights (about 3 to 4 GB in total, built with CPU-only PyTorch).

**App, on Kubernetes**

```bash
minikube start --memory=6144
minikube image load arabic-dialect-identifier:v2
kubectl apply -f k8s/
kubectl get pods -n dialect
kubectl port-forward -n dialect service/dialect-app 7860:80
```

Open `http://localhost:7860`. Browsers only allow the microphone on `localhost` or HTTPS, so use the port-forward address, not the minikube IP.

## Reference

Abdullah, B. M., Baas, M., Möbius, B., Klakow, D. (2025). *Voice Conversion Improves Cross-Domain Robustness for Spoken Arabic Dialect Identification.* Interspeech 2025.

Radford, A. et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
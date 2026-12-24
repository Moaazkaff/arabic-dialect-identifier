import joblib
import numpy as np
import librosa
import torch
import gradio as gr
from transformers import WhisperFeatureExtractor, WhisperModel

SR = 16000
TARGET = 5 * SR
MIN_LEN = int(0.5 * SR)
LAYER = 9
MODEL_NAME = "openai/whisper-small"

device = "cuda" if torch.cuda.is_available() else "cpu"
fe = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
enc = WhisperModel.from_pretrained(MODEL_NAME).encoder.to(device).eval()
clf = joblib.load("models/dialect_whisper_small_l9.joblib")


def embed(y):
    feats = fe([y], sampling_rate=SR, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        hs = enc(feats, output_hidden_states=True).hidden_states[LAYER]
    n = max(1, len(y) // 320)
    frames = hs[0, :n].cpu().numpy()
    return np.concatenate([frames.mean(axis=0), frames.std(axis=0)]).reshape(1, -1)


def predict(path, threshold):
    if path is None:
        return None, "Please record or upload an audio clip."
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < MIN_LEN:
        return None, "The recording is too short or silent."
    y = y[:TARGET]
    p = clf.predict_proba(embed(y))[0]
    probs = {str(c): float(v) for c, v in zip(clf.classes_, p)}
    best = max(probs, key=probs.get)
    if probs[best] < threshold:
        return probs, "Not sure"
    return probs, best


css = ".rtl {direction: rtl; text-align: right;}"

with gr.Blocks(theme=gr.themes.Soft(), css=css) as demo:
    gr.Markdown("# محدد اللهجات العربية\nسجّل أو ارفع مقطعًا صوتيًا قصيرًا لمعرفة اللهجة.",
                elem_classes="rtl")
    gr.Markdown("Accuracy is about 52% on recordings from sources the model has not seen, "
                "so treat the result as a guess, not a fact.")
    audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                     label="Audio (record or upload)")
    threshold = gr.Slider(0.2, 0.9, value=0.4, step=0.05,
                          label="Confidence threshold (below this: Not sure)")
    button = gr.Button("Identify dialect", variant="primary")
    chart = gr.Label(num_top_classes=3, label="Top 3 dialects")
    verdict = gr.Textbox(label="Result", interactive=False)
    button.click(predict, inputs=[audio, threshold], outputs=[chart, verdict])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
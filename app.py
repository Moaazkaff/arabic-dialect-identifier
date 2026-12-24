import joblib
import numpy as np
import librosa
import gradio as gr

SR = 16000
TARGET = 5 * SR
MIN_LEN = int(0.5 * SR)
HOP = 160
NFFT = 400

model = joblib.load("models/dialect_svm.joblib")


def extract(y):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40, n_fft=NFFT, hop_length=HOP)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def predict(path, threshold):
    if path is None:
        return None, "Please record or upload an audio clip."
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < MIN_LEN:
        return None, "The recording is too short or silent."
    y = y[:TARGET]
    x = extract(y).reshape(1, -1)
    p = model.predict_proba(x)[0]
    probs = {str(c): float(v) for c, v in zip(model.classes_, p)}
    best = max(probs, key=probs.get)
    if probs[best] < threshold:
        return probs, "Not sure"
    return probs, best


css = ".rtl {direction: rtl; text-align: right;}"

with gr.Blocks(theme=gr.themes.Soft(), css=css) as demo:
    gr.Markdown("# محدد اللهجات العربية\nسجّل أو ارفع مقطعًا صوتيًا قصيرًا لمعرفة اللهجة.",
                elem_classes="rtl")
    audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                     label="Audio (record or upload)")
    threshold = gr.Slider(0.3, 0.9, value=0.5, step=0.05,
                          label="Confidence threshold (below this: Not sure)")
    button = gr.Button("Identify dialect", variant="primary")
    chart = gr.Label(num_top_classes=3, label="Top 3 dialects")
    verdict = gr.Textbox(label="Result", interactive=False)
    button.click(predict, inputs=[audio, threshold], outputs=[chart, verdict])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
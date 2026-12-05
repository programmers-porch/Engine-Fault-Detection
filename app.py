import json, pathlib
import numpy as np, joblib, librosa, gradio as gr
import features as F

D = pathlib.Path(__file__).parent / "model"
MODEL = joblib.load(D / "model.pkl"); SCALER = joblib.load(D / "scaler.pkl"); LE = joblib.load(D / "label_encoder.pkl")
CFG = json.load(open(D / "feature_config.json"))
FEATS, TEMP, TAU = CFG["features"], CFG["temperature"], CFG["reject_tau"]
MAX_SECONDS = 60          # only the first 60 s are analysed (training used <= 8 segments of 5 s)

def predict(path):
    if path is None: raise gr.Error("Please upload or record an engine audio clip.")
    try: y, _ = librosa.load(path, sr=F.TARGET_SR, mono=True, duration=MAX_SECONDS)
    except Exception as e: raise gr.Error(f"Could not read this audio file: {e}")
    if len(y) < F.TARGET_SR * 0.5 or np.max(np.abs(y)) < 1e-4: raise gr.Error("Audio is too short or silent (need at least 0.5 s of sound).")
    y = F.normalize_audio(y.astype(np.float32), CFG["normalization"])
    segs = [s for s, _ in F.segment_recording(y)]
    X = np.array([[F.extract_features(s)[n] for n in FEATS] for s in segs])
    P = MODEL.predict_proba(SCALER.transform(X)); mp = P.mean(0); k = int(mp.argmax())
    ent = float(-(mp * np.log(mp + 1e-12)).sum() / np.log(len(mp)))
    agree = float((P.argmax(1) == k).mean()); review = bool(mp[k] < TAU)
    probs = {str(c): float(p) for c, p in zip(LE.classes_, mp)}
    verdict = f"### Predicted: **{LE.classes_[k]}**  \n" + ("⚠️ **Low confidence - treat as uncertain / get a mechanic to check.**" if review else "Confidence is moderate (see caveats below).")
    detail = (f"- Segments analysed: **{len(segs)}** (5 s each)  \n- Segments agreeing with the final label: **{agree:.0%}**  \n"
              f"- Top-class probability: **{mp[k]:.2f}** (review threshold {TAU:.2f})  \n- Normalised entropy: **{ent:.2f}** (0 = certain, 1 = uniform)")
    return probs, verdict, detail

CAVEATS = """**Research demo - not a diagnostic tool.**  
Trained on ~228 short web-sourced clips with three coarse labels. On 57 held-out recordings it got **73.7 % accuracy / 0.73 macro-F1** (no better than the earlier baseline), and part of that accuracy comes from dataset artifacts (clip length / padding). The confidence score is only a weak signal of correctness. Never use this to decide whether a vehicle is safe to drive."""
with gr.Blocks(title="AI Mechanic - engine sound classifier") as demo:
    gr.Markdown("# 🔧 AI Mechanic - engine sound classifier\nUpload or record an engine clip (ideally 5-30 s). Classes: **Engine Issue**, **Non engine issue**, **Normal engine**.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Engine audio")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Class probabilities (mean over segments)")
            verdict = gr.Markdown(); detail = gr.Markdown()
    btn.click(predict, audio, [label, verdict, detail])
    gr.Markdown(CAVEATS)
if __name__ == "__main__":
    demo.launch()

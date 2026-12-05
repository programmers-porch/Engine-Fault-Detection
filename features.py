"""Preprocessing + feature extraction, copied verbatim from the training code (am_lib.py) so inference matches training."""
import numpy as np, librosa
TARGET_SR, SEG_DUR = 16000, 5
N_MFCC, N_FFT, HOP, N_MELS, FMIN, FMAX = 20, 2048, 512, 128, 0.0, 8000.0
MAX_SEGS, MIN_TAIL = 8, 0.5
PAD_MODE, NORM_MODE = "zero", "peak"

def normalize_audio(y, mode=NORM_MODE):
    if mode == "peak":
        p = np.max(np.abs(y)); return y / p if p > 0 else y
    if mode == "rms":
        r = np.sqrt(np.mean(y ** 2)); return y * (10 ** (-20 / 20) / r) if r > 0 else y
    return y

def pad_to_length(y, n, mode=PAD_MODE):
    if len(y) >= n: return y[:n]
    return np.pad(y, (0, n - len(y)))

def segment_recording(y, overlap=0.0, sr=TARGET_SR, seg_dur=SEG_DUR, max_segs=MAX_SEGS):
    L, n = int(seg_dur * sr), len(y)
    if n < L: return [(pad_to_length(y, L).astype(np.float32), n / L)]
    hop = int(L * (1 - overlap)); starts = list(range(0, n - L + 1, hop))
    segs = [(y[s:s + L].astype(np.float32), 1.0) for s in starts]
    tail = y[starts[-1] + L:]
    if overlap == 0 and len(tail) >= MIN_TAIL * L: segs.append((pad_to_length(tail, L).astype(np.float32), len(tail) / L))
    if len(segs) > max_segs:
        idx = np.linspace(0, len(segs) - 1, max_segs).round().astype(int); segs = [segs[i] for i in idx]
    return segs

def extract_features(y, sr=TARGET_SR):
    f = {}
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)); P = S ** 2
    mel = librosa.feature.melspectrogram(S=P, sr=sr, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    d1, d2 = librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2)
    for pref, M in (("mfcc", mfcc), ("dmfcc", d1), ("ddmfcc", d2)):
        for i in range(N_MFCC): f[f"{pref}{i+1}_mean"] = M[i].mean(); f[f"{pref}{i+1}_std"] = M[i].std()
    def ms(name, v, pct=False):
        f[f"{name}_mean"] = v.mean(); f[f"{name}_std"] = v.std()
        if pct: f[f"{name}_p10"], f[f"{name}_p90"] = np.percentile(v, [10, 90])
    ms("zcr", librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0])
    ms("centroid", librosa.feature.spectral_centroid(S=S, sr=sr)[0], True)
    ms("bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=sr)[0])
    ms("rolloff", librosa.feature.spectral_rolloff(S=S, sr=sr)[0])
    ms("rms", librosa.feature.rms(S=S, frame_length=N_FFT)[0], True)
    ms("flatness", librosa.feature.spectral_flatness(S=S)[0])
    con = librosa.feature.spectral_contrast(S=S, sr=sr)
    for i in range(con.shape[0]): f[f"contrast{i+1}_mean"] = con[i].mean(); f[f"contrast{i+1}_std"] = con[i].std()
    ms("flux", np.sqrt((np.clip(np.diff(S, axis=1), 0, None) ** 2).sum(axis=0)), True)
    ch = librosa.feature.chroma_stft(S=P, sr=sr, tuning=0.0)
    for i in range(12): f[f"chroma{i+1}_mean"] = ch[i].mean(); f[f"chroma{i+1}_std"] = ch[i].std()
    lm = librosa.power_to_db(mel, ref=1.0)
    f["melstat_mean"], f["melstat_std"], f["melstat_min"], f["melstat_max"] = lm.mean(), lm.std(), lm.min(), lm.max()
    return f

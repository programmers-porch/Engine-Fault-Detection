---
title: AI Mechanic Engine Sound Classifier
emoji: 🔧
colorFrom: gray
colorTo: blue
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# AI Mechanic - engine sound classifier (research demo)

ExtraTrees on 182 engineered audio features (MFCC, spectral, temporal, chroma, log-Mel stats) over 5-second segments, with mean-probability aggregation per recording.

- Held-out test (57 recordings): 73.7 % accuracy, 0.73 macro-F1.
- Known limitations: tiny web-sourced dataset, padding/duration shortcut, weak confidence signal. Not for real diagnosis.

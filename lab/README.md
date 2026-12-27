---
title: UrduBot Lab
emoji: 📖
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 6.15.0
python_version: "3.12"
app_file: app.py
short_description: Compare six Urdu and English LoRA adapters on one prompt
models:
- Qwen/Qwen2.5-0.5B
- doooodaaaahhhh/UrduBot-V6
- doooodaaaahhhh/UrduBot-Adapters
---

# UrduBot Lab

[Run the app](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot-Lab) · [GitHub](https://github.com/Abdullah-Farooq-5/UrduBot) · [Report](https://github.com/Abdullah-Farooq-5/UrduBot/blob/main/report/UrduBot.pdf)

A live Urdu and English comparison built by Abdullah Farooq and Huzaifa Ali Satti. Select one adapter or compare two using the same prompt and decoding settings. The app loads a shared Qwen2.5-0.5B base and six named PEFT adapters from pinned revisions. A comparison generates two answers in sequence in one GPU allocation.

The default pair isolates full continual pretraining before the same supervised recipe. V3 CPT and V3 Direct test a shorter pretraining schedule. V4 and V5 explore changes to translation refinement and instruction data. See the [adapter release](https://huggingface.co/doooodaaaahhhh/UrduBot-Adapters) for evaluation results and the [V6 model card](https://huggingface.co/doooodaaaahhhh/UrduBot-V6) for limitations.

Each prompt is independent. Inputs are sent to the Space for live generation. Avoid sensitive information. The models can alter facts, dates, negation and currencies. Timing excludes queueing and model loading. Shared GPU capacity and per-user quotas apply.

## Local use

In a fresh Python 3.12 environment, install this directory's requirements and run `python app.py`. The first launch downloads the public weights. Outside a Space, the app uses CUDA if available and falls back to CPU.

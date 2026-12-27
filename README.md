# UrduBot

**How much does Urdu pretraining help a small bilingual assistant?** We adapted [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) with LoRA on T4 GPUs, then tested English retention, instruction following and translation in both directions.

[Live comparison](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot-Lab) · [Browser demo](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot) · [Hugging Face model](https://huggingface.co/doooodaaaahhhh/UrduBot-V6) · [Technical report](report/UrduBot.pdf) · [LaTeX source](report/main.tex) · [Experiment guide](docs/experiments.md) · [Streamlit app](app.py) · [Final training run](08_v6.ipynb)

## Compare the six models

Open [UrduBot Lab](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot-Lab) to run a single model or compare any two on one prompt. Try the default Urdu geography question with V6 and V6 Direct, then try the same question in English. Both sides use greedy decoding and the same input. The Gradio app runs on shared ZeroGPU hardware. Queue times and usage limits apply.

[Gradio source and local setup](lab/README.md) · [Five comparison adapters](https://huggingface.co/doooodaaaahhhh/UrduBot-Adapters) · [Final V6 adapter](https://huggingface.co/doooodaaaahhhh/UrduBot-V6)

## Try UrduBot V6

Compare saved Kaggle responses instantly in the [public demo](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot). Live V6 inference runs on your device and downloads about 1.06 GB of model weights. Use the local Streamlit app to run both variants.

The [model card](https://huggingface.co/doooodaaaahhhh/UrduBot-V6#try-it) includes a runnable Python example for CPU or CUDA. Load the 70.4 MB LoRA adapter with the original Qwen2.5-0.5B base checkpoint. The example downloads both from Hugging Face. It works without the private training files or a Kaggle results ZIP.

## Results

| Model | News EN → UR | News UR → EN | Bilingual judge / 4 |
|---|---:|---:|---:|
| Qwen Base | 5.79 | 9.81 | 0.73 |
| Qwen Instruct | 8.42 | 18.80 | 1.32 |
| V3 direct SFT | 21.62 | 26.34 | 2.13 |
| V3 CPT + SFT | 22.72 | 27.47 | 2.20 |
| V4 | 23.82 | 32.42 | **2.42** |
| V5 | 21.19 | 33.06 | 2.08 |
| V6 Direct | 24.12 | 29.30 | 2.40 |
| **V6** | **25.40** | **35.26** | 2.35 |

News scores are corpus chrF++ on 100 NTREX sentences per direction. The judge evaluated 60 prompts and passed five of six controls. Its ratings are exploratory. [Read the failure cases and uncertainty estimates](docs/experiments.md#v6-results).

- **English replay.** At the same token budget, increasing Urdu from 70% to 80% reduced Urdu perplexity by 0.8% but raised English perplexity by 3.05%. We kept 30% English.
- **V3 comparison.** With identical supervised fine-tuning (SFT), continual pretraining (CPT) won 10 times, tied 42 times and lost 8 times. The mean judge advantage was inconclusive.
- **V6 versus V6 Direct.** With the same two supervised stages, V6 gained 1.28 chrF++ points on English-to-Urdu news and 5.96 in the other direction. The judge comparison was inconclusive with 10 wins, 37 ties and 13 losses for V6.
- **Translation.** V6 combines full CPT with the same two supervised stages as V4. It improved on V4 in five of six translation comparisons. A V6 response still changed 80 rupees into 80 dollars.

[View the paired translation intervals (PDF)](report/effects.pdf)

## Explore the runs

| Notebook | What it covers | Saved run |
|---|---|---|
| [01 · Replay](01_cpt.ipynb) | 70/30 versus 80/20 at equal compute | Colab, 80/20 |
| [02 · Initial SFT](02_sft.ipynb) | Bilingual masking, response stopping and judging | Colab, V2 |
| [03 · Matched experiment](03_v3.ipynb) | Direct SFT versus CPT + SFT | Kaggle, resumed at 900 |
| [04 · Translation](04_v4.ipynb) | LaBSE selection and a specialist baseline | Kaggle |
| [05 · Optional teacher](05_qwen.ipynb) | Candidate generation only, excluded from final training | Source only |
| [06 · Full CPT](06_cpt.ipynb) | 278M tokens with distributed recovery | Kaggle, resumed at 16,920 |
| [07 · V5](07_v5_sft.ipynb) | Alternative instruction mixture | Kaggle, two T4s |
| [08 · V6](08_v6.ipynb) | Two-stage SFT, generation and evaluation | Kaggle, two T4s |
| [09 · V6 Direct](09_v6_direct_sft.ipynb) | Same two SFT stages without CPT | Kaggle, two T4s |

The notebooks preserve run metrics, checkpoints logged during training and available plots. We removed transient widgets, upload controls and installation noise. For a fresh run, follow the setup notes in each notebook. The [experiment guide](docs/experiments.md) covers data sources, preprocessing, private input bundles, recovery and evaluation.

## Streamlit Community Cloud

Select `cloud/streamlit_app.py` on the `main` branch and Python 3.13. Community Cloud uses [cloud/requirements.txt](cloud/requirements.txt). This entry point embeds the public Hugging Face Space. Recorded comparisons load immediately. Live inference downloads V6 into the visitor’s browser on request. No model weights or API keys are needed on the Streamlit server.

## Local demo

The [demo setup](docs/experiments.md#7-local-streamlit-demo) uses a separate environment from preprocessing. The first prompt downloads V6 from Hugging Face if the local archive is missing. Add verified results ZIPs in `runs/sft/` for model switching. It runs on CPU or CUDA and handles one prompt at a time. The local app shares one Qwen model and swaps the selected LoRA weights between requests.

The GitHub repository excludes raw course data, reversible token IDs, model weights and recovery archives. Reproducing training requires the corresponding private inputs.

## Report

Compile [main.tex](report/main.tex) with XeLaTeX alongside the five vector figures in [report/](report/). The report covers the replay ablation, matched SFT experiment, validation curves, statistical intervals and bilingual errors.

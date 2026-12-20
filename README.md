# UrduBot

**A bilingual Urdu–English assistant based on [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).** This CS 417 project is in progress.

We are adapting Qwen2.5-0.5B to Urdu while measuring whether it retains English. We will compare 70/30 and 80/20 Urdu–English training mixtures at an equal token budget, then compare instruction tuning with and without continual pre-training.

## 1. Prepare the Urdu corpus

Run the commands from the repository root in PowerShell with Python 3.13. Replace the source path if your copy of Assignment 1 is elsewhere.

```powershell
$source = 'D:\SEM7\LLM\ASSIGNMENTS\Assignment 1\urdu-bpe\clean'
python scripts/prepare_urdu.py --source "$source"
```

The script reads the three normalized UTF-8 text splits from Assignment 1, which combine Urdu Wikipedia, FineWeb-2 Urdu and the UFAL corpus. Each document ends with `<|endoftext|>`. We remove residual markup and lines with decoding damage, run the original Assignment 1 normalizer again, then check exact document hashes. Cleaning can turn two slightly different pages into identical text, which is why this check comes last.

| Split | Input documents | Retained | Words |
|---|---:|---:|---:|
| Train | 137,073 | 137,057 | 62,716,032 |
| Validation | 1,399 | 1,399 | 689,341 |
| Test | 1,399 | 1,399 | 720,154 |

We removed 15 duplicate training documents and one training copy of a test document. We kept test and validation examples in their original splits. These checks cover exact matches only.

Every row in `data/urdu/*.jsonl` has an ID derived from its original split and one-based document number. The local manifest records file checksums, cleaning counts and the normalizer version. Each run requires a fresh output directory. Use `--out data/urdu-v2` to compare a new run.

**Keep course text private.** Git excludes `data/`, downloaded assets, training outputs and local environments. Only code, documentation and aggregate results belong in the repository. Keep credentials out of source files.

## 2. Encode with Qwen

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/qwen.py
.\.venv\Scripts\python.exe scripts/encode_urdu.py
```

The first run downloads only the [pinned tokenizer and model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987). The inspection script calculates 494,032,768 parameters from the model dimensions. The embedding and output layers share weights.

**Why encode the same text again?** The original Urdu BPE encodes `پاکستان` as `[1525]`. Qwen encodes it as `[67383, 5703, 32311, 132725]`. An ID selects a row of the pretrained embedding table. Feeding the old ID to Qwen selects an unrelated row. Some new IDs exceed 65,535, so the binary files use little-endian unsigned 32-bit integers.

| Split | Qwen tokens including document boundaries |
|---|---:|
| Train | 194,863,037 |
| Validation | 2,143,687 |
| Test | 2,235,283 |

Each document ends in exactly one EOS token (151643). The encoder checks the cleaned file hashes, token range, separator counts and output sizes. It writes `data/tokens/{train,val,test}.bin` and a local manifest linking outputs to inputs.

## Experiment plan

1. Mix English replay text with Urdu by Qwen token count. Hold the total training budget constant.
2. Measure held-out Urdu and English perplexity before and after continued pretraining.
3. Compare direct instruction tuning against instruction tuning after continued pretraining. Use the same bilingual examples and evaluate both paths alongside Qwen Base and Instruct on at least 50 unseen prompts.

The counts above describe data preparation. Model training and evaluation are pending.

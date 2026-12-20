# UrduBot

**A bilingual Urdu–English assistant based on [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).** This CS 417 project is in progress.

We are adapting Qwen2.5-0.5B to Urdu while measuring whether it retains English. We compared 70/30 and 80/20 Urdu–English training mixtures at an equal token budget. We also ran both instruction-tuning paths and are testing an adjustment to response stopping.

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

**Keep course text private.** Git excludes `data/`, downloaded assets, training outputs and local environments. The repository contains code, documentation, original evaluation prompts and aggregate results. Keep credentials out of source files.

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

## 3. Run continual pretraining on a hosted GPU

[Open the notebook in Colab](https://colab.research.google.com/github/Abdullah-Farooq-5/UrduBot/blob/main/01_cpt.ipynb) · [View the source](01_cpt.ipynb)

The notebook is self-contained. Colab and Kaggle can supply the GPU, subject to availability. Use a private session with Internet access. Keep a clean copy of the notebook without output for GitHub.

**Prepare once on CPU.** If you already have `data/urdubot-private.zip`, skip this command. It reads the shuffled Urdu JSONL files from step 1 using Qwen's tokenizer. Encoding the entire corpus in step 2 is optional for this experiment.

```powershell
.\.venv\Scripts\python.exe scripts/pack_urdu.py
```

This sample includes 2,971 training and 47 validation documents from our corpus. It has no test data. Treat token IDs as private because they can be decoded back into text.

**Start small.** Open `01_cpt.ipynb` in Colab, select a GPU runtime and run the cells in order. Upload the private ZIP when prompted. On Kaggle, attach the same ZIP privately and enable GPU and Internet. Leave `RUN = "smoke"` for the first session. A successful check prints the baseline, updates the adapter twice, measures both validation losses and exports a results archive.

| Run | Urdu tokens | English tokens | Optimizer steps |
|---|---:|---:|---:|
| smoke | 7,168 | 3,072 | 2 |
| ur70 | 716,800 | 307,200 | 200 |
| ur80 | 819,200 | 204,800 | 200 |

**Compare fairly.** Start each experiment in a fresh runtime. Only change `RUN`. Each update uses 20 blocks of 256 tokens, with English replay from [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). At the defaults, each experiment processes 1,024,000 input tokens and evaluates 128 fixed blocks per language. This is a pilot using a subset of the corpus. Compare the change from baseline within each language. Two smoke steps are insufficient to measure learning.

**Save results.** The notebook exports the LoRA adapter, configuration, metrics and loss plot in a ZIP. Keep the archive private for review. A separate `resume.pt` retains optimizer state in the run directory. Set `SAVE` to private persistent storage before training if you need to survive a runtime reset. Use only your own checkpoints.

## CPT results

Both Tesla T4 runs used the same base weights, validation blocks, seed, optimizer settings and total input budget. Each trained 540,672 LoRA parameters (rank 8, alpha 16, query and value projections). Lower perplexity is better.

| Initialization or run | Urdu validation PPL | English validation PPL |
|---|---:|---:|
| Qwen2.5-0.5B before CPT | 17.9875 | 27.2857 |
| 70% Urdu, 30% English | 15.8974 | **22.8458** |
| 80% Urdu, 20% English | **15.7703** | 23.5426 |

Both runs improved on the base in both languages. Increasing Urdu from 70% to 80% reduced Urdu perplexity by 0.80% and increased English perplexity by 3.05% relative to the 70% run. This measures next-token prediction on two small validation samples. A single seed cannot establish that the difference generalizes to other runs or to conversation.

**Checkpoint choice.** After inspecting validation results, we gave the two languages equal weight by averaging their validation losses. Exponentiating this mean gives a geometric mean perplexity of 19.0575 for `ur70` and 19.2684 for `ur80`. We selected `ur70` for instruction tuning. This is a post-hoc selection rule.

## 4. Compare bilingual instruction tuning with and without CPT

[Training and generation notebook](02_sft.ipynb) · [Data preparation](scripts/prepare_sft.py) · [Evaluation prompts](prompts.json)

To rebuild the private input bundle, keep both 200-step ZIP files from section 3 in `runs/cpt/` under their original names. Use the environment from section 2. The script checks source revisions, input hashes, baseline metrics and duplicate prompts. It requires a new output path.

```powershell
.\.venv\Scripts\python.exe -m pip install pyarrow==20.0.0 numpy==2.2.6
.\.venv\Scripts\python.exe scripts/prepare_sft.py
```

The preparation script samples and filters public training splits, normalizes whitespace, formats single-turn ChatML and masks the user prompt. The two languages have equal example counts by answer language. The total training set has 249,832 tokens, including 122,143 supervised tokens. Each example fits within 384 tokens without truncation.

| Task | Training per language | Validation per language |
|---|---:|---:|
| Question answering | 512 | 32 |
| Writing | 192 | 12 |
| Translation | 192 | 12 |
| Summarization | 128 | 8 |
| **Total** | **1,024** | **64** |

Sources include [Urdu Instruct by Large Traversaal](https://huggingface.co/datasets/large-traversaal/urdu-instruct) (CC BY-SA 4.0), [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) and [XL-Sum by Hasan et al.](https://huggingface.co/datasets/csebuetnlp/xlsum) (Urdu news summaries, CC BY-NC-SA 4.0). Use the bundle privately for noncommercial coursework. Review source terms before distributing derived material.

### First SFT run

The [original notebook at commit 635e2af](https://github.com/Abdullah-Farooq-5/UrduBot/blob/635e2af025092604331cab2803c5b81afdfdb99f/02_sft.ipynb) trained each adapter for 256 updates on a Tesla T4. Both used AdamW at 0.0001 with a batch of eight examples. Validation loss averages the negative log probability of the assistant tokens, including the end marker. Lower values are better.

| Path | Urdu loss before → after | English loss before → after | Answers at the 128-token limit |
|---|---:|---:|---:|
| Base | — | — | 59/60 |
| Official Instruct | — | — | 20/60 |
| Direct SFT | 2.5234 → 2.1956 | 2.5460 → 2.2579 | 49/60 |
| CPT + SFT | 2.5042 → 2.1497 | 2.5781 → 2.2817 | 38/60 |

CPT + SFT had lower Urdu loss and higher English loss than direct SFT. The original 240 generations included repetition, copied instructions and unexpected script changes. For instance, both adapters answered an English travel-time question correctly, then continued with unrelated characters. A response at the token limit may still contain a correct answer. Validation loss alone cannot establish which model follows instructions better.

### Revised experiment and LLM evaluation

Use a fresh private Colab T4 session with [02_sft.ipynb](02_sft.ipynb). Select **Run all** and upload `data/sft/urdubot-sft.zip` when prompted. A single run trains both paths, generates answers and scores them. No credentials are needed for public model downloads.

- Both paths start again from their original initializations. Direct SFT initializes a new adapter on the base. CPT + SFT starts with the selected adapter and has the extra pretraining budget.
- Both retain the ChatML user turn and assistant prefix. The final assistant target changes from the ChatML end marker to the base model’s native end token. It receives four times the weight of a normal token during training. Validation remains unweighted.
- Each path sees three shuffled passes in the same order, or 768 optimizer updates. Each uses rank 8, alpha 16 and query and value projections. AdamW uses the same learning rate and batch size as the first run.
- The two adapters, untouched base and [official Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) receive identical prompts. All four use greedy decoding, a repetition penalty of 1.08 and a 128-token limit.
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) grades each anonymous answer individually against the prompt and reference on a 0–4 scale. Six known examples check judge behavior and stay outside the scores. Review the checks in `judge.json` before interpreting the comparison. A single same-family judge can share biases with the models under test.
- The 60 prompts cover QA, summarization and translation with ten matched Urdu–English pairs per task. Report prompt-level wins, ties and losses and a paired bootstrap interval for the mean score difference. Resample the ten pairs within each task. This interval describes variability across examples only.

The prompt bank was reviewed during the pilot. The revised comparison is exploratory. Several training and decoding settings changed together, so a difference from the pilot cannot identify the effect of any single change. **Revised results are pending.**

### Save results and recover from a disconnection

Keep the downloaded `urdubot-v2-results.zip` in `runs/sft/`. It includes adapters, validation curves, responses, per-answer judge scores, checks and aggregate statistics. These archives are excluded from Git.

Section 5 also writes `urdubot-v2-models.zip` before judge loading. Save it from the runtime’s Files panel if judging fails. To restore from that ZIP in a new session, run the install and imports cells, then sections 6–7. Without persistent storage, resetting the runtime deletes files that have not been downloaded.

## 5. Local Streamlit demo

Use a separate Python 3.13 environment for inference because the data preparation environment pins a different tokenizer version. Run these commands from the project root in PowerShell.

```powershell
python -m venv runs\demo-env
.\runs\demo-env\Scripts\python.exe -m pip install streamlit==1.50.0 torch==2.8.0 transformers==4.56.2 peft==0.17.1 accelerate==1.10.1 tokenizers==0.22.1
.\runs\demo-env\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

The app loads the chosen adapter directly from the private results archive. It prefers the revised results, then the recovery archive, then `runs/sft/pilot.zip` with a visible warning. The first question downloads the pinned base weights. CPU inference uses float32. A CUDA GPU uses float16. Each prompt is independent, and changing the training path clears the conversation.

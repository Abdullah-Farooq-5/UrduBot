# UrduBot

**A bilingual Urdu–English assistant based on [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).** This CS 417 project is in progress.

We are adapting Qwen2.5-0.5B to Urdu while measuring whether it retains English. We compared 70/30 and 80/20 Urdu–English training mixtures at an equal token budget. We measured the effect of pretraining on instruction following and designed a larger translation experiment.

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

The prompt bank was reviewed during the pilot. The revised comparison is exploratory. Several training and decoding settings changed together, so a difference from the pilot cannot identify the effect of any single change.

### Save results and recover from a disconnection

Keep the downloaded `urdubot-v2-results.zip` in `runs/sft/`. It includes adapters, validation curves, responses, per-answer judge scores, checks and aggregate statistics. These archives are excluded from Git.

Section 5 also writes `urdubot-v2-models.zip` before judge loading. Save it from the runtime’s Files panel if judging fails. To restore from that ZIP in a new session, run the install and imports cells, then sections 6–7. Without persistent storage, resetting the runtime deletes files that have not been downloaded.

### V2 results

Both T4 runs finished 768 updates. On the 60 development prompts the 4B judge gave the following scores. Higher is better. The last column counts responses reaching the generation limit.

| Model | Overall / 4 | Urdu / 4 | English / 4 | Translation / 4 | At limit |
|---|---:|---:|---:|---:|---:|
| Base | 0.767 | 0.867 | 0.667 | 0.35 | 50 |
| Official Instruct | 1.450 | 0.867 | 2.033 | 0.45 | 20 |
| Direct SFT | 1.350 | 0.833 | 1.867 | 0.20 | 3 |
| CPT + SFT | 1.367 | 0.867 | 1.867 | 0.10 | 2 |

CPT + SFT won 5 comparisons, tied 51 and lost 4 against direct SFT. The mean difference was +0.017 with a 95% paired interval of −0.133 to +0.183. This provides no clear evidence of an instruction-following advantage. Only five of six judge controls passed. The judge gave partial credit to an unrelated Urdu summary. The training changes reduced failures to stop, but 18 of 20 CPT + SFT translations scored zero. Inspect actual text alongside scores.

## 5. V3 · Scaling the bilingual experiment

[Training notebook](03_v3.ipynb) · [Data builder](scripts/prepare_v3.py) · [Fresh prompt bank](prompts_v3.json)

**Status** — Inputs and pipeline prepared. Full-scale GPU results pending. No V3 gain is assumed.

### Run the prepared bundle

1. Open the local `03_v3.ipynb` in a fresh Colab GPU session. An A100 with 40 GB or more is recommended. Select **Run all**. This notebook does not require a prior CPT notebook run in the same session.
2. The default uses a private `MyDrive/UrduBot-v3` folder for the input, recovery files and results. Approve the Drive mount only in a trusted session or set `USE_DRIVE=False` to use temporary storage. Allow several GB of free space. Upload `data/v3/urdubot-v3.zip` once. Kaggle supports a private input with the same name and Internet enabled. Save Kaggle outputs privately before ending a session.
3. Resume from persisted checkpoints by rerunning with the same GPU type, libraries and bundle. Each checkpoint includes optimizer state. A changed configuration creates a different run directory. For a new input ZIP, choose a new `ROOT` folder so the cached input is not reused.
4. Save `urdubot-v3-results.zip` under `runs/sft/`. The earlier stages also write a models archive after training and a generations archive before judging. To resume training, retain the whole run directory. Never publish these ZIPs wholesale.

### Training design

- Retain the semester base, Qwen2.5-0.5B. Use the 70/30 mixture selected in the first study. Each of 1,000 CPT updates processes fourteen Urdu and six English blocks of 512 tokens each. The 10,240,000 tokens are split into 7,168,000 from Assignment 1 and 3,072,000 from [WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext). Filter text by script, repeated phrases, word variety and markup. Use 65,536 validation tokens per language. These validation samples differ from the first experiment, so compare PPL within a run.
- Use rank 32, alpha 64 LoRA on the four attention and three feed-forward projections, with 17,596,416 trainable parameters. Peak rates are 0.00008 for CPT and 0.0001 for SFT. Both SFT paths use two epochs, 32 examples per update except the final batch, the same order and 2,722 updates per path. The assistant EOS has double weight. The final update is fixed in advance.
- V3 combines new data, more compute and a different adapter design. The controlled contrast is V3 CPT + SFT versus V3 direct SFT. Comparing V3 to V2 measures the combined changes. It cannot isolate the effect of adding parallel data.

### Data and provenance

The frozen bundle has **43,535 training and 1,380 validation examples**. Training includes 23,050 Urdu targets and 20,485 English targets. Each of 15,790 distinct matched sentence pairs supplies both translation directions. Pair membership is decided before expanding directions. An additional 475 pairs are reserved for validation. Both languages are checked for matching digit sequences, script and length. These rules miss some errors such as mistranslated words, spelled-out numbers and negation.

| Training source | Examples | Use and limitations |
|---|---:|---|
| [Urdu Instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) | 20,006 | Synthetic QA, writing, reasoning and quoted translation pairs. Generated answers can contain factual errors. |
| [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | 6,972 | Match en-US to ur-PK by ID, require matching intent, strong ratings and no localized slots. These are voice-assistant requests. |
| [PIB Parallel](https://huggingface.co/datasets/micahchoo/pib-parallel) | 8,642 | Indian Press Information Bureau releases from the micahchoo alignment release. Enforce a 0.90 similarity threshold, check digits and exclude known machine copies. Unchecked rows can still include machine translations. This formal register differs from everyday Pakistani Urdu. |
| [Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 3,477 | English instruction retention. |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 192 | Filtered original Urdu annotations. |
| Project-generated bilingual patterns | 4,246 | 1,796 translations plus 2,450 fact-based QA and summaries. Programmatic examples cover prices, places and schedules. They are not human annotations. |

V3 excludes XL-Sum from the new training data. The earlier V2 adapter is bundled for evaluation only. V3 Urdu summary supervision is template-based and narrow. Add independently written summaries and natural conversations before making broad claims. Check each dataset's terms before releasing derived material. The [PIB source terms](https://www.pib.gov.in/content/3604_2_CopyrightPolicy.aspx) and the alignment annotations have separate conditions. Code, prompts and aggregate results can be reviewed without distributing the underlying training text.

### Review or rebuild privately

The project does not redistribute the bundle. Use the data environment from section 4, the cleaned local Assignment 1 corpus and the V2 archive in `runs/sft/`. Run the following only to build a new bundle from scratch. Pinned file hashes reject changed downloads.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_v3.py --out data/v3-rebuild
```

The private `data/v3/review.csv` contains 50 training pairs from each of four sources. Keep the ID. Enter `accept`, `edit` (correct either field) or `reject` in the action column. Blank actions retain the automatic selection. For a new pair, append a row with blank ID, source `original`, both language fields and action `add`. Use text you wrote or have permission to use. Do not include personal data, holdout sentences or test questions. Ask two bilingual readers to check meaning, naturalness, gender, names, quantities, dates and negation independently. Resolve disagreements before merging corrections. Keep separate reviewer notes and version the approved sheet privately.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_v3.py --review data/v3/review.csv --out data/v3-reviewed
```

### Evaluation plan

All five models receive the same ChatML prompts, greedy decoding, 1.08 repetition penalty and 160-token cap. The baselines are untouched Qwen Base, official Instruct and V2 CPT + SFT. The two new arms share the same SFT budget. The 60 fresh prompts cover QA, translation and summarization. The judge sees each answer anonymously. Inspect the controls and confidence intervals before comparing small differences.

For translation, separately evaluate [Microsoft NTREX-128](https://github.com/MicrosoftTranslator/NTREX) (Federmann, Kocmi and Xin, 2022, CC BY-SA 4.0) using a frozen sample of 100 distinct news documents, one sentence each, in both directions. English is the original source. Urdu-to-English reverses the references. Report [SacreBLEU chrF++](https://github.com/mjpost/sacrebleu) separately for each direction alongside a blind human assessment of meaning and readability. This sample is not the complete benchmark. The code blocks exact normalized matches to held-out sentence pairs. Near duplicates and prior exposure during base pretraining remain possible.

## 6. Local Streamlit demo

Use a separate Python 3.13 environment for inference because the data preparation environment pins a different tokenizer version. Run these commands from the project root in PowerShell.

```powershell
python -m venv runs\demo-env
.\runs\demo-env\Scripts\python.exe -m pip install streamlit==1.50.0 torch==2.8.0 transformers==4.56.2 peft==0.17.1 accelerate==1.10.1 tokenizers==0.22.1
.\runs\demo-env\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

The app loads the chosen adapter directly from the private results archive. It prefers V3 results or generations, then V2 results or recovery, then `runs/sft/pilot.zip` with a visible warning. The first question downloads the pinned base weights. CPU inference uses float32. A CUDA GPU uses float16. Each prompt is independent, and changing the training path clears the conversation.

# UrduBot experiment guide

[Project overview](../README.md) · [Technical report](../report/UrduBot.pdf) · [V6 results](#v6-results)

## 1. Prepare the Urdu corpus

Run the commands from the repository root in PowerShell with Python 3.13. Replace the source path if your copy of Assignment 1 is elsewhere.

```powershell
$source = '.\data\assignment1\urdu-bpe\clean'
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

[Open the notebook in Colab](https://colab.research.google.com/github/Abdullah-Farooq-5/UrduBot/blob/main/01_cpt.ipynb) · [View the source](../01_cpt.ipynb)

The notebook is self-contained. Colab and Kaggle can supply the GPU, subject to availability. Use a private session with Internet access. The saved output shows the 80% Urdu run. Set RUN to the experiment you intend to reproduce.

**Prepare once on CPU.** If you already have `data/urdubot-private.zip`, skip this command. It reads the shuffled Urdu JSONL files from step 1 using Qwen's tokenizer. Encoding the entire corpus in step 2 is optional for this experiment.

```powershell
.\.venv\Scripts\python.exe scripts/pack_urdu.py
```

This sample includes 2,971 training and 47 validation documents from our corpus. It has no test data. Treat token IDs as private because they can be decoded back into text.

**Start small.** Open `01_cpt.ipynb` in Colab, select a GPU runtime and run the cells in order. Upload the private ZIP when prompted. On Kaggle, attach the same ZIP privately and enable GPU and Internet. Set `RUN = "smoke"` for the first session. A successful check prints the baseline, updates the adapter twice, measures both validation losses and exports a results archive.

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

[Training and generation notebook](../02_sft.ipynb) · [Data preparation](../scripts/prepare_sft.py) · [Evaluation prompts](../prompts.json)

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

Use a fresh private Colab T4 session with [02_sft.ipynb](../02_sft.ipynb). Select **Run all** and upload `data/sft/urdubot-sft.zip` when prompted. A single run trains both paths, generates answers and scores them. No credentials are needed for public model downloads.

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

[Training notebook](../03_v3.ipynb) · [Data builder](../scripts/prepare_v3.py) · [Fresh prompt bank](../prompts_v3.json)

### V3 results

**Both V3 models improved on V2 for news translation.** CPT + SFT ranked first in both directions. The difference between the V3 models was small enough that the ranking could change on another sample. Both V3 paths are available for comparison in the demo.

| Model | English → Urdu chrF++ ↑ | Urdu → English chrF++ ↑ | Mean judge score / 4 ↑ | Responses at token cap / 60 ↓ |
|---|---:|---:|---:|---:|
| Qwen Base | 5.79 | 9.81 | 0.73 | 47 |
| Qwen Instruct | 8.42 | 18.80 | 1.32 | 15 |
| V2 CPT + SFT | 8.13 | 14.63 | 1.23 | 2 |
| V3 Direct SFT | 21.62 | 26.34 | 2.13 | 0 |
| V3 CPT + SFT | **22.72** | **27.47** | **2.20** | 0 |

**Translation.** Each direction uses the same 100 NTREX news documents. chrF++ measures reference overlap, not percent accuracy. CPT added 1.10 points toward Urdu and 1.13 toward English relative to Direct SFT. A post-run paired bootstrap gave approximate 95% intervals of [−0.02, 2.26] and [−0.54, 2.84] points respectively. Both include zero. To reproduce the intervals, draw 10,000 sets of document counts with `np.random.default_rng(20261220).multinomial(100, [.01] * 100, size=10000)` in archive order. Use identical counts for both models, recompute corpus chrF++ for each draw, then take the 2.5th and 97.5th percentiles of the paired differences. These intervals cover document sampling only. We ran one training seed.

**Instruction following.** On 60 separate prompts, CPT + SFT scored higher on 10, tied on 42 and scored lower on 8. The paired mean difference was +0.067 out of 4 (95% bootstrap interval −0.13 to +0.27). Direct SFT led on the 20 short translation prompts, 1.80 vs 1.45. Qwen3-4B-Instruct-2507 passed only 5 of 6 controls. It awarded 2/4 to an unrelated Urdu summary about a cancelled flight when the passage described a power cut interrupting a game. Treat the scores as exploratory.

**Error review.** CPT + SFT answered the Kenya question correctly in English but placed Kenya in America in Urdu (`qa-07`). It changed an open shop to a closed shop in `translation-06-en`. Neither V3 model hit the generation limit on these 60 prompts, yet both made substantial meaning errors. Blind bilingual human evaluation remains pending.

**Training record.** We resumed CPT at step 900 on a Kaggle T4 using FP16 after the Colab T4 run used BF16. Across all 1,000 steps, held-out Urdu perplexity fell from 16.59 to 8.29 and English from 15.82 to 12.28. After 2,722 SFT steps per path, Urdu / English validation losses were 1.052 / 1.615 for Direct SFT and 0.991 / 1.601 for CPT + SFT. These measurements apply to the V3 validation sets.

The private results archive includes the three adapters, metrics, responses and judge records. Its SHA-256 is `44e7ee3c42d40e73af11b98fcfb1f3f01e8dbd05fcbec3490e79e0c8b4a2fa4f`.

### Run the prepared bundle

1. Open the local `03_v3.ipynb` in a fresh Colab GPU session. An A100 with 40 GB or more is recommended. Select **Run all**. This notebook does not require a prior CPT notebook run in the same session.
2. The default uses a private `MyDrive/UrduBot-v3` folder for the input, recovery files and results. Approve the Drive mount only in a trusted session or set `USE_DRIVE=False` to use temporary storage. Allow several GB of free space. Upload `data/v3/urdubot-v3.zip` once. On Kaggle, enable Internet and attach the bundle privately. For recovery, also attach your own CPT `resume.pt`. Only set `REQUIRE_CPT_RESUME=False` when intentionally starting a fresh run. Save Kaggle outputs privately before ending a session.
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

### Evaluation protocol

All five models receive the same ChatML prompts, greedy decoding, 1.08 repetition penalty and 160-token cap. The baselines are untouched Qwen Base, official Instruct and V2 CPT + SFT. The two new arms share the same SFT budget. The 60 fresh prompts cover QA, translation and summarization. The judge sees each answer anonymously. Inspect the controls and confidence intervals before comparing small differences.

For translation, separately evaluate [Microsoft NTREX-128](https://github.com/MicrosoftTranslator/NTREX) (Federmann, Kocmi and Xin, 2022, CC BY-SA 4.0) using a frozen sample of 100 distinct news documents, one sentence each, in both directions. English is the original source. Urdu-to-English reverses the references. Report [SacreBLEU chrF++](https://github.com/mjpost/sacrebleu) separately for each direction alongside a blind human assessment of meaning and readability. This sample is not the complete benchmark. The code blocks exact normalized matches to held-out sentence pairs. Near duplicates and prior exposure during base pretraining remain possible.

## 6. V4 · Everyday translation on one T4

[Data builder](../scripts/prepare_v4.py) · [Kaggle notebook](../04_v4.ipynb) · [Completed run](#v4-results)

V4 continues the V3 CPT + SFT adapter for Qwen2.5-0.5B. V3 remains the controlled comparison for the course. V4 changes the data and adds training time, so a gain cannot be attributed to filtering alone.

### V4 results

The Kaggle T4 run finished all 1,808 updates on 43,387 examples. From 62,651 candidates, the filter retained 9,608 TED2020, 5,721 OpenSubtitles, 1,631 GlobalVoices and 1,040 Tatoeba pairs. Each pair supplied both translation directions. We mixed these with 7,387 instruction and practice examples. We continued the V3 adapter for one pass at a peak learning rate of 0.00004, with a batch of 24 and microbatches of three.

**Step 1,750** minimized the equally weighted mean of the two development losses. Translation loss fell from 1.8801 to 1.5589. Instruction loss rose slightly from 1.4103 to 1.4133. The model improved translation while general instruction following remains uncertain.

| Set | Target | Sentences | V3 CPT + SFT | V4 | V4 − V3 (95% interval) | NLLB-600M |
|---|---|---:|---:|---:|---:|---:|
| NTREX news | Urdu | 100 | 22.72 | 23.82 | +1.10 [−0.10, 2.33] | 50.38 |
| NTREX news | English | 100 | 27.47 | 32.42 | +4.95 [3.23, 6.72] | 58.74 |
| Reused everyday | Urdu | 10 | 24.58 | 35.30 | +10.72 [2.47, 19.14] | 47.84 |
| Reused everyday | English | 10 | 40.99 | 41.31 | +0.32 [−9.96, 10.12] | 62.65 |
| Fresh everyday | Urdu | 12 | 24.97 | 29.68 | +4.71 [−0.59, 9.55] | 54.75 |
| Fresh everyday | English | 12 | 36.18 | 40.99 | +4.81 [−4.26, 14.09] | 66.76 |

All scores are corpus chrF++ (SacreBLEU 2.5.1). The NLLB specialist runs separately and is excluded from the demo and the Qwen adapter. The post-run intervals use the [V3 bootstrap method](#v3-results) with seed 41704 reset for each row, sampling the row's own number of sentences with replacement in archive order. These are descriptive comparisons from one run. Small samples and reuse of earlier prompts limit the conclusions.

**Meaning still breaks.** V4 corrected Kenya's continent in Urdu. It also changed an 80-rupee refund into 80 dollars and invented London and June 25 for a meeting moved from Tuesday to Thursday. It answered 21 for an age question requiring 14 + 3. These are spot checks. A bilingual human review of the 92 anonymized prompts is still pending. The V3 judge scores do not apply to V4.

The private archive SHA-256 is `672979ee0b6d793dfe4ebec408856a1b06baac2cb620424d97d74f51c036ee55`. Use V4 as the short CPT baseline for V6 and V3 for the controlled CPT comparison.

### What went wrong in V3?

- The 31,580 translation instructions represented 15,790 distinct pairs. Of those, 4,321 came from government releases, 3,486 from voice-assistant requests and 898 from templates. A check of the translation targets found no English occurrences of “tailor”, “rickshaw” or “fare” as standalone words. Word matching ignored punctuation. The base model may have seen those words elsewhere.
- Translation targets averaged 3.11 Qwen tokens per whitespace-delimited Urdu word and 1.30 per English word. This makes Urdu more expensive to represent. It does not establish that the tokenizer caused the errors.
- We verified the prompt and answer boundaries for all 43,535 training rows. Both adapters still missed basic Urdu questions. V3 had only 114 examples labelled Urdu reasoning. Its reference-overlap metrics and automated judge overstated the quality of some individual outputs.

### Run and recover

1. In a new private Kaggle notebook, import `04_v4.ipynb`, enable Internet, select a T4 and attach **only** `data/v4/urdubot-v4.zip` as a private dataset. Either a ZIP or the unpacked contents work. Choose **Run All**. No Drive mount or separate V3 checkpoint is needed.
2. The notebook checks the manifest, screens candidates with [LaBSE](https://huggingface.co/sentence-transformers/LaBSE), trains FP16 LoRA on one GPU and compares development loss to step zero. The blend weights translation and instruction validation loss equally. The chosen checkpoint can be V3. Check the selected step and review the two losses separately.
3. For recovery, save `v4-resume.zip` privately and reattach it with the same V4 input on the same accelerator. It contains the selected pairs, optimizer, adapter and training progress. Without a recovery file in a new session, training begins from the bundled V3 adapter.
4. Download `urdubot-v4-results.zip` **after generation**. Check for `results.json` and `blind.json`. The last cell optionally compares [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) as a separate non-commercial research baseline. Its scores belong to that model alone. The Qwen evaluation archive is saved before that cell.

### Rebuild the private input

From the project root, run `python scripts/prepare_v4.py` with Python 3.13 and the project tokenizer dependency. It needs the original `data/v3/urdubot-v3.zip`, the recorded `runs/sft/urdubot-v3-results.zip` and Internet. The builder checks the V3 run and OPUS downloads against pinned hashes. Rebuilding with different data requires deliberately updating the manifest digest and experiment version.

The [OPUS](https://opus.nlpl.eu/) releases are Tatoeba v2026-07-08, TED2020 v1, GlobalVoices v2018q4 and OpenSubtitles v2024. The private bundle contains 62,651 candidate pairs after script, length, number, punctuation, polarity and exact-duplicate checks, plus 7,387 replay and practice examples. V4 holds 180 new pairs and 192 V3 validation instructions aside for development. The model sees at most 18,000 selected pairs in both directions. Subtitles may contain slang, offensive content and imperfect alignment. Similarity checks can miss mistranslations. Keep all corpora and archives private and review source terms before any release.

The 60 existing prompts and 100 bidirectional NTREX examples are reused diagnostics. We added 12 original everyday sentence pairs in both directions and eight QA prompts after freezing the bundle. We screened these 32 probes for normalized exact matches against the V3 instruction data and V4 inputs. They are developer-written checks, with possible semantic and pretraining overlap. Report them separately. Compare answers in `blind.json` before opening the model key. Check negation, quantities, named entities, factual accuracy and natural Urdu. Use fresh independent prompts before claiming generalization. The optional specialist has separate input formatting and beam search. The demo lets you compare V4 with the V3 models on the same questions.

## 7. Local Streamlit demo

Use a separate Python 3.13 environment for inference because the data preparation environment pins a different tokenizer version. Run these commands from the project root in PowerShell.

```powershell
python -m venv runs\demo-env
.\runs\demo-env\Scripts\python.exe -m pip install streamlit==1.50.0 torch==2.8.0 transformers==4.56.2 peft==0.17.1 accelerate==1.10.1 tokenizers==0.22.1
.\runs\demo-env\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

The app loads V6 from Hugging Face on the first prompt unless `runs/sft/urdubot-v6-results.zip` is available. Add the V6 Direct, V4 and V5 archives to compare training choices. The app also offers both V3 paths, falling back to V2 or pilot archives if V3 is unavailable. The V4, V5, V6 and V6 Direct adapter hashes are pinned in `app.py`. The first question downloads the pinned base weights. CPU inference uses float32. A CUDA GPU uses float16. Each prompt is independent, and changing the training path clears the conversation.

For a live comparison, select V6, run the first Urdu example, switch to V6 Direct and run the same example again. The server serializes generation across tabs and swaps the LoRA weights on the shared model. With a cached base model and local archives, set `$env:HF_HUB_OFFLINE="1"` in PowerShell before launch to run offline.

For Community Cloud, use [cloud/streamlit_app.py](../cloud/streamlit_app.py). It embeds the browser-based Hugging Face Space. Its comparison examples are recorded, and only V6 runs live. Use the root `app.py` for live model switching.

## 8. V5 dataset curation and teacher pilot

Qwen generates labels on Kaggle. The student is still Qwen2.5-0.5B. This stage makes no AWS calls and performs no model comparison or training.

1. Use the existing private V3 and V4 inputs, V4 results and Assignment 1 training corpus. Run `python scripts/prepare_v5.py` with the tokenizer dependency installed. This builds the private base and generation queue under `data/v5/`. The current queue digest is pinned in the notebook.
2. Import `05_qwen.ipynb` into a private Kaggle notebook. Attach **only** `data/v5/v5-input.zip` as a private dataset, enable Internet, choose T4 ×2 and run all. Two GPUs use [Qwen3-32B in 4-bit](https://huggingface.co/unsloth/Qwen3-32B-bnb-4bit). A single GPU selects [Qwen3-14B in 4-bit](https://huggingface.co/unsloth/Qwen3-14B-bnb-4bit).
3. Download `qwen-v5.jsonl` before the session ends. Partial progress works. To continue, attach that file as a second private dataset alongside the same ZIP in a new session using the same GPU count. Progress estimates depend on the current throughput and task mix.
4. From PowerShell run `python scripts/prepare_v5.py --merge "$HOME\Downloads\qwen-v5.jsonl"`. This screens the returned labels and writes a combined candidate file locally. Use only the latest cumulative export. Each export includes the same base.

The base contains 10,000 translation examples from 5,000 high-similarity V4 OPUS pairs in both directions, 4,698 English replay examples and 4,000 generated reasoning problems. The queue contains 3,400 translation requests, 6,500 Urdu passages for extractive QA, reading and summarization, and 3,600 dialogue scenarios. The teacher sees source sentences and passages, without existing target translations. New English sources come from V4 candidates outside the selected pairs. Urdu sources come from the Assignment 1 training split. Multiple tasks from the same passage belong together in any future split.

The proposed 40,000 examples are a target. Actual totals depend on completed jobs and filters. Rows retain provenance and are candidates only. Exact matching, script checks, digit checks and quote extraction cannot establish semantic accuracy. Inspect a sample per task for name preservation, mistranslation, unsupported claims, privacy issues and natural Urdu. Keep data private and check source terms before release. The completed V5 run uses the curated export described below.

### Offline, assistant-authored dataset

For the current V5 experiment use the **curated export** only. The earlier teacher export shares the same 18,698 base examples and must stay separate. From the project root, run `python scripts/prepare_v5.py --curate` with the tokenizer installed. The export uses `data/v5/base.jsonl`, `data/v5/v5-input.zip`, the private `data/v5/translation-labels.json` and the existing evaluation archives. It requires no teacher inference or credentials.

The [original examples](../v5_examples.json) were written by an AI assistant. The file contains English and Urdu sentence pairs, Urdu requests and replies, and bilingual passage patterns with two questions, answers and a summary. The source text for retranslation stays private. Of the 216 translation jobs in the recovered checkpoint, 174 received new translations and 42 were omitted for quality or context. The builder never imports the raw Qwen responses. It checks task IDs against the queue and uses the original source text or its recorded cleanup.

| Additional source | Rows |
|---|---:|
| 174 retranslated pairs in both directions | 348 |
| 80 original pairs in both directions | 160 |
| Original Urdu dialogue and requests | 48 |
| 23 passage patterns with five variations and five tasks each | 575 |
| **New rows** | **1,131** |

One more passage pattern was excluded because an answer matched the evaluation set. The result contains 19,829 candidates including 5,369 bidirectional pairs. Rows have a source, reference, target language, task, prompt and answer. Keep both directions and every variant of a passage together by source and reference. Use the existing independent evaluation splits. Repeated patterns can inflate results on random row splits. These are AI-authored or automatically selected candidates with no independent human quality rating. Review naturalness, dialect, factual support and alignment before making quality claims. Keep derived data private.

## 9. Full Assignment 1 continual pretraining

[06_cpt.ipynb](../06_cpt.ipynb) trains a fresh rank-32 LoRA adapter on Qwen2.5-0.5B independently of teacher generation. The earlier V3 controlled comparison remains separate. Starting from the base preserves the order of pretraining followed by instruction tuning.

The private archive uses **137,057** cleaned training documents (194,863,037 Urdu tokens including EOS) and 83,521,536 English replay tokens from the [WikiText-103 raw training split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1). The script accepts all retained Urdu training documents, including noisy web text. Compared with V3 this changes both data filtering and training duration. The training stream excludes validation and test splits. The V3 validation blocks remain fixed for Urdu and English. The builder checks for identical aligned blocks, which cannot rule out partial or semantic overlap.

### Kaggle

1. Import the notebook into a new private session. Add `data/v5/full-cpt.zip` as a private dataset. Enable Internet and choose one T4 or T4 ×2. Run all. The effective batch stays at 20 blocks of 512 tokens for either GPU count.
2. The notebook reports throughput and ETA. At 344 seconds per 100 updates in the prior single-T4 Kaggle run, 27,186 updates would take about 26 hours before extra overhead. Actual timing depends on the runtime. The default eight-hour training window is configurable.
3. Download `full-cpt-resume.pt` before each session ends. Reattach it alongside the same data, set `REQUIRE_RESUME = True`, run all and check the starting step. The checkpoint stores the LoRA parameters, optimizer, loss scaler, step, partial metrics, history and best validation weights. Switching GPU count can change floating-point rounding.
4. Save `full-cpt-results.zip` at completion. It contains the best and final adapters and `run.json`. Inspect both validation curves before choosing an adapter for SFT. The best score uses 70% Urdu and 30% English validation loss. Step zero is eligible.

### Full CPT results

The two-GPU run resumed at step 16,920 and completed all 27,186 updates. The final step had the lowest validation loss in each language across all 56 evaluations. The best and final LoRA weights were byte-identical.

| Held-out V3 split | Base perplexity | Full CPT perplexity | Relative reduction |
|---|---:|---:|---:|
| Urdu | 16.5902 | 5.1050 | 69.2% |
| English | 15.8172 | 11.5925 | 26.7% |

Each split contains 128 blocks of 512 tokens. Lower perplexity means better next-token prediction on these samples. Translation and instruction following require separate evaluation. The adapter SHA-256 is `3c74ccf27555cec5024b714e62dd08e220a7e8b0f854da80f3087530cc78e684`.

### Rebuild the input only if needed

With the cleaned train split and the private V3 archive in place, run `python scripts/prepare_full_cpt.py` from the project root. The local build used Python 3.13, tokenizers 0.22.1, numpy 2.5.5 and pyarrow 26.0.1. The builder verifies the input and download hashes, caches the token streams under `.cache/full-cpt/` and refuses to overwrite the private archive. The notebook pins the inner manifest digest. Never publish the corpus, token IDs or recovery files.

## 10. V5 supervised fine-tuning and evaluation

### V5 results

V5 completed 1,872 updates on two GPUs. The first epoch ended at step 936 and produced the best mean validation loss (1.5766, down from 2.3339 at the start of SFT). At step 1,872 the mean was 1.5821. The exported adapter is from step 936. Both Urdu validation losses continued to fall in the second epoch, but the English translation loss rose from 2.1505 to 2.1868.

V5 scored lower than V4 on five of the six translation comparisons. Its only increase, on Urdu-to-English news translation, was small relative to the uncertainty. Both models still make factual errors.

| Translation set | Direction | Pairs | V4 chrF++ | V5 chrF++ | V5 minus V4, 95% interval |
|---|---|---:|---:|---:|---:|
| NTREX news | English → Urdu | 100 | 23.82 | 21.19 | −2.63 [−3.86, −1.39] |
| NTREX news | Urdu → English | 100 | 32.42 | 33.06 | +0.64 [−1.19, +2.41] |
| Everyday | English → Urdu | 10 | 35.30 | 20.06 | −15.24 [−26.44, −6.74] |
| Everyday | Urdu → English | 10 | 41.31 | 37.78 | −3.53 [−10.50, +3.11] |
| V4 probes | English → Urdu | 12 | 29.68 | 18.53 | −11.15 [−19.81, −3.26] |
| V4 probes | Urdu → English | 12 | 40.99 | 40.51 | −0.49 [−12.66, +10.73] |

The intervals use 10,000 paired sentence bootstrap samples with seed 41707 reset for each row, following the [V3 method](#v3-results). They measure sampling variability within a single training run. Three V5 news translations into Urdu reached the 160-token limit.

| Model | Mean judge score out of 4 on 60 prompts |
|---|---:|
| Qwen Base | 0.73 |
| Qwen Instruct | 1.32 |
| V3 Direct SFT | 2.13 |
| V3 CPT + SFT | 2.20 |
| V4 | 2.42 |
| V5 | 2.08 |

V5 scored higher on 6 of the 60 shared prompts, tied on 38 and scored lower on 16. The additional 32 probes yielded the same mean for both models (1.91). **The judge passed five of six controls.** It gave 2/4 to an unrelated Urdu summary about a flight cancelled by rain when the passage described a power outage interrupting a game. Treat these ratings as provisional and inspect the anonymized responses.

In an Urdu age question, V5 correctly answered that someone three years older than a 14-year-old was 17. V4 answered 21. On a geography question V4 correctly placed Kenya in Africa, while V5 placed it in America. When asked to translate a request for class notes into Urdu, V5 changed the request into a question about submitting something tomorrow. Better next-token prediction on the CPT validation text did not ensure reliable instruction following. This comparison changes the pretraining budget and the SFT mix together.

The selected adapter SHA-256 is `060aa7a8894c67a38a031f285afde77cb63d8851886fb2420dd921f4de10ee7b`. Its parent is the full CPT adapter from step 27,186.

### Run and recover

[07_v5_sft.ipynb](../07_v5_sft.ipynb) continues the rank-32 LoRA weights produced by the full CPT notebook. It starts a new AdamW optimizer for instruction tuning.

1. In a fresh private Kaggle notebook, enable Internet and select one or two T4s. Attach **v5-sft.zip** and **full-cpt-results.zip** as private datasets. The notebook accepts ZIPs and extracted files. Use **Run All** and check the printed CPT step.
2. The default `CPT_ADAPTER = "best"` selects the CPT adapter with the lowest validation score. The notebook stops if that step was zero. Choose `"final"` to use the last update instead. For a deliberately partial run, attach your own `full-cpt-resume.pt` instead of the CPT results ZIP and set `ALLOW_PARTIAL_CPT = True`. The `"final"` choice then uses the latest saved update. Report the actual step and whether CPT completed.
3. Download **v5-sft-resume.pt** before an unfinished session ends. Reattach it alongside the same two original inputs, keep your CPT choice and set `REQUIRE_RESUME = True`. The trainer saves every 100 updates, at validation and on a planned pause. The default seven-hour training timer excludes setup and evaluation. Only load checkpoints you created.
4. Download **urdubot-v5-results.zip** after the last cell. Training, generation and judging each save a complete archive for that stage. If the judge fails, the adapter and benchmark predictions remain available. Setting `RUN_JUDGE = False` skips the extra model download.

### Data and evaluation

To rebuild the private input, run `python scripts/prepare_v5.py --sft` with the project tokenizer and existing private archives. The builder verifies the curated export, screens for exact matches to held-out prompts and translation targets, and checks ChatML lengths. The ZIP contains 19,829 curated candidates plus 2,615 Urdu training instructions from the V4 replay pool (2,591 Traversaal and 24 Aya). This adds general Urdu instruction examples to a mix heavy on translation and arithmetic. The earlier raw Qwen drafts are excluded. The 22,444 rows contain 2,079,288 tokens, including 795,570 supervised target tokens per pass. Keep the ZIP private because token IDs are reversible.

The two passes use 1,872 updates, batches of 24, microbatches of two per device, a peak learning rate of 0.00008, 5% warmup and cosine decay. Prompt and padding tokens are masked. End-of-text targets receive twice the training weight. The selection metric averages unweighted validation losses across English and Urdu for both instruction and translation tasks. The 552 validation rows come from 180 bidirectional development pairs and 192 validation instructions. The archive flags whether the best trained checkpoint improved over CPT step zero.

Compare the selected adapter to saved predictions on the same benchmark. Report translation chrF++ per direction and split. The V3 judge protocol scores six anonymized systems on 60 shared prompts and separately compares V4 and V5 on the additional 32 probes. Check the six controls and inspect answers before interpreting judge scores. These repeated benchmarks are diagnostics. Use V3's matched training arms for the original controlled comparison because V5 changes the data and training budget.

## 11. V6 · Full CPT followed by the V3 and V4 SFT stages

[Kaggle notebook](../08_v6.ipynb) · [Private input builder](../scripts/prepare_v6.py)

V6 starts with the same step-27,186 CPT adapter as V5. It repeats the two supervised stages that produced V4. Comparing V6 with V4 holds the supervised recipe fixed. The CPT corpora and learning-rate schedules also changed, so differences cannot be attributed to token count alone. Distributed reductions can introduce small numerical differences.

| Stage | Rows | Epochs | Global batch | Microbatch | Peak learning rate | Selection |
|---|---:|---:|---:|---:|---:|---|
| V3 SFT | 43,535 | 2 | 32 | 2 | 0.0001 | Final step 2,722 |
| V4 SFT | 43,387 | 1 | 24 | 3 | 0.00004 | Lowest mean development loss, including step 0 |

The first stage doubles the EOS weight. The second starts a fresh optimizer, gives EOS the usual weight and uses the original 18,000 selected translation pairs plus 7,387 replay examples. The notebook checks both ordered training plans and compares the selected adapter with stored outputs on the same 292 prompts. Treat this reused benchmark as diagnostic.

1. To rebuild the input locally, run `python scripts/prepare_v6.py` with the private V3 and V4 inputs, V4 results, full CPT results, V5 SFT input and V5 results in their original locations.
2. Import `08_v6.ipynb` on Kaggle. Attach only `data/v6/urdubot-v6.zip` as a private input, enable Internet, select two T4s and run all.
3. Back up `v6-resume.pt` from Output during training. The notebook refreshes it every 100 steps and at validation. To resume in another session, attach that file alongside the private input, set `REQUIRE_RESUME = True` and rerun. The ETA covers the current stage.
4. Download `urdubot-v6-results.zip` into `runs/sft/`. The trainer saves the selected adapter before generation, then updates the archive after scoring and again after optional judging. Keep the training bundle, checkpoints and raw results private.

### V6 results

The two T4s finished training in 1 h 34 min 40 s. Setup, training, generation and judging took 1 h 41 min 44 s in total. The selected adapter came from step 1,808 of the second stage. Translation validation loss fell from 1.6417 to 1.3405 while instruction validation loss rose from 1.3181 to 1.3339.

V6 is the demo default for translation. It scored higher than V4 on five of six comparisons and higher than V5 on all six. The two news comparisons provide the clearest evidence of improvement. The smaller sets have wide intervals.

| Set | Direction | Pairs | V4 chrF++ | V5 chrF++ | V6 chrF++ | V6 minus V4, 95% interval |
|---|---|---:|---:|---:|---:|---|
| NTREX news | English → Urdu | 100 | 23.82 | 21.19 | 25.40 | +1.58 [0.17, 3.01] |
| NTREX news | Urdu → English | 100 | 32.42 | 33.06 | 35.26 | +2.84 [1.02, 4.81] |
| Everyday | English → Urdu | 10 | 35.30 | 20.06 | 33.09 | −2.22 [−13.70, 8.22] |
| Everyday | Urdu → English | 10 | 41.31 | 37.78 | 45.58 | +4.27 [−6.25, 15.09] |
| V4 probes | English → Urdu | 12 | 29.68 | 18.53 | 34.17 | +4.49 [−0.72, 9.62] |
| V4 probes | Urdu → English | 12 | 40.99 | 40.51 | 46.78 | +5.79 [−2.60, 14.70] |

The intervals use the [V5 paired bootstrap](#v5-results) with 10,000 draws and seed 41707. Each interval measures variation across sentences within one run. None of V6's 292 answers reached the generation limit.

On the 60 shared prompts V6 averaged 2.35/4, V4 averaged 2.42 and V5 averaged 2.08. Against V4, V6 had 10 wins, 37 ties and 13 losses. The paired 95% interval for the mean difference was [−0.30, +0.18] across 30 bilingual prompt pairs. On the 32 extra probes, V6 averaged 2.00 against 1.91 for both V4 and V5. The judge passed five of six controls and gave partial credit to an unrelated summary. These ratings leave the overall instruction-following comparison inconclusive.

**Meaning still needs human review.** V6 correctly translated “کیا آپ کلاس کے بعد مجھے نوٹس بھیج سکتے ہیں؟” as “Can you send me notes after class?” On another prompt it changed a refund of 80 rupees to $80. Check amounts, currency, dates and names before relying on a translation.

Private results archive SHA-256 `8703633bc9cd1da68b01e2e21fbb03b828003b64f32f3fe2610a4a4b2ca8539f`.

## 12. V6 Direct · Two supervised stages without CPT

Run `python scripts/prepare_v6_direct.py` with the local V3 and V6 artifacts from sections 5 and 11. Attach `data/v6/urdubot-v6-direct.zip` privately to [notebook 09](../09_v6_direct_sft.ipynb) on Kaggle with internet and two T4s. Keep the returned `urdubot-v6-direct-results.zip` in `runs/sft/` for the local app. The recorded session took 35 minutes including evaluation.

Direct reused V3's 2,722-step direct SFT adapter. It then ran the same 1,808 updates on the same ordered 43,387 examples as V6. The validation rule retained update 1,750 for Direct and 1,808 for V6. First-stage SFT used one T4 for Direct and two for V6. We have one run per path.

| NTREX news | Direct | V6 | V6 minus Direct, 95% paired interval |
|---|---:|---:|---:|
| English → Urdu | 24.12 | 25.40 | +1.28 [0.07, 2.51] |
| Urdu → English | 29.30 | 35.26 | +5.96 [4.14, 7.88] |

Across the six translation tests, V6 led on five. Direct led by 2.14 points on ten everyday Urdu-to-English sentences. On 60 shared prompts, the judge gave Direct 2.40/4 and V6 2.35/4. V6 won 10, tied 37 and lost 13. The paired mean difference of −0.05 had a 95% interval of [−0.30, +0.22]. The news translation gains did not establish better overall instruction following.

The [public demo](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot) shows selected saved comparisons and runs V6 in the browser. Use [UrduBot Lab](https://huggingface.co/spaces/doooodaaaahhhh/UrduBot-Lab) for live side-by-side generation with all six adapters. The [Gradio source](../lab/app.py) pins the base, V6 and comparison adapter revisions. To switch live models offline, follow [section 7](#7-local-streamlit-demo).

Private results archive SHA-256 `260d5146ef888d9047cdf3a1632d570581c322851a348ce91e95940ec9c27ae9`.

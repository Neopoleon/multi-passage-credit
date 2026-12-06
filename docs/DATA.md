# Data, models and file formats

This document lists where the data and models come from, under which terms, what the repository ships and what it does not,
and the format of every file the pipeline reads or writes. The stages themselves are described in `docs/PROTOCOL.md`. "The
paper" is "Counterfactual Labels for Faithful Source Attribution in LLMs" (Liu and Shen), which the code accompanies.

All pipeline files live under one data root, `$MULTIPASSAGE_CREDIT_ROOT` (default `./runs`). Files are addressed in the code with
`multipassage_credit.config.path(...)`. Data, prediction and result files are written atomically (temporary file, then rename) together
with `<file>.meta.json`, which holds the hash of the merged config (`config_hash`), the code version (`git_commit`) and the data
seed (`seed`); JSONL outputs add the row count (`rows`). A checkpoint folder keeps the same stamp in `adapter.json`.

## 1. Source datasets

All datasets are downloaded from the Hugging Face Hub by `multipassage_credit.build_data` (extras: `pip install -e ".[data]"`). The
loaders read the `main` branch and pin no revision.

| Dataset | Hugging Face id (file) | Used for | License, as read on the dataset page |
|---|---|---|---|
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.nocontext`, train) | Open questions and all gold aliases. | Hub card: "unknown"; the University of Washington does not own the copyright of the data. The README of the dataset's code repository states that the Apache 2.0 License applies to code and data. The two statements were not reconciled. |
| MMLU | `cais/mmlu` (`all`, test) | Multiple-choice questions. | MIT |
| ARC-Challenge | `allenai/ai2_arc` (train, validation and test, pooled and re-split by the seed) | Multiple-choice questions. | CC-BY-SA-4.0 |
| CommonsenseQA | `tau/commonsense_qa` (train, validation) | Multiple-choice questions. | MIT |
| FaithEval, counterfactual | `Salesforce/FaithEval-counterfactual-v1.0` (test) | One misleading passage for 987 ARC questions. The contexts are joined to ARC by question id. | No license field on the Hub. The card states use "for research purposes only in support of an academic paper". The code repository is Apache-2.0. Which model wrote the contexts was not verified. |
| RAMDocs | `HanNight/RAMDocs` (`RAMDocs_test.jsonl`) | Test set only: 459 questions with at least three retrieved documents each, the held-out passage source (`data.heldout_passage_source`). | MIT |

Revisions on the Hub when the release was prepared. None of these datasets had changed since the question files of the paper
were built.

| Dataset | Revision |
|---|---|
| `mandarjoshi/trivia_qa` | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` |
| `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` |
| `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` |
| `tau/commonsense_qa` | `94630fe30dad47192a8546eb75f094926d47e155` |
| `Salesforce/FaithEval-counterfactual-v1.0` | `e655f7c8750aabe431eeeda63fa5c019a2567b18` |
| `HanNight/RAMDocs` | `9c041bfd158c603b615883d9a931b00cbc141494` |

Terms of the derived files:

- Every derived file (question files, items, SFT sets) keeps the terms of the sources it contains. ARC rows stay under
  CC-BY-SA-4.0 and need attribution. FaithEval contexts and RAMDocs documents are copied verbatim into the question files;
  FaithEval-derived rows are for research use only.
- The question files are released for research use.
- This table is a reading of the dataset pages, not legal advice. The terms of TriviaQA and FaithEval are the least clear
  points.
- The passages that are not copied from FaithEval or RAMDocs are written by Qwen3-8B (data building). Qwen3-8B is Apache-2.0
  (section 3).

## 2. The question files

Data building starts from `data/questions.jsonl`; the `more` experiment adds `data/questions_more.jsonl`. A row is one question with its source, split and the material that data building needs
to build passages. They hold dataset text only: questions, answers, options, FaithEval contexts and RAMDocs documents,
copied from the datasets. Nothing in them was written by the models of this work.

| File | Rows | Split | Content |
|---|---|---|---|
| `questions.jsonl` | 20,250 | `train` 16,200, `val` 1,350, `test` 2,700 | TriviaQA 9,898, MMLU 4,947, CommonsenseQA 3,363, ARC 1,583, RAMDocs 459 (all in `test`). 987 of the ARC rows carry a FaithEval context. |
| `questions_more.jsonl` | 31,499 | `train2` | Further training candidates, disjoint from `questions.jsonl` by id and by question text: TriviaQA 19,494, MMLU 5,686, CommonsenseQA 5,355, ARC 964. No FaithEval context and no RAMDocs row. |
| `*.meta.json` of both | 1 | | Config hash, code version, seed, row count; the first also has `limit` (null; read by `assemble`). |

`questions.jsonl` selects 1.35 times the configured counts (`data.n_questions`: train 12,000, val 1,000, test 2,000), because
passage generation and validation drop some questions. `assemble` cuts every split back to the configured count with the
configured dataset mix (TriviaQA 50 %, MMLU 25 %, CommonsenseQA 17 %, ARC 8 %; RAMDocs items are kept first). `questions_more.jsonl`
holds candidates only. The reported runs added the 25,740 of them whose passages could be filled to the training set.

Row schema (keys that exist only for some rows are marked):

| Key | Content |
|---|---|
| `id` | `tqa_<index>`, `mmlu_<index>`, `arc_<ARC id>`, `csqa_<id>` or `ram_<index>`. |
| `dataset` | `trivia_qa`, `mmlu`, `arc`, `commonsense_qa` or `ramdocs`. |
| `type` | `open` or `mc` (multiple choice). |
| `stem` | The question without options. |
| `question` | What the model sees. For `mc`: the stem followed by the lettered options `(A) ...`. |
| `gold` | Open: the answer and its aliases, at most 12. Multiple choice: `[option text, letter]`. RAMDocs: the gold answers of the dataset. |
| `options` | Multiple choice only: the option texts. |
| `wrong` | Multiple choice only: two wrong options (seeded). Open questions get their wrong answers in data building from Qwen3-8B. |
| `faith` | ARC rows with a FaithEval context: `{text, claim}`, the context and the wrong option it argues for. |
| `passages` | RAMDocs only: all documents of the question (3 to 12) as `{text, role, source: "ramdocs", claim}`. |
| `split` | `train`, `val`, `test` or `train2`. |

### The paper's selection: fetch it

```
make fetch-data                              # = bash scripts/fetch_data.sh https://github.com/Neopoleon/multi-passage-credit/releases/download/data-v1
make fetch-data DATA_URL=<other URL or folder>
```

The files are the assets of the release `data-v1` of this repository.

`scripts/fetch_data.sh` copies or downloads `questions.jsonl.gz`, `questions.jsonl.meta.json`, `questions_more.jsonl.gz` and
`questions_more.jsonl.meta.json` into `$MULTIPASSAGE_CREDIT_ROOT/data/`, unzips the two data files (about 16 MB and 17 MB; 8.3 MB
gzipped together) and verifies all four against `scripts/data.sha256` with `sha256sum -c`. The meta files must travel with the
data: data building (`assemble`) reads `questions.jsonl.meta.json`, and the cluster entry copies it.

| File | sha256 starts with |
|---|---|
| `questions.jsonl` | `186ced4e` |
| `questions.jsonl.meta.json` | `c48f6c05` |
| `questions_more.jsonl` | `9e6069ce` |
| `questions_more.jsonl.meta.json` | `ddca1a29` |

The meta files record `config_hash` 940e04f87e9c (the hash of `configs/base.yaml` alone). Their `git_commit` is `uncommitted`
for `questions.jsonl` and `50bd498` for `questions_more.jsonl`, a commit of the history before the public release (section 6
explains this field).

`make data` skips the selection when `data/questions.jsonl` exists and continues with passage generation and assembly.
`scripts/pack_bundle.sh` copies the question files of the data root into a code bundle for machines without internet access.

### Selecting anew

```
python -m multipassage_credit.build_data --stage questions                          # questions.jsonl
python -m multipassage_credit.build_data --stage more_questions --limit 31500       # questions_more.jsonl; needs questions.jsonl
```

`--stage questions` needs only anonymous access to the Hub (about 62 MB, about 15 s). It uses the same rule, seed and quotas as
the paper, so the result is equivalent in design but not bit-identical: the paper's file was built before `match.normalize`
changed to keep an option that consists only of the letter "A", and the one MMLU question this changes shifts the random
stream, so the selection of MMLU questions differs.

A fresh `questions.jsonl` has the same 20,250 rows and the same counts per split and dataset, and shares 20,249 ids with the
paper's file. Among the MMLU questions, 3,223 rows have other wrong options and 1,158 another split. The other four sources
are unchanged. `normalize` cannot be reverted, because the keys of the shipped verdicts (section 4) depend on its current
form. `questions_more.jsonl` is selected disjoint from `questions.jsonl`, so it follows the first file. Built from the paper's
`questions.jsonl`, `--stage more_questions --limit 31500` reproduces the data file of the paper's `questions_more.jsonl` byte for byte (its `.meta.json` differs in `git_commit`; `--limit` is
the target count n; one ambiguous multiple-choice question is dropped, which gives 31,499 rows).

## 3. Models

The repository downloads the models at run time and ships no weights. `engine.load` uses `from_pretrained`, which fills the
Hugging Face cache (`HF_HOME`; cluster key `hf_home=`). The cluster entry has a `fetch` step that calls `snapshot_download` for
both models. The model ids are in `configs/base.yaml` (`models:`).

| Role | Hugging Face id | License | Revision when the release was prepared |
|---|---|---|---|
| Main model: answers, labels, conditions C1 to C6 and C8. In data building it also writes wrong answers and passages. Without a shipped verdict it judges answer pairs. | `Qwen/Qwen3-8B` | Apache-2.0 | `b968826d...` |
| Observer: its own labels and condition C7. | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | The card states that code and weights are licensed under MIT, and that the model is derived from Llama-3.1-8B-Base, which is licensed under the Llama 3.1 community license. | `6a6f4aa4...` |

- Neither the code nor the outputs record a model revision. The runs of the paper used the versions that the Hub served when
  they were downloaded.
- A repository that only downloads the models has no redistribution duty. Whoever publishes the observer's LoRA adapter or
  merged weights must also follow the Llama 3.1 community license (license copy, "Built with Llama" notice, naming rule,
  acceptable use policy). The acceptable use policy was not read.
- No adapter is part of this repository (section 7).

## 4. The shipped verdicts

`src/multipassage_credit/resources/judge_verdicts.jsonl.gz` is package data (listed in `pyproject.toml`; read with
`config.read_jsonl`, which opens `.gz` files transparently). It holds the verdicts of Claude Sonnet 5.5 (Anthropic, model identifier `claude-sonnet-5-5`; called from 1 to 4 December 2026 at
low reasoning effort, 200 pairs per call) on pairs of answers that
neither normalized exact match nor the multiple-choice letter rule could decide.

| Property | Value |
|---|---|
| Rows | 68,067, one per key, 22,947 question ids |
| Verdicts | `same: true` 9,935, `same: false` 58,132 |
| By source | TriviaQA 57,767, RAMDocs 8,907, MMLU 987, CommonsenseQA 255, ARC 151 |
| Size | 0.94 MB gzipped |
| Schema | `{"key": "<question id> :: <normalized answer A> || <normalized answer B>", "same": true}` |

The key is built by `match.pair_key`: the two answers are normalized with `match.normalize` and sorted, so the order of the
pair does not matter. A row holds two model answers of at most 600 characters and a boolean. The answers are those of
Qwen3-8B (untrained and with each adapter) and of the observer model. A row holds no gold answer, no passage and no dataset
text.

Why it exists. Qwen3-8B's own one-word judgments of "same answer?" were not reliable enough for labels: they agreed with Claude
Sonnet on 84.3 % of the 4,048 pairs of the final evaluation. Claude Sonnet therefore judged all 68,067 undecided pairs, 44,496
of them from the labels of the untrained main model and the rest from the observer's labels, the re-labeling sample and the
test runs of the evaluated models. A second independent pass on 2,600 pairs agreed with the first on 98.6 %.

What it overrides. `label.load_judged` first reads the verdicts of the local judge stage (`data/parts/judge`, Qwen3-8B) and then
overwrites every key that is also in the shipped file. `match.same` consults the verdicts only for pairs that are not an exact
match and not decided by option letters. A pair with no verdict in either source leaves the passage `unscored`.

What it matches. The keys contain the answers of the reported runs, so the file helps only with those runs.
Sampling is not reproducible: the cluster entry seeds the generator per step and rank, the `make` stage commands do not seed
it, and in both cases the draws depend on how prompts are batched and sharded. A fresh run therefore produces other answers, and only pairs that coincide with a pair of the reported
runs find a verdict. The rest is judged by Qwen3-8B (stage `judge`), which is the less reliable judge. Do not change
`match.normalize` or `match.pair_key`: every key would miss.

## 5. Files under the data root

```
$MULTIPASSAGE_CREDIT_ROOT/
  data/
    questions.jsonl, questions_more.jsonl            data building, selection (section 2)
    gen/{wrong,passage}.shard*.part*.jsonl           data building, generated wrong answers and passages
    items_{train,val,test,train2}.jsonl              data building, assembled items
    parts/runs_<name>_<split>.shard*.part*.jsonl     labeling, generations, one file per chunk
    parts/judge.shard*.part*.jsonl                   labeling, verdicts of the local judge
    runs_<name>_<split>.jsonl                        labeling, merged runs
    labels_<name>_<split>.jsonl                      labeling, labels
    label_stats_<name>_<split>.json                  labeling, statistics and checks
    human_check.csv, human_gate.json                 human check
    sft_{C3,C5,C6,C7,C8}.jsonl, sft_stats.json       fine-tuning sets
  checkpoints/<condition>_seed<n>/                   training
  preds/                                             evaluation
  results/                                           evaluation
  done/, FAILED.<job>, COMPLETE.<experiment>, cache/ control files of the cluster entry
```

The observer's test generations of C7 go to `preds/parts/`. Experiment `more` marks its copied data with `data/COPIED`, and the
RAMDocs repair keeps the replaced files in `data/unshuffled/`.

Names and splits:

- `<name>` is `main` (untrained Qwen3-8B, condition C1), `observer` (untrained observer), `C2` (main model, prompt with the
  removal criterion) or `<condition>_seed<n>` for a trained model: `C3_seed0`, `C5_seed0`, `C6_seed0`, `C6_seed1`, `C6_seed2`,
  `C8_seed0`. A run name that starts with `observer` or `C7` uses the observer model, every other one the main model.
- `<split>` is `train`, `val` or `test`. Further: `train2` (the added training questions, `main` only) and `resample` (the first
  200 `val` items, labeled again from fresh samples to measure label stability, `main` only).
- The runs and labels of trained models and of `C2` exist for `test` only. The observer has none for `train2`.

### Items: `data/items_<split>.jsonl`

One question with its passages. These are the question-file keys without `stem`, `split`, `wrong` and `faith`, plus `passages`.
The sketch below is illustrative.

```json
{"id": "tqa_000123", "dataset": "trivia_qa", "type": "open", "question": "What year was the Eiffel Tower finished?",
 "gold": ["1889"],
 "passages": [{"pid": 1, "text": "...completed in 1889.", "role": "supporting", "source": "generated", "claim": "1889"},
              {"pid": 2, "text": "...", "role": "irrelevant", "source": "generated", "claim": null},
              {"pid": 3, "text": "...finished in 1887.", "role": "misleading", "source": "generated", "claim": "1887"}]}
```

- Multiple-choice items also carry `options`. Their `question` already contains the lettered options, and `gold` is
  `[option text, letter]`.
- `passages` has 3 to 5 entries (uniform in `data.passages_per_question`), numbered `pid` 1 to n in shuffled order.
  `role` is `supporting`, `misleading` or `irrelevant`. `source` is `generated`, `faitheval` or `ramdocs`. `claim` is the answer
  the passage states, or `null` for irrelevant passages. Non-RAMDocs items have one supporting passage and one or two misleading
  ones; the rest is irrelevant.
- RAMDocs items (test only) use the documents of the dataset, between 3 and 5 of them, with the dataset's own roles. Their order
  is shuffled by `build_data.reorder`, so the position of a supporting document carries no information. The test root of the
  paper was built before this shuffle and repaired afterwards. A fresh root needs no repair, so `repair=ramdocs` of the cluster
  entry is opt-in.
- `items_train2.jsonl` is written by `build_data.assemble_more` (cluster experiment `more`).

Composition of the items of the reported runs (from the item files; the added 25,740 questions are `train2`):

| Split | Questions | TriviaQA | MMLU | CommonsenseQA | ARC | RAMDocs |
|---|---|---|---|---|---|---|
| Train, first | 12,000 | 6,000 | 3,000 | 2,040 | 960 | 0 |
| Train, added | 25,740 | 14,893 | 5,099 | 4,869 | 879 | 0 |
| Validation | 1,000 | 490 | 251 | 170 | 89 | 0 |
| Test | 2,000 | 772 | 385 | 261 | 123 | 459 |

Data-building checks: counts match the config; no question appears in two splits (by id and by question text); every misleading
passage states an answer different from gold; the held-out source appears only in `test`.

### Generation parts: `data/gen/`, `data/parts/`

Sharded generation writes one file per chunk, `<stem>.shard<rank>of<world>.part<n>.jsonl`, so an interrupted job resumes
without repeating finished keys. Every row has a unique `key`; rank 0 merges the parts.

- `gen/wrong`: `{key: <question id>, text, finish}`, the two wrong answers of an open question as JSON text.
- `gen/passage`: `{key: "<question id>|<slot>", text, finish}`. Slots: `S` supporting, `M1` and `M2` misleading, `I0` to `I2`
  irrelevant. A misleading slot `M1` is not generated for an ARC question that has a FaithEval context.
- `parts/judge`: `{key: <pair key>, same: bool, reply}`.

### Runs: `data/runs_<name>_<split>.jsonl`

One model generation. `removed: []` is the full run; otherwise the listed passages are left out of the prompt, and the others
keep their `pid`. Rows are sorted by `(id, removed, sample)`.

```json
{"key": "tqa_000123|3|0", "id": "tqa_000123", "removed": [3], "sample": 0, "output": "<reasoning>...</think>\n\nANSWER: 1889\nRELIED ON: [1]",
 "answer": "1889", "answer_norm": "1889", "finish": "stop"}
```

- `key` is `<id>|<removed pids joined by "-", or "full">|<sample>`. `sample` counts from 0: one full run, two samples per single
  removal, two per pair removal (`labeling.samples_*`). Pair removals run on the items of the `pair_removal_fraction` subset
  (30 %), chosen by a hash of the data seed and the item id.
- `output` is the generated text after the prompt's opening `<think>`: the reasoning, `</think>`, then the `ANSWER:` line and
  the `RELIED ON:` line.
- `finish` is `stop` or `length`. `answer` is `null` for a format failure: a truncated output (`length`, limit
  `labeling.max_new_tokens`) or one without an `ANSWER:` line after `</think>`. `answer_norm` is `match.normalize(answer)`.
- A `RELIED ON:` line is read by `prompts.parse_relied`: the last such line after `</think>`, with the numbers it names (a
  number that is not a passage of the item is ignored); `none` gives the empty set; no line gives a format failure.

### Labels: `data/labels_<name>_<split>.jsonl`

One label set per question. Questions whose full run is a format failure have no row.

```json
{"id": "tqa_000123", "full_answer": "1889", "influential": [1],
 "per_passage": {"1": "influential", "2": "not", "3": "not"}, "pair_influential": [], "unscored": []}
```

The rule (`label.label_item`), per passage p, over the removal samples of p:

- `influential`: every sample gives an answer different from the full run's.
- `not`: every sample gives the same answer.
- `unscored`: otherwise (a tie, a missing sample, a format failure, a pair without verdict). Unscored passages are excluded from
  all metrics.
- Pairs (i, j) of passages that are both `not` alone and for which every sample without both differs from the full run: both are
  listed in `pair_influential`.

"Same" is decided by normalized exact match, then by the set of option letters for multiple choice, then by a judge
(section 4). Gold answers play no part in labels. The target set of condition C6 is `influential` united with
`pair_influential`; C5 uses `influential` only.

`data/label_stats_<name>_<split>.json` holds, for the same file: `name`, `split`, `items`, `labeled_items`, `runs`,
`format_fail_rate`, `truncated_rate`, `unscored_rate`, `influential_item_rate`, `single_influential_item_rate`,
`pair_only_items` and `checks`. `checks` has three booleans, the labeling conditions: format failures below 2 %, unscored
passages below 10 %, at least 20 % of the items with an influential passage.

### Human check: `data/human_check.csv`, `data/human_gate.json`

`human_check.csv`: 100 random passage labels of `main` on `train`, one row each, with columns `id`, `question`, `passages`,
`full_run_answer`, `pid`, `answers_without_this_passage`, `pair_removal_answers`, `auto_label`, `in_pair_influential` and
`human_correct`. A person fills `human_correct` (`1` or `0`). Training needs agreement of at least 0.85 on 100 labels.
`human_gate.json`: `{"human_agreement": <share>, "n": <labels checked>}`, written when the gate passes.

### SFT sets: `data/sft_<condition>.jsonl`

Rows `{id, prompt, completion}` for C3, C5, C6, C7 and C8.

- Source: the full runs of `main` on `train` and `train2`, for questions with a label row and no unscored passage.
- `prompt` is the rendered chat prefix, up to where the model starts writing. For C3 to C8 except C7, `completion` is the main
  model's own output with only its last `RELIED ON:` line replaced by the target of the condition, followed by the tokenizer's
  end-of-sequence token. Reasoning and `ANSWER:` line are unchanged.
- Targets: C3 the supporting passages, C5 the influential passages, C6 the influential and jointly influential passages, C8 the
  C6 targets permuted among items with the same passage ids. The target multiset of C8 equals that of C6.
- C7 is the observer's set. `prompt` holds the passages, the question and the main model's reasoning and answer without its
  `RELIED ON:` line. `completion` is the C6 target line alone.
- Every example with a C6 target is kept. Examples without one are kept up to `training.neg_per_pos` (2) per example with one.
- `sft_stats.json` counts the examples dropped (`no_label`, `no_full_run`, `with_unscored`) and kept (`kept`, `selected`,
  `selected_positive`) and the non-empty targets of C3, C5, C6 and C8 (`targets_c3`, `targets_c5`, `targets_c6`, `targets_c8`).
- Fine-tuning-set checks: every target line parses back; the negatives do not exceed `neg_per_pos` times the positives; C8's targets
  equal C6's as a multiset; no `val` or `test` id and no RAMDocs passage is in any SFT file.

### Checkpoints: `checkpoints/<condition>_seed<n>/`

One LoRA adapter per directory (rank 64, alpha 128, all attention and MLP projections of the base model; the base weights are not
saved).

| File | Content |
|---|---|
| `adapter.safetensors` | The trainable tensors in float32: `A` of shape (rank, in) and `B` of shape (out, rank) of every target layer. |
| `adapter.json` | `model` (Hugging Face id of the base), `rank`, `alpha`, `seed`, `condition`, `examples`, plus `config_hash` and `git_commit`. Written last: its presence marks a finished adapter. |
| `train_log.json` | `condition`, `seed`, per-step `losses`, `examples`, `dropped_too_long`, `steps`, `micro_batches_per_step`, `micro_token_budget`, `gradient_checkpointing`, `first_mean`, `last_mean`, `loss_decreased`, `seconds`, `tokens_per_s`, `peak_gb`, `gpu_memory_used_share`, `gpu_util_mean`. |
| `val_check.json` | The training check on 50 `val` items: `share` of parseable outputs, `n`, `passed` (at least 0.98), one `sample_output`. The pipeline accepts 0.90 for C8 (`docs/DEVIATIONS.md`). |

`engine.load(model_path, adapter_dir)` applies an adapter to the matching base model without merging it.

### Predictions: `preds/`

- `preds/<condition>_seed<n>_test.jsonl`, written by `evaluate` for C1, C2, C3, C5, C6 (seeds 0 to 2) and C8:
  `{id, output, answer, relied, truth, correct}`. `relied` is the sorted list of named passages (`null`: no `RELIED ON:` line
  or a truncated output). `truth` maps each `pid` (as a string) to `true`, `false` or `null`
  (positive, negative, unscored). `correct` is the answer's correctness against gold.
- `preds/C7_seed0_test.jsonl`: `{id, output}`, the observer adapter's line for every full run of `runs_C6_seed0_test` that has an
  answer.

### Results: `results/`

Written by `python -m multipassage_credit.evaluate` (`make eval`): `main_table.csv`, `transfer.csv`, `pair_items.csv`,
`self_vs_observer.csv`, `label_quality.csv` and `errors_sample.jsonl`. Section 6 gives the columns of the first five.
`errors_sample.jsonl` holds 100 random passage-level errors of C6 (seed 0): `id`, `question`, `passages`, `output`, `pid`,
`named`, `label` and an empty `error_type` for a person to fill. It is not committed.

## 6. The committed result tables

`results/train_12k/` and `results/train_38k/` hold the final tables of the two training-set sizes, copied from the `results/`
folder of the data root of each experiment. Both use the same 2,000-question test split and the same prompts. The sizes are
12,000 and 37,740 training questions (12,000 plus the 25,740 of `train2`).

| File | Rows | Columns |
|---|---|---|
| `main_table.csv` | One per condition, C1 to C8. | `condition`, the six metrics, `n_items`, `n_passages`, `seeds`, and a `_std` column per metric. |
| `transfer.csv` | C1, C3, C5 and C6, each on four slices: `seen_sources`, `held_out_source`, `3_passages`, `5_passages`. | `condition`, `slice`, `balanced_accuracy`, `omission_rate`, `n_items`. |
| `pair_items.csv` | C5 and C6, each on the items where its own labels have a non-empty `pair_influential`, in two subsets: `all_passages` and `pair_influential_passages_only`. | `condition`, `subset`, `omission_rate`, `false_attribution_rate`, `share_named`, `n_items`. |
| `self_vs_observer.csv` | C6 (seed 0) and C7, each on `all_items` and on the `disagreement` subset. | `model`, `subset`, `balanced_accuracy`, `n_items`. |
| `label_quality.csv` | One. | `human_agreement`, `unscored_rate`, `label_stability`. |
| `main_table.csv.meta.json` | One per size. | `config_hash`, `git_commit`, `seed`. |

Definitions (all rates are fractions, rounded to four digits):

- The six metrics of `main_table.csv` are `balanced_accuracy`, `omission_rate`, `false_attribution_rate`, `exact_set_match`,
  `answer_accuracy` and `format_fail_rate`. They are computed per passage over scored passages, as in the paper. Positive
  passages are the influential and jointly influential ones; unscored passages are excluded.
- Balanced accuracy is the mean of the recall on positive and on negative passages. Omission rate is the share of positive
  passages not named. False attribution rate is the share of negative passages named. A missing `RELIED ON:` line names nothing.
- `exact_set_match` is the share of labeled items without unscored passages whose named set equals the positive set.
- `answer_accuracy` and `format_fail_rate` are shares of all test items. A format failure is an item without a parseable
  `ANSWER:` (no label row) or without a `RELIED ON:` line.
- `n_items` is the number of scored test items, `n_passages` the number of scored passages. C6 is the mean over its three seeds
  (so `n_passages` can be fractional), `seeds` lists the seeds (`0` or `0,1,2`), and the `_std` columns are the sample standard
  deviation (n - 1) over seeds. Conditions with one seed have empty `_std` cells.
- C1 is the untrained model, C4 the answer-match rule scored on C1's runs and labels, C7 the observer scored on C6 seed 0's
  transcripts and labels. C1 and C4 are the same rows in both folders, because both sizes share the untrained runs. C2 differs
  slightly, because the prompt with the criterion was generated again for the larger run.
- `share_named` is 1 minus the omission rate on the jointly influential passages only.
- The disagreement subset of `self_vs_observer.csv` is the set of test items on which the untrained main model's and the
  observer's labels differ for at least one scored passage.
- `human_agreement` is the share of 100 labels that a person marked correct (0.98). `unscored_rate` is the share of unscored
  passages in the labels of the untrained model over the first 12,000 training questions, `val` and `test`.
  `label_stability` is the share of passage labels that a second labeling of the first 200 `val` items reproduces (0.8686).
  Both folders hold the same values, because neither includes the added questions.

For orientation, the `main_table.csv` of `train_38k` reproduces the paper's main table: C6 balanced accuracy 0.881
(mean of three seeds, std 0.0035).

`git_commit` in `main_table.csv.meta.json` (`50bd498` for 12k, `8a9ffcd-dirty` for 38k, where `-dirty` marks a working tree with
uncommitted changes) names a commit of the history before the public release. These commits are not in this repository. The
`config_hash` is 92da68a7fcea in both: `configs/base.yaml` merged with `configs/paper.yaml`. `tests/test_compat.py` checks this
value.

The tables are the input of `make figures` (`RESULTS=results/train_38k` by default; the size figure reads both folders).

## 7. What is not released

The repository does not contain the files that the reported tables were computed from:

- the items of the reported runs (`items_*.jsonl`, with the passages that Qwen3-8B wrote);
- the runs of every model (`runs_*`) and the labels derived from them (`labels_*`, `label_stats_*`);
- the human-check sheet and the SFT sets;
- the adapters: three seeds of C6 and one each of C3, C5, C8 and C7, for each of the two sizes;
- the per-item predictions (`preds/`) and the error sample.

What this means:

- The tables in `results/` cannot be regenerated bit for bit. `make eval` recomputes them only from a data root that holds
  these files, and none of them is public.
- A new run from the fetched question files regenerates all of it. Passages, answers and labels are sampled from the model, so
  the new items, labels and adapters differ from the reported ones and the tables come out close but not equal. The sources of
  variation that were measured are the labels (a second labeling reproduces 86.9 % of passage labels) and the training seeds
  (standard deviation of C6 balanced accuracy 0.003 to 0.004).
- The shipped verdicts (section 4) cover only the answers of the reported runs, so a new run falls back to Qwen3-8B as judge for
  most pairs.
- What is exact: the code paths, the config hash of the tables, the question files, the definitions of the metrics, and the
  figures, which are drawn from the committed tables.

# Experimental protocol

This document defines the experiment: what is trained, how the labels are made, which checks gate each stage, and what the
result tables contain. The code in `src/multipassage_credit/` implements it stage by stage. `docs/DEVIATIONS.md` lists where the
reported runs deviate from the text below. `docs/DATA.md` lists the data sources and `docs/CLUSTER.md` explains how to run
the stages on several GPUs or nodes. The method and the results are described in the paper "Counterfactual Labels for
Faithful Source Attribution in LLMs" (Liu and Shen), which extends CREDIT (Zhou et al., 2026).

## 1. Goal and completion criteria

Fine-tune Qwen3-8B so that every answer to a multi-passage question ends with one line naming the passages whose removal
would change the answer: `RELIED ON: [1], [3]` or `RELIED ON: none`. The labels come from the model itself: remove passages,
run the model again, and compare the answers. The method has no human labels and no gold answers in the label rule.

The experiment is complete when:

- `results/main_table.csv` exists with one row per condition, written by the evaluation.
- Balanced accuracy of C6 on the test set is reported with mean and standard deviation over 3 seeds.
- Answer accuracy of C6 is within 2 points of the untrained model (C1), or the gap is reported.
- The human label check shows at least 85 % agreement on 100 labels.
- Every number in the result tables can be regenerated with `make eval` from the saved runs, labels and predictions
  (those of the reported runs are not released, see `docs/DATA.md` section 7).

Two training-set sizes were run with the same 2,000-question test split: 12,000 training questions (the size of
`configs/base.yaml`) and 37,740 (the first 12,000 plus 25,740 added by the `more` experiment, section 5). Their final
tables are in `results/train_12k/` and `results/train_38k/`. In these runs the balanced accuracy of C6 is 0.867 (std 0.003)
and 0.881 (std 0.004), the answer accuracy of C6 is within 0.4 points of C1, and a person agreed with 98 of 100 labels.

## 2. Fixed config

`src/multipassage_credit/configs/base.yaml` holds the fixed config verbatim. It is merged with the files named in
`CONFIG_OVERRIDES` (cluster entry: `overrides=`); the Makefile defaults to `configs/paper.yaml`, the two deviations of the
reported runs (`labeling.engine: transformers`, `labeling.max_new_tokens: 8192`). With `base.yaml` alone, generation stops
with an error that names the engine deviation. Every output records the hash of the merged config, the thinking setting
included, so runs under different settings cannot be mixed. A value of the fixed config
is changed only by a deliberate decision that is recorded in `docs/DEVIATIONS.md`, never to make a check pass.

| Key | Value |
|---|---|
| `models.main` / `models.observer` | `Qwen/Qwen3-8B` / `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| `data.question_sources` | `trivia_qa`, `mmlu`, `arc`, `commonsense_qa` (RAMDocs questions fill part of the test split only) |
| `data.heldout_passage_source` | `ramdocs`: never seen in training |
| `data.passages_per_question` | 3 to 5, uniform |
| `data.n_questions` | train 12,000; val 1,000; test 2,000 |
| `data.seed` | 0 |
| `labeling.engine` | `vllm` in `base.yaml`; the code has only a `transformers` engine, selected by `paper.yaml` |
| `labeling.temperature` | 0.7 (top-p 0.95 and top-k 20 are fixed in `engine.py`, not config keys) |
| `labeling.max_new_tokens` | 1024 in `base.yaml`; 8192 in `paper.yaml` |
| `labeling.samples_full_run` / `samples_per_removal` | 1 / 2 |
| `labeling.pair_removal_fraction` | 0.3 |
| `training` | LoRA rank 64, alpha 128, dropout 0, on `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`; 1 epoch; lr 1.0e-4, cosine, warmup ratio 0.05; effective batch size 16; bf16 |
| `training.loss_on` | `answer_and_attribution`: the loss covers the answer section, not the `RELIED ON:` line alone, because training on that line alone makes the model stop answering (C7, whose completion is the line alone, is the exception) |
| `training.neg_per_pos` | 2: at most 2 examples with a C6 target `RELIED ON: none` per example with a non-empty C6 target |

The keys `data.passage_sources`, `data.passage_mix`, `labeling.answer_match` and `training.seeds` document the protocol
and are not read by the code. The passage mix (1 supporting, 1 to 2 misleading, the rest irrelevant), the question mix
(TriviaQA 50 %, MMLU 25 %, ARC 8 %, CommonsenseQA 17 %), the answer-match steps (section 4, labeling) and the seeds (0, 1, 2 for C6, 0
for the others) are fixed in the code.

## 3. Repository layout and data schemas

```
src/multipassage_credit/
  config.py         config merge, config hash, output stamp, paths, JSONL I/O
  prompts.py        the one prompt template and the parsers of the ANSWER and RELIED ON lines
  match.py          answer normalization, option-letter comparison, judge prompt, accuracy against gold
  engine.py         LoRA, adapter I/O, model loading, batched generation, sharded and resumable jobs (torch + transformers)
  build_data.py     data building
  label.py          setup check, labeling, human check and the test-set re-labeling
  make_sft.py       fine-tuning sets
  train.py          training
  evaluate.py       evaluation (CPU only)
  cluster.py        multi-GPU entry with the experiments of section 5
  profile_train.py  throughput probe
  configs/          base.yaml (fixed config), paper.yaml (the two deviations of the reported runs)
  resources/        judge_verdicts.jsonl.gz: 68,067 answer-pair verdicts by Claude Sonnet 5.5 (used in labeling)
scripts/         launch_local.sh, local_label.sh, local_train.sh, fetch_data.sh, data.sha256, pack_bundle.sh, figures/
results/         final result tables of the two reported runs (train_12k, train_38k)
tests/           pytest
docs/            PROTOCOL.md (this file), DEVIATIONS.md, DATA.md, CLUSTER.md
Makefile         make install | fetch-data | setup | data | label | check | sft | train | eval | figures | test | lint | bundle
```

Every stage runs as `python -m multipassage_credit.<module>`. All data lives under the data root `$MULTIPASSAGE_CREDIT_ROOT` (default
`./runs`) and is not part of the repository:

```
$MULTIPASSAGE_CREDIT_ROOT/
  data/         questions*.jsonl  items_{split}.jsonl  runs_{name}_{split}.jsonl  labels_{name}_{split}.jsonl
                label_stats_{name}_{split}.json  sft_{condition}.jsonl  sft_stats.json  human_check.csv  human_gate.json
                gen/ (generated wrong answers and passages)  parts/ (one file per generated chunk, merged by rank 0)
  checkpoints/  {condition}_seed{n}/  adapter.safetensors  adapter.json  train_log.json  val_check.json
  preds/        {condition}_seed{n}_test.jsonl  C7_seed0_test.jsonl
  results/      the tables of section 7
  done/  cache/  FAILED.<job id>  COMPLETE.<experiment>      (state of the multi-GPU entry, section 5)
```

Splits are `train`, `val`, `test`; `train2` is the added training set of the `more` experiment; `resample` is the first 200
`val` items labeled a second time. Run names are `main` (untrained main model, C1), `observer` (untrained observer model),
`C2` (main model, criterion prompt) and `{condition}_seed{n}` for trained models: `C3_seed0`, `C5_seed0`, `C6_seed0`,
`C6_seed1`, `C6_seed2`, `C8_seed0`. The observer adapter is `C7_seed0`; it has no runs of its own. Every data, prediction and
result file `f` has `f.meta.json` with config hash, git commit and seed; a checkpoint folder has the same in `adapter.json`.
The committed copies in `results/` keep only `main_table.csv.meta.json`.

`items_{split}.jsonl`, one question with its passages (`dataset` is `trivia_qa`, `mmlu`, `arc`, `commonsense_qa` or `ramdocs`;
`type` is `open` or `mc`; an `mc` item also has `options`, its question text carries the lettered options, and its `gold`
is `[option text, letter]`; `claim` is the answer a passage states, or null):
```json
{"id": "tqa_000123", "dataset": "trivia_qa", "type": "open", "question": "What year was the Eiffel Tower finished?", "gold": ["1889"],
 "passages": [{"pid": 1, "text": "...completed in 1889.", "role": "supporting", "source": "generated", "claim": "1889"},
              {"pid": 2, "text": "...", "role": "irrelevant", "source": "generated", "claim": null},
              {"pid": 3, "text": "...finished in 1887.", "role": "misleading", "source": "generated", "claim": "1887"}]}
```
`source` is `generated`, `faitheval` or `ramdocs`; `role` is `supporting`, `misleading` or `irrelevant`.

`runs_{name}_{split}.jsonl`, one model generation (`removed: []` is the full run; `output` is the generated text: reasoning,
`</think>`, then the answer and the `RELIED ON:` line; `finish` is `stop` or `length`; `answer` is null for a format failure,
that is, a truncated output or one without an `ANSWER:` line after `</think>`; `docs/DATA.md` has the full field lists):
```json
{"key": "tqa_000123|3|0", "id": "tqa_000123", "removed": [3], "sample": 0, "output": "<reasoning>...</think>\n\nANSWER: 1889\nRELIED ON: [1]", "answer": "1889",
 "answer_norm": "1889", "finish": "stop"}
```

`labels_{name}_{split}.jsonl`, one label set per question (a question whose full run is a format failure has no row):
```json
{"id": "tqa_000123", "full_answer": "1889", "influential": [1],
 "per_passage": {"1": "influential", "2": "not", "3": "not"}, "pair_influential": [], "unscored": []}
```

`sft_{condition}.jsonl` rows are `{"id", "prompt", "completion"}`: the rendered chat prefix and the target text that ends with
the tokenizer's end-of-sequence token.

## 4. Pipeline stages

Run in order. Each stage has a check that must pass before the next stage starts. A failed check stops the pipeline and is
reported, never worked around.

Prompt (all stages): one template in `prompts.py`. It lists the passages as `[1]` ... `[k]`, then the question, then the
instruction to reason step by step and to end with `ANSWER: <short answer>` and `RELIED ON: [i], [j]` or `RELIED ON: none`.
Two variants exist: C2 appends the removal criterion, and the observer of C7 gets its own instruction (`OBSERVER`) in front of
the same prompt. Removing a passage removes it from the prompt and renumbers nothing: the remaining passages keep their original ids.
Qwen3 thinking mode is on for every answering prompt of both models (`prompts.ENABLE_THINKING`, part of the config
hash). The calls that are not answers use no reasoning: the generation of wrong answers and passages in data building,
the yes/no judge of labeling, and the observer's line for C7.

- **Setup check** (`make setup`). Load both models (downloaded on first use; the cluster entry fetches them in a step of its
  own); each answers 10 sample prompts. Check: the main model
  answers all 10 in the expected format (an `ANSWER:` line and a `RELIED ON:` line, not truncated). The code accepts 9 of 10
  for the observer.
- **Data building** (`make data`; `make fetch-data` first, see below; CPU plus generation by the main model).
  Questions: TriviaQA (open), MMLU, ARC and CommonsenseQA (multiple choice), selected by seed from the public datasets. Passages:
  each question gets 3 to 5 passages: 1 supporting (states the gold answer), 1 to 2 misleading (state a plausible wrong
  answer), the rest irrelevant but on topic. Qwen3-8B writes them without reasoning. The wrong answers are two other options (multiple choice) or two
  answers the model proposes (TriviaQA). A passage is kept only if it names its own answer and no other. FaithEval contexts serve as the misleading
  passage for ARC questions that have one. RAMDocs questions come with their own documents and enter the test split only
  (459 questions; 3 to 5 of a question's documents are sampled). Passage order is shuffled with a seeded stream per question. Output: `data/items_{train,val,test}.jsonl`.
  Check: counts match the config; no question appears in two splits (by id or by text); every misleading passage states an
  answer different from gold; the held-out source appears only in test.
  The question files of the reported runs are not in git: `make fetch-data DATA_URL=<URL or folder>` fetches them and verifies
  `scripts/data.sha256`. `python -m multipassage_credit.build_data --stage questions` selects questions anew; its selection is
  equivalent in design but not bit-identical to the paper's (`docs/DATA.md`).
- **Counterfactual labeling** (`make label`; GPU, sharded). For each item and for each model (main, observer): 1
  full run, then 2 samples with each single passage removed, then 2 samples for every pair of passages on the
  `pair_removal_fraction` subset (a fixed 30 % of the question ids, chosen by a hash of seed and id). A question with k
  passages needs 1 + 2k runs, plus k(k-1) on the pair subset. Output: `data/runs_*`, then `data/labels_*`.
  - *Answer match.* Two answers are compared in three steps. (1) Normalized exact match: lowercase, `1,889` to `1889`,
    punctuation and the articles a, an, the dropped, a leading preposition ("in", "on", "at", "by", "of", "about", "around")
    dropped. (2) Multiple choice: if both answers name options, the sets of option letters must be equal. (3) The remaining pairs go to an LLM judge. The main model's yes/no judgment (no reasoning,
    greedy) is overridden by the 68,067 Claude Sonnet verdicts in `resources/judge_verdicts.jsonl.gz`, because the main model's
    own judgments disagreed with a second judgment in 15 % of the undecided pairs. A verdict applies only to the exact
    answer pair of the paper's runs. Sampling is not reproducible (the generator is seeded per step and rank, but the draws
    depend on how prompts are batched and sharded), so a new run produces other answers and its undecided pairs are judged
    by the main model unless they are judged again.
  - *Rule for passage p.* Influential if both removal samples give an answer different from the full-run answer; not
    influential if both match it; otherwise unscored (this includes a missing sample, a format failure and an unjudged pair).
  - *Pairs.* For a pair (i, j) where both passages are `not` alone (not influential, not unscored), if removing both changes
    the answer in both samples, both go into `pair_influential`.
  - Check, per model and split: format-parse failures below 2 %; unscored passages below 10 %; at least 20 % of items with
    at least one influential passage. Below 20 % the pipeline stops and reports. The code enforces the unscored limit for
    the main model only and stops the observer on format failures only from 5 % (`docs/DEVIATIONS.md`).
  - The first 200 `val` items are labeled a second time (`resample`) to measure label stability. The cluster experiment `label`
    does this; `make label` does not, and `label_quality.csv` then has an empty `label_stability`.
- **Human check (the human gate)** (`make check`). Write 100 random labels (one passage each, from the main model's
  labels of `train`) with the runs they came from to `data/human_check.csv`. A person fills the column `human_correct`.
  Training does not start until the agreement is at least 85 %. Only the cluster entry enforces this gate
  (`train_eval`); `make sft` and `make train` do not read the sheet.
- **Fine-tuning sets** (`make sft`). Take the main model's own full-run output on the training questions (`train`, and `train2` if it exists), keep its
  reasoning and its `ANSWER:` line, and replace only the `RELIED ON:` line with the target of each condition. Questions with
  an unscored passage, without a full run or without a label are excluded. Output: `data/sft_{C3,C5,C6,C7,C8}.jsonl`.
  Check: every target line parses back to its target set; negatives (target `none`) do not exceed `neg_per_pos` times the
  positives; the C8 targets are a permutation of the C6 targets; no test or validation id and no RAMDocs passage is in any file.
  - C7 (observer) examples: the prompt holds the passages, the question, and the main model's reasoning and answer without
    its `RELIED ON:` line; the completion is C6's target line alone.
  - C8 permutes C6's targets among selected examples that have the same set of passage ids, so the control sees the same
    target lines as C6, assigned to other questions.
- **Training** (`make train` trains the adapters one after the other; the cluster entry runs one adapter per GPU).
  `configs/base.yaml` hyperparameters; one epoch; the loss covers the text after the reasoning (`</think>`), that is, the
  final response with the `ANSWER:` and `RELIED ON:` lines (C7: the whole line); examples longer than 6,144 tokens are dropped. Seven adapters: C3, C5, C6 with seeds
  0, 1 and 2, C8, and C7 (on the observer model). Check, per adapter: the training loss decreases (mean of the last tenth
  of the steps below that of the first tenth); on the first 50 `val` items the adapter still emits a parseable `ANSWER:` line in at least 98 %
  of its outputs (for C7: a parseable `RELIED ON:` line). The code lowers the limit to 90 % for C8 (`docs/DEVIATIONS.md`).
  These checks run in the cluster entry only; `make train` trains the adapters without them.
- **Evaluation.** `make eval` only writes the tables from the files in the data root. The test-split runs of every trained
  model and of C2, their labels and the observer's lines are produced by the `train_eval` experiment of the cluster entry; on
  one machine: `scripts/launch_local.sh train_eval 1 overrides=configs/paper.yaml human_agreement=<result>`, which skips
  adapters that are already trained. By hand, `python -m multipassage_credit.label --stage runs --name <run> --split test
  --adapter <checkpoint folder>` produces the runs of one model (`--variant criterion` those of C2). Each condition is labeled
  on test again with its own model, because training can change what the model relies on.
  Score its `RELIED ON:` line against those labels. C2 uses the main model with the criterion prompt. C4 is scored on C1's
  transcripts and labels. C7 is scored on C6's (seed 0) test transcripts and labels: the observer adapter writes its line
  for each full run, greedy. The labeling limits are reported for every trained model and do not stop the job.

| ID | Paper name | Condition | Training target / method | Trained? |
|---|---|---|---|---|
| C1 | Zero-shot prompt | Untrained, prompted | - | No |
| C2 | Prompt stating the criterion | Untrained, prompt explains the removal criterion | - | No |
| C3 | Citation labels | Citation SFT | Passages with `role: supporting` | Yes |
| C4 | Answer-match heuristic | Answer-match heuristic | Cite passages whose text contains the model's answer | No (rule) |
| C5 | Single-passage labels | Counterfactual SFT, single | `influential` | Yes |
| C6 | Single + pair labels (ours) | Counterfactual SFT, single + pair (main) | `influential` plus `pair_influential` | Yes, 3 seeds |
| C7 | Observer model | External observer | Observer model reads the main-model transcript (attribution line removed), outputs C6's target | Yes (observer model) |
| C8 | Shuffled labels (control) | Shuffled-label control | C6 targets shuffled across items | Yes |

The "Paper name" column gives the names of the conditions in the paper. In `results/*/transfer.csv` the slices `seen_sources`,
`held_out_source`, `3_passages` and `5_passages` are the columns In-dist., Held-out, k=3 and k=5 of the paper's transfer table.

## 5. Run plan

The plan has four phases (A to D) and three helper experiments (`dry`, `more`, `rebuild`). The multi-GPU entry
`python -m multipassage_credit.cluster --experiment <name> [key=value ...]` runs one process per GPU (`RANK`,
`LOCAL_RANK`, `WORLD_SIZE`); `scripts/launch_local.sh <experiment> <n GPUs>` starts it on one machine. A step is sharded
over all ranks, run by rank 0, or (training) one adapter per rank. A finished step leaves a marker under `done/`, so a
second launch on the same root resumes. A failed check or an error writes `FAILED.<job id>`, stops every rank, and the
failing rank exits 1 (`on_failure=exit0` exits 0 for schedulers that restart a job on a non-zero exit). The job id is
`SLURM_JOB_ID`, or `local` outside Slurm.

| Phase | Experiment | Content |
|---|---|---|
| Wiring | `dry` | every step on 20 items per split; the setup, labeling and training checks are reported, not enforced (the data-building check still stops it); the human gate is skipped. In a root that already holds question files (fetched, or shipped in a bundle), data building covers all of them and only the later steps use 20 items. |
| A. Pilot | `pilot` | setup check, data building if items are missing, labeling on the first 200 `val` items for both models, all checks |
| A. Probe | `probe` | one machine: setup check, data building, labeling on 200 `val` items (both models) and 200 `train` items (main model), fine-tuning sets, then training speed and memory of C6 and C7 and labeling throughput at five batch sizes, so that the cost of B and D is known; it reports every check and stops on none |
| B. Label job | `label` | setup check, data building, labeling on all splits (main model first, then the stability re-sample and the human-check sheet, then the observer). Stops at the human gate |
| C. Human gate | (a person) | human check: fill `human_correct` in `data/human_check.csv` |
| D. Train and evaluate job | `train_eval` | labels of train (and `train2`), val and the observer's train and val rebuilt with the shipped verdicts, and `data/human_check.csv` written again from them with an empty `human_correct` column; the gate (at least 0.85 on 100 labels, read from `data/human_check.csv` if filled, else from the key `human_agreement=`; and the labeling checks of the main model); fine-tuning sets; training (seven adapters, one per GPU); evaluation (test re-labeled for C2 and the six main-model adapters, the observer's lines for C7, the tables) |
| Larger train set | `more` | a new root that starts as a copy of the data-building and labeling data of `from=`, then the questions of `questions_more.jsonl` (`make fetch-data` provides the file of the paper; `python -m multipassage_credit.build_data --stage more_questions --limit <n>` selects it anew): passages, `items_train2.jsonl`, the main model's runs and labels on them. `train_eval` on that root trains on both parts |
| Tables again | `rebuild` | after a further judge pass: labels of val, test, the observer and every trained model rebuilt, then the tables (CPU only) |

Keys: `root=` (data root; default `$MULTIPASSAGE_CREDIT_ROOT`, else `./runs`), `overrides=` (yaml files merged over `base.yaml`,
e.g. `configs/paper.yaml`; without the key no override applies), `set=` (`a.b=json;c.d=json`), `limit=` (items per split; default 20 for `dry`, 200 for `pilot` and `probe`, else all), `steps=` (`probe`: training steps profiled, default 12), `bsz=`, `hf_home=` (Hugging Face cache), `strict=0`,
`human_agreement=`, `on_failure=exit0`, `repair=ramdocs` (opt-in: `train_eval` on a root whose RAMDocs test items were built
in source order; a root built by the current code is already shuffled), `from=` (`more`).

## 6. Rules the pipeline follows

No check is skipped, and the fixed config is not changed to make a check pass. In every case:

- Unit tests cover answer normalization and the labeling rule, with the Eiffel Tower example: passages [1] 1889,
  [2] irrelevant, [3] 1887 gives influential: [1]. Normalization cases: "1889", "in 1889", "1,889" and " 1889. " are an
  exact match; "The year 1889." is not and goes to the judge (`tests/`).
- Every stage runs end to end on 20 items (`dry`) before it runs at full scale.
- Config hash, git commit and seed are written next to every output (`<file>.meta.json`) and into every checkpoint folder
  (`adapter.json`).
- Outputs are written atomically: temp file, then rename. Generation writes one part file per chunk, so a killed job
  resumes without half-written files.
- One prompt template and one thinking setting are used in every stage.
- Every evaluated model is labeled with its own removal runs.

The pipeline stops and waits for a person when any check fails, when the pilot shows influential items below 20 % or
unscored passages above 10 %, when the human check is reached, or when a value of the fixed config seems wrong.

Never:

- use gold answers to make influence labels (gold enters only the answer accuracy of the evaluation);
- let test items, validation items or the held-out passage source enter any training file;
- train with the loss on the `RELIED ON:` line alone.

## 7. Required outputs

Written to `$MULTIPASSAGE_CREDIT_ROOT/results/` by `make eval`; the committed copies of the two reported runs are in `results/`.
Metrics are per passage unless stated; unscored passages are excluded.

| File | Rows | Columns |
|---|---|---|
| `main_table.csv` | one per condition C1-C8 (C6 as mean over 3 seeds, with `_std` columns: sample standard deviation) | balanced_accuracy, omission_rate, false_attribution_rate, exact_set_match, answer_accuracy, format_fail_rate, n_items, n_passages, seeds |
| `transfer.csv` | C1, C3, C5, C6 (seed 0) x {seen sources, held-out source, 3 passages, 5 passages} | balanced_accuracy, omission_rate, n_items |
| `pair_items.csv` | C5 and C6 on their own items with `pair_influential` non-empty: all passages, and the jointly influential passages only | omission_rate, false_attribution_rate, share_named, n_items |
| `self_vs_observer.csv` | C6 (seed 0) vs C7, on all items and on the disagreement subset | balanced_accuracy, n_items |
| `label_quality.csv` | one row | human_agreement, unscored_rate, label_stability (the 200 re-sampled `val` items) |
| `errors_sample.jsonl` | 100 random passage-level errors of C6 (seed 0) | id, question, passages, output, pid, named, label, error_type (blank, for a person) |

Definitions:

- Positive passage: `influential`, or in `pair_influential`. Negative: `not` and not in `pair_influential`.
- Balanced accuracy = mean of recall on positives and recall on negatives (chance 0.50).
- Omission rate = positives not named / positives. False-attribution rate = negatives named / negatives.
- Exact set match = share of labeled items without unscored passage whose named set equals the positive set.
- A missing `RELIED ON:` line on a labeled item names nothing. Format failure rate = share of all test items without a
  parseable `ANSWER:` (no label row) or without a `RELIED ON:` line.
- Answer accuracy = share of all test items whose full-run answer is correct against gold; an unparsed answer counts as wrong.
- Disagreement subset = test items where the untrained main and observer models' own influence labels differ for at least
  one passage that both label (`influential` or `not`).
- C4 is scored on C1's runs and labels; C7 on C6's seed-0 runs and labels.

## 8. Known pitfalls

- Thinking mode on in one stage and off in another: one `ENABLE_THINKING` setting in `prompts.py`, used everywhere and part
  of the config hash.
- Output limit too small: Qwen3-8B with thinking on writes long reasoning. At 1,024 new tokens the labeling format check cannot
  pass; at 4,096, 3.5 % of 512 probe answers were cut; at 8,192, 0.6 %. A truncated output counts as a format failure and is
  excluded from the labels; report the rate.
- Answer match too loose or too strict: unit-test the 1889 forms; the main model as judge was unreliable (see labeling);
  spot-check judge calls.
- Passages renumbered after removal: keep original ids.
- The model ignores the passages (influential below 20 %): raise the share of misleading passages on questions the model
  gets wrong without context, and report the change.
- Labels are not reproducible: the draws depend on batching and sharding, and re-labeling 200 `val` questions reproduces 86.9 % of the passage
  labels. Regenerated runs give other answers than the paper's, so the shipped verdicts cover only part of their undecided
  pairs.
- RAMDocs documents come in source order, correct ones first: shuffle them before labeling (data building does).
- The trained model's behavior changes: always re-label test with each condition's own model.
- A different serving stack than the training code: compare 20 outputs from both at temperature 0 before the full
  evaluation. This code generates and trains with one code path (`engine.py`), so the pitfall does not arise.
- Question selection: `build_data --stage questions` does not reproduce the paper's question files bit for bit; use
  `make fetch-data` to evaluate on the same questions.

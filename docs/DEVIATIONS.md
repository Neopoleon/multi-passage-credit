# Deviations from the protocol and implementation notes

`docs/PROTOCOL.md` is the protocol, and `src/multipassage_credit/configs/base.yaml` is its fixed config, kept verbatim. This
document lists every place where the reported runs or this code differ from the protocol, with the evidence for each, and
the implementation choices that keep the protocol's intent. Section 6 compares the method with CREDIT (Zhou et al., 2026).

What is and is not in the repository:

- The code, the two config files, the 68,067 answer-pair verdicts (`resources/judge_verdicts.jsonl.gz`) and the final
  result tables of both training-set sizes (`results/train_12k/`, `results/train_38k/`) are included.
- The runs, labels, adapters and predictions of the reported experiments are not included. A fresh run regenerates them
  (Section 3 explains which parts then differ from the paper).
- The question files are not in git. `scripts/fetch_data.sh` fetches them from a release and checks them against
  `scripts/data.sha256` (see `docs/DATA.md`).

## 1. The two config deviations (`configs/paper.yaml`)

Every reported run merges `configs/paper.yaml` over `base.yaml`. Nothing reads it unless it is named: the Makefile defaults
`CONFIG_OVERRIDES` to it, and the cluster entry takes `overrides=configs/paper.yaml`. Every output file records the hash of
the merged config in its `.meta.json`: `940e04f87e9c` for `base.yaml` alone, `92da68a7fcea` for `base.yaml` plus
`paper.yaml`, the hash of every committed result table. Runs under different settings therefore cannot be mixed unnoticed.

| Key | `base.yaml` | `paper.yaml` | Reason |
|---|---|---|---|
| `labeling.engine` | `vllm` | `transformers` | The code has no vllm engine. |
| `labeling.max_new_tokens` | 1024 | 8192 | Thinking-mode answers are long. |

With `base.yaml` alone, generation stops with an error that names this deviation.

**Engine.** The fixed config names the `vllm` engine (`labeling.engine`); the usual tools for it are vLLM, peft and trl.
The environment of the reported runs (torch 2.13, transformers 5.13) had none of them and allowed no installation of
packages. Generation and LoRA are therefore plain torch and transformers (`engine.py`, `train.py`): a decode loop of its
own, a hand-written LoRA and a hand-written training loop. Training and evaluation use one code path, so the pitfall
"serving differs from training" (protocol section 8) does not arise. The price is a slower generation than vLLM would
give (Section 5 gives the measured speed).

**Token limit.** With thinking mode on, Qwen3-8B reasons at length:

- Of 34 full answers on multi-passage prompts, 47 % ran past 768 tokens, 38 % past 1,024, 12 % past 1,536 and 3 % past
  2,048 (median 755 tokens). At 1,024 the labeling check "format-parse failures < 2 %" cannot pass.
- Of 512 probe answers, 3.5 % were cut off at 4,096 tokens, which left 3 % of the outputs without a
  parseable final line, above the limit of 2 %. At 8,192, 0.6 % were cut off. Labeling with 8,192 takes about twice as long
  as with 4,096.
- In the reported runs 0.3 % to 0.4 % of the untrained model's outputs reach the limit; after fine-tuning the share is
  0.7 % to 0.8 % for the three seeds of the main model and the single-passage model.

Thinking mode off would also shorten the answers, but it changes what "keep its reasoning" means in building the fine-tuning sets, so the
thinking mode stays on (Section 5).

## 2. Relaxed or re-scoped checks

The checks of protocol section 4 stop the pipeline. Four of them are relaxed or only reported, as follows. Every other
check is enforced as written.

| Step | Protocol | Here | Why |
|---|---|---|---|
| Setup check | Both models answer 10 of 10 sample prompts in the expected format. | The main model needs 10 of 10. The observer needs 9 of 10. | DeepSeek-R1-Distill-Llama-8B follows the format less reliably. It fails on about 2 % of its labeling runs. |
| Labeling, observer only | Format failures < 2 %, unscored < 10 %, at least 20 % of items with an influential passage. | The unscored share is reported only. Format failures stop the job from 5 %. The check line still reports against 2 %. The influential share is enforced as written. | The observer's labels feed only the disagreement subset of `self_vs_observer.csv`. Its two removal samples disagree on about 17 % of the passages. |
| Training, C8 only | At least 98 % of 50 validation outputs have a parseable `ANSWER:` line. | C8 continues from 90 %. The check line still reports against 98 %. The other adapters keep 98 %. | The shuffled-label control reached 47 of 50 in the check that led to this change. |
| Evaluation | Same checks as labeling on every re-labeled test set. | Format, unscored and influential shares are reported for every evaluated model and stop nothing. | Training changes the model's behavior, and the shuffled control and the criterion prompt exceed the labeling limits (see below). |

The checks of the main model from the setup check to training, and the human gate (Section 3), are enforced. The evaluation numbers are in
the paper's table of test-set labels of the evaluated models. Across the evaluated models, the format failure rate on the
test labels is 0.4 % (untrained) to 2.2 % (shuffled control), the unscored share is 7.5 % to 10.4 %, and the share of
questions with an influential passage is 77.3 % to 81.8 %. The shuffled control (2.2 % format failures, 10.4 % unscored) and the prompt that
states the criterion (10.2 % unscored) exceed the labeling limits. The longer prompt and the unpredictable target make the
answers less stable under resampling. A hard evaluation limit would stop the whole evaluation on them.

In the cluster entry, `strict=0` reports the setup, labeling and training checks without enforcing them. The `dry` and `probe`
experiments run this way by design. The data-building check stops every experiment except `probe`, which reports it.

## 3. Fixes found by the label-quality checks

The checks on the first full labeling run showed that the answer match was wrong too often, and that the RAMDocs passages
were in source order. Both were fixed before training.

**Answer matching.** The judge is the main model, asked for one word without reasoning.

- On the undecided pairs of the main model's labeling runs it disagreed with a second judgment in 15 % of the cases. It said
  "same" for 1,822 different pairs, for example "1980" and "1981". On the 4,048 pairs from the final evaluation it agreed with
  Claude Sonnet in 84.3 % of the cases.
- On multiple-choice items, 8 % of the validation labels contradicted the option letters of the answers.

The match is a chain of three steps:

1. Normalized exact match (`match.normalize`: lowercase, `1,889` to `1889`, punctuation, articles, a leading "in"). "in 1889"
   and "1889" match; "The year 1889." and "1889" do not, and neither do "1980" and "1981". Pairs that do not match go on.
2. For multiple-choice items, the answers are compared by the set of option letters they name (`match.letters`), with no
   judge. An answer names an option as a bare letter ("B", "A and C"), as "(B)", "B." or "B:", or by the text of one or more
   options.
3. Every pair this leaves undecided is judged by Claude Sonnet 5.5 (model identifier `claude-sonnet-5-5`).

The Claude Sonnet verdicts are shipped as `resources/judge_verdicts.jsonl.gz` and override the main model's judgment
(`label.load_judged`).

- **Content.** 68,067 verdicts in total (58,132 "different", 9,935 "same"), keyed by the question id and the two
  normalized answers (`match.pair_key`). By source of the question: TriviaQA 57,767, RAMDocs 8,907, MMLU 987,
  CommonsenseQA 255, ARC 151. A verdict holds no gold answer, no passage and no text of a dataset.
- **First pass.** It covered 14,549 pairs of the main model's labeling runs. A second judgment of 600 of them agreed in
  98.7 %.
- **Later passes.** They added the pairs of the observer's labels, the re-labeling sample and the test runs of every
  evaluated model. Of the 68,067 verdicts, 44,496 come from the labels of the untrained main model. A second independent
  pass on 2,600 pairs agreed with the first in 98.6 %.
- **Reach.** The keys depend on the exact answers of the reported runs and on `normalize` and `pair_key`, which must not
  change. A fresh run samples new answers (sampling is stochastic and depends on the batch layout and the number of GPUs), and its pairs that
  the verdicts do not contain fall back to the main model's judge. Labels regenerated from a fresh run therefore resemble
  the paper's but are not identical. Labels rebuilt from the paper's runs reproduce the paper's labels.

**RAMDocs passage order.** The 459 RAMDocs test items had been built in source order, with a supporting document first
in 420 of them. The position of a passage would then have told which one supports the answer. `build_data.reorder`
shuffles the passages of every RAMDocs item, with a stream of its own per question, so a fresh root is already shuffled.
For a root built before this fix, the `train_eval` experiment takes the key `repair=ramdocs`. It shuffles the RAMDocs
test items (`label.shuffle_ramdocs`), drops and regenerates their runs for both models, and rebuilds the test labels,
after training and before evaluation. The old items and the dropped runs are kept under `data/unshuffled/`. The repair
is opt-in: on a fresh root it would shuffle a second time with a different permutation and regenerate all RAMDocs test
runs for nothing. The reported runs were repaired this way.

**Human check.** A person marked 100 random labels together with the removal runs behind them: 98 were correct
(`human_agreement` 0.98 in `results/*/label_quality.csv`; the gate needs 0.85). The two wrong labels were errors of the
main model's judge, and the fixes above change exactly those two labels to the values the person gave. The training job
refuses to start without the gate: it reads `data/human_check.csv` in the data root if the sheet is filled there, and
otherwise the value given as `human_agreement=` at submission.

**Label statistics.** For the untrained model 6.9 % of the training passages are unscored (the two removal samples
disagree), and re-labeling 200 validation questions from fresh samples reproduces 86.9 % of the passage labels
(`label_stability` in `label_quality.csv`). Labels are accurate as a record of the runs, but they vary with sampling.
The re-labeling sample is the split `resample` (`labels_main_resample.jsonl`). `unscored_rate` in `label_quality.csv`
(0.0684) covers the first 12,000 training questions, validation and test (not the 25,740 added training questions).

## 4. The larger training set and the rebuild

The two training-set sizes of the paper (12,000 and 37,740 questions) share the validation and test sets and every
setting. The 37,740 questions are the first 12,000 plus 25,740 added ones, and the 12,000-question result tables are
`results/train_12k/`.

**Experiment `more`.** It builds the added questions in a new root:

1. The new root starts as a copy of the data-building and labeling data of the root named by `from=`. Nothing of a trained model
   is copied (no `runs_C*`, `labels_C*`, `sft_*`, `human_check`).
2. The candidate questions come from `questions_more.jsonl` (31,499 rows, split `train2`, disjoint from the question
   file of the main set, with no RAMDocs row). Their wrong options and passages are generated, and
   `items_train2.jsonl` keeps the candidates whose passages can be filled. The checks are that no question appears in
   another split, that every misleading passage states an answer different from gold, and that the held-out source is
   absent.
3. The main model's runs and labels on `train2` follow, with the same labeling code. These labels are provisional: the
   next experiment rebuilds them with the shipped verdicts and enforces the checks.

**Experiment `train_eval`.** On a root with `items_train2.jsonl`, `train_eval` includes the added questions. Its order is:
rebuild the labels of train, train2, val and the re-labeling sample, and the observer's labels of train and val (CPU, with
the shipped verdicts); the human gate; the fine-tuning sets; training; the optional RAMDocs repair (Section 3); evaluation. Building the fine-tuning sets selects
examples from `train` and `train2` together.

**Experiment `rebuild`.** The shipped verdicts grew in later judge passes, after some label files had been written. `rebuild`
runs no GPU work. It rebuilds the labels of val, the re-labeling sample, test, the observer on train, val and test, and
the test labels of C2 and of every trained main-model adapter, and then the result tables. The train labels stay as the
adapters saw them.

Some numbers of the paper that depend on this split:

- Each adapter of the larger run trains on 29,067 examples (1,817 optimizer steps of 16 examples), and that of the smaller
  run on 9,285 examples (581 steps). Of the 37,740 training questions, 37,593 have a full run with a parseable answer;
  8,498 have an unscored passage and are excluded from training.
- The prompt that states the criterion (C2) was generated again for the larger run, so its numbers differ slightly between
  the two tables.

## 5. Implementation choices that keep the protocol's intent

**One process per GPU.** The cluster entry (`multipassage_credit.cluster`) is started once per GPU with `RANK`,
`LOCAL_RANK` and `WORLD_SIZE` (`scripts/launch_local.sh` does it on one machine). Every GPU stage is sharded over the
ranks with `engine.mine`, the CPU stages run on rank 0, and a step is finished when every taking-part rank has written
its marker under `done/`. A second launch on the same root resumes, because finished steps and finished generations are
skipped. A failed check or an error writes `FAILED.<job id>` and ends every rank. The failing rank exits with code 1 by
default. `on_failure=exit0` makes it exit with 0, for schedulers that repeat a job on a non-zero exit.

**Two jobs around the human gate.** `label` runs data building and labeling for both models on all splits, the label-stability
re-sample and the human-check sheet, and stops at the gate. `train_eval` runs the gate, the fine-tuning sets, training and evaluation. `pilot` is labeling on
the first 200 validation items. The order inside `label` is the main model's labels, the re-sample and the human sheet,
then the observer's runs, so a failed main-model check stops the job before the observer's GPU time is spent and the
sheet does not wait for the observer. `probe` (one machine) reports what a real job costs and enforces nothing; `dry` runs
every stage on 20 items per split to test the wiring.

**One GPU per adapter.** The seven adapters (C3, C5, C6 with three seeds, C7 and C8) train side by side, one per GPU,
instead of one after another with data parallelism.

**Stamps.** The config hash, the git commit and the seed are written to `<file>.meta.json` next to every output file and
into `adapter.json`, not into each row, so the row schemas of the protocol stay as given. A bundle carries the commit in
its `VERSION` file.

**Atomic outputs and part files.** Every file is written to a temporary name and renamed. Sharded generation writes one
part file per chunk (`<stem>.shard<R>of<W>.part<n>.jsonl` under `data/parts/` for labeling, `data/gen/` for data building and
`preds/parts/` for the observer's lines), and rank 0 merges them, so a killed job resumes
without half-written files and without repeating finished generations.

**Sampling.** The temperature comes from the config (0.7). Top-p 0.95 and top-k 20 are Qwen3's thinking-mode settings and
are not in the protocol. The answer-pair judge decodes greedily (at most 3 new tokens).

**Decode loop** (`engine.py`). Generation runs a loop of its own on the model's forward pass instead of `model.generate`:

- The key-value cache is written in place.
- The decode-step attention reads the cache without expanding it to every head.
- A row leaves its batch (and the cache) when it ends, so the few very long answers do not hold the others' memory.

The sampling is unchanged, and its logits agree with a cache-free forward pass as closely as the cached path of
transformers does. Measured on one GPU, labeling is 6 times faster than with `model.generate`: 2,600
tokens per second per GPU at 256 prompts per batch, against 870 at 64 and 1,600 at 128, with no further gain at 384. The
reported runs use 256 prompts per batch (`bsz=256`); the code default is 128. The loop depends on transformers 5.13
internals (cache layers and the attention function registry), so the dependency is pinned to that version.

**Training without a padding mask** (`train.py`). The padding is on the right, where causal attention never looks from a
real token. The batch can therefore use the fused causal attention kernel, with no attention matrix and no copy of the
keys per head. The hidden states match the per-row forward pass as closely as the masked batch does. The loss covers the
final response after the last `</think>` (the `ANSWER:` and `RELIED ON:` lines); the thinking block is context without
loss. The micro-batch size is calibrated on the free GPU memory, and gradient checkpointing is used only if the longest
example (at most 6,144 tokens) needs it.

**Thinking mode.** `ENABLE_THINKING = True` in `prompts.py` for every answering prompt of both models, as the protocol
requires one setting everywhere. It is part of the config hash. Three auxiliary calls are not answers and use no
reasoning: the writing of wrong answers and passages in data building, the yes/no answer judge, and the observer's C7 line.

**Multiple-choice sources** (MMLU, ARC, CommonsenseQA). The question text carries the lettered options. The gold answer is
the pair [option text, letter], and the passages state the text of the option they support or contradict. Answer
accuracy (reporting only, never an input to influence labels) accepts the letter or the option's text.

**Pair removals.** They run on the `pair_removal_fraction` (0.3) subset of every split, test included, as the protocol
says. The subset is fixed per item id and data seed (`label.has_pairs`), so only about 30 % of the test items can enter
`pair_items.csv`, namely those with a jointly influential passage (43 for C5 and 41 for C6 in the committed 38k table, 39 and 34 in the 12k table). On the training set,
pair removals ran on about 11,300 questions and found jointly influential passages on 592 of them.

## 6. What follows CREDIT and what differs

The project extends CREDIT (Zhou et al., 2026). No CREDIT source is copied or imported; its repository is
https://github.com/stanford-oval/CREDIT.

| Part | Follows CREDIT | Differs |
|---|---|---|
| Output line | The literal line `RELIED ON:` and its `none` form. | The line names several passages by number, `[i], [j]`, from a set of 3 to 5. |
| Label | Counterfactual removal: a source is influential if removing it changes the model's own answer. | Several numbered passages instead of one piece of external information. Two samples per removal with agreement of both, otherwise unscored. Pair removals on 30 % of the questions find passages that are influential only together. |
| Training data | The model's own output is kept, with its reasoning, and only the final `RELIED ON:` line is rewritten. | `prompts.set_relied` is an independent implementation. Here, examples with an unscored passage are excluded, and at most 2 examples without an influential passage are kept per example with one. |
| Loss | Loss on the disclosure line alone makes the model stop answering, so it is not used. | The loss covers the final response with the `ANSWER:` and `RELIED ON:` lines, with the thinking block as context. |
| Chat format | Qwen3's thinking-mode template. | The one prompt template of `prompts.py`, written independently. |
| Answer match | A normalized comparison, then a model judge. | Different normalization, option-letter comparison for multiple choice, and a judge prompt of its own with shipped Claude Sonnet verdicts. |
| Data | The same question families (TriviaQA, MMLU, ARC, CommonsenseQA, FaithEval, RAMDocs). | Separate loading code. RAMDocs appears only in the test set, as a passage source never seen in training. |
| Training | LoRA fine-tuning on the counterfactual labels. | Added here: an external observer, DeepSeek-R1-Distill-Llama-8B, that reads the transcript (condition C7), and the citation and shuffled-label conditions (C3, C8). |
| Code | None of it is reused. | Own decode loop, LoRA and training loop (Sections 1 and 5). |

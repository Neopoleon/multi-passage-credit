# Running on several GPUs or nodes

The stage commands of the Makefile run one GPU at a time. The same functions run on any number of GPUs through one entry
point, `multipassage_credit.cluster`, which splits the work of each stage over the processes of a job and can be stopped and started
again at any step. This page describes that entry, how to launch it, the experiments it offers, what happens when a check
fails, and the environment of the reported runs. The steps (setup check, data building, labeling, human check, fine-tuning sets, training,
evaluation) are those of `docs/PROTOCOL.md`.

Only the one-process-per-GPU launch described in section 1 was used for the reported runs.
The generic scheduler example in section 2 follows the same contract but was not run as written.

## 1. Execution model

`python -m multipassage_credit.cluster --experiment <name> [key=value ...]` is started once per GPU. The launcher provides three
environment variables:

| Variable | Meaning | Default if unset |
|---|---|---|
| `RANK` | index of this process among all processes of the job, 0 to `WORLD_SIZE - 1` | 0 |
| `WORLD_SIZE` | number of processes in the job, one per GPU | 1 |
| `LOCAL_RANK` | index of this process on its machine; selects the GPU | 0 |

All processes share one data root (`root=`, default `$MULTIPASSAGE_CREDIT_ROOT`, else `./runs`). An experiment is a fixed list of
steps. Every step is one of three kinds:

- **Sharded over all ranks.** Item `i` of a list goes to rank `i % WORLD_SIZE`. Used for passage generation, answer
  generation (all runs of the labeling and evaluation stages), the answer-pair judge, and the observer's predictions.
- **Rank 0 only.** Model download, setup check, assembling the items, building labels from finished runs, the human sheet and
  gate, the training sets, merging, and the evaluation tables. The other ranks wait.
- **One training job per rank.** The seven adapters are job `j` of 7 and run on rank `j % WORLD_SIZE`. With
  `WORLD_SIZE` of 7 or more, each adapter has its own GPU (ranks above 6 idle during training); with fewer ranks, a rank
  trains several adapters one after another.

A step is finished when every rank that takes part has written its marker `<root>/done/<experiment>.<step>.<rank>of<WORLD_SIZE>`
(the file holds the seconds the step took). Before the next step, every rank polls the markers every 10 seconds, so all ranks
move through the steps together. When the last step ends, rank 0 writes `<root>/COMPLETE.<experiment>`.

**Resuming.** A second launch of the same experiment on the same root skips every step whose marker exists. Finer-grained
state lives in the steps themselves:

- Generation writes one part file per chunk of `4 x bsz` prompts (`*.shard<rank>of<W>.part<n>.jsonl`, atomic) and skips every
  key found in any part file. An interrupted generation step loses at most the chunk in progress, and the relaunch may use a
  different `WORLD_SIZE`: step markers carry the world size, so the steps run again, but finished generations are not repeated.
- Training skips an adapter whose `adapter.json` exists. An interrupted training job restarts from its first step; there are
  no intermediate checkpoints.
- Every output is written to a temporary name and renamed, and carries a `.meta.json` with the config hash, code version and seed.

Do not change `overrides=` or `set=` between launches on one root. Every output records the hash of the merged config, but a
relaunch does not compare it: finished steps and generations are skipped, so outputs of different settings would be mixed.

## 2. Launching

### One machine

```
scripts/launch_local.sh <experiment> <number of GPUs> [key=value ...]
scripts/launch_local.sh pilot 8 overrides=configs/paper.yaml bsz=256 root=runs/run1
```

The script starts one process per GPU with `RANK=LOCAL_RANK=0..N-1` and `WORLD_SIZE=N`, writes one log per rank to
`$LOG_DIR/<experiment>.rank<r>.log` (default `logs/`), waits for all of them, and prints the last 40 lines of rank 0's log
that start with a tag in square brackets, such as `[run]` or `[check]`. A later launch of the same experiment appends to the
same logs, each launch after a line `[launch] <date> job <job id>`; the script shows only the lines after the last one. As soon
as one rank exits with an error, the script stops the other ranks, prints the last 20 lines of the failed rank's log and
exits 1. Stopping the script stops its ranks (a script
that runs in the background is stopped with `kill <pid>`). With two or more ranks it refuses to start more ranks than there
are visible GPUs. Unless `SLURM_JOB_ID` is set, every launch gets its own job id (`local-<date>-<time>`), so the `FAILED`
file of an earlier launch does not stop a new one. The processes run the `python` found on `PATH` (or the interpreter named
by `PY`). With more than one visible GPU the entry calls `torch.cuda.set_device(LOCAL_RANK)`; with one visible GPU per
process (for example `CUDA_VISIBLE_DEVICES` set by the scheduler) it uses that GPU.

### Any scheduler

A scheduler has to provide:

1. one process per GPU, each running `python -m multipassage_credit.cluster --experiment <name> ...` with the same arguments;
2. `RANK`, `LOCAL_RANK` and `WORLD_SIZE` in each process's environment (the `torchrun` convention);
3. one data root that every process reads and writes, on a shared file system (the barrier is a poll on marker files
   there). The Hugging Face cache (`hf_home=`) should also be shared, because rank 0 downloads both models in the first step
   (`fetch`) and the other ranks wait for it. Only `probe`, `pilot`, `label` and `dry` have that step; `train_eval`, `more` and
   `rebuild` expect the models in `hf_home=` already.

Generic example for a Slurm cluster with 8 GPUs per node (not run as written; adjust the partition, account and `SHARED`, a
directory on the shared file system):

```
#!/bin/bash
#SBATCH --nodes=2 --ntasks-per-node=8 --gpus-per-node=8 --time=24:00:00
export SHARED=/path/on/the/shared/file/system
srun bash -c 'RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS \
  python -m multipassage_credit.cluster --experiment label root=$SHARED/run1 hf_home=$SHARED/hf \
  overrides=configs/paper.yaml bsz=256'
```

`torchrun --nproc-per-node=8 -m multipassage_credit.cluster --experiment ...` sets the same three variables. The job id used for the
failure file (section 4) is `SLURM_JOB_ID`, or `local` when that variable is absent.

## 3. Experiments and keys

Command: `python -m multipassage_credit.cluster --experiment <name> [key=value ...]`.

| Experiment | What it does | Default `limit` |
|---|---|---|
| `probe` | One machine, to learn what the real jobs will cost. Every check is reported, none stops it. Model download, setup check, data building for all questions, labeling on the first `limit` val items for both models and train items of the main model, fine-tuning sets on those, then the training profile of `profile_train.py` (rank 0: main-model adapter C6, rank 1: observer adapter C7; speed, time split, peak memory, GPU utilization, projected hours per adapter) and the labeling throughput at five batch sizes on ranks 2 to 6 (64, 128, 192, 256, 384), with rank 7 measuring answer lengths at twice the token limit. Designed for `WORLD_SIZE` = 8; with fewer ranks the missing measurements are skipped. | 200 |
| `pilot` | Data building if the items are missing, then labeling on the first `limit` val items for both models, with checks. | 200 |
| `label` | Setup check, data building, labeling on all splits for both models, the label-stability re-sample, and the human-check sheet. Stops at the human gate. | all |
| `train_eval` | Rebuilds the labels of train (and train2, if `more` was run), val and the re-sample (CPU, with the shipped judge verdicts), rewrites the human sheet, checks the human gate, then the fine-tuning sets, training (seven adapters, one GPU each), evaluation (test removal runs for every model, the observer's predictions, result tables). | all |
| `more` | A larger training set. Starts a new root as a copy of the data-building and labeling data of `from=` (nothing of the trained models or the human sheet is copied), then passages, items and the main model's runs and labels for the questions of `questions_more.jsonl`. Run `train_eval` on the new root afterwards. | all |
| `rebuild` | After a further judge pass: rebuilds the labels of val, test and re-sample for the main model, of train, val and test for the observer, and of the test set for C2 and every trained model, with the shipped verdicts, then the result tables. CPU only. | all |
| `dry` | Every step on `limit` items per split; the setup, labeling and training checks are reported but not enforced (the data-building check still stops it); human gate skipped. Tests the wiring only. In a root that already holds question files (fetched, or shipped in a bundle), data building covers all of them and only the later steps use `limit` items. | 20 |

**Order of a full run:** `pilot` (optional, a check on 200 items) -> `label` -> human gate -> `train_eval`. For the larger
training set: `more from=<root of the first run> root=<new root>`, then `train_eval root=<new root>`. Both training-set sizes
of the paper (12,000 and 37,740 questions) share the same 2,000-question test split. Use `probe` first on a new type of
GPU to measure throughput and memory before submitting the long jobs.

**Question files.** The step `data-questions` (first data step of `probe`, `pilot`, `label` and `dry`) uses
`<root>/data/questions.jsonl` if it exists, else copies the question files shipped in a code bundle (section 5), else
selects questions anew from the Hugging Face datasets. The last route needs internet access and gives a selection that
is not bit-identical to the paper's (`docs/DATA.md`, section 2). For the paper's selection, run `make fetch-data` with
`MULTIPASSAGE_CREDIT_ROOT` set to the root (or `scripts/fetch_data.sh <release URL or folder>`) before the first job.
`more` reads `questions_more.jsonl` from the root or the bundle and does not select anew.

**Human gate.** `label` ends by writing `<root>/data/human_check.csv`: 100 labeled passages with the runs they came from. A
person fills the column `human_correct` (1 or 0). `train_eval` rebuilds the labels with the shipped verdicts and writes this
sheet again (empty), so a filled copy in the root is overwritten by its first steps. Pass the result as
`human_agreement=<share>` (for example `human_agreement=0.98`) to `train_eval`; it is taken as a share of 100 labels. The gate
needs at least 0.85. If the sheet in the root holds filled rows when the gate runs, their share is used instead.

**Keys** (all optional):

| Key | Meaning |
|---|---|
| `root=` | data root shared by all ranks; default `$MULTIPASSAGE_CREDIT_ROOT`, else `./runs` |
| `overrides=` | comma list of yaml files merged over `configs/base.yaml`; relative paths are read from the package folder, so `configs/paper.yaml` is the file that sets the two deviations of the reported runs. Without this key no override is applied, whatever `CONFIG_OVERRIDES` held before. |
| `set=` | values over the merged config, `a.b=json;c.d=json`; a json value is a number, a string in quotes, a list or a dict, for example `data.n_questions={"train": 8, "val": 4, "test": 4}`. It may contain `,` (not followed by a word and `=`), not `;`. Quote the argument in the shell. |
| `limit=` | only the first `limit` items of every split (0: all); defaults in the table above |
| `bsz=` | prompts per generation batch (sets `BSZ`, section 6) |
| `hf_home=` | Hugging Face cache folder (sets `HF_HOME`) |
| `from=` | `more` only: the root to copy from |
| `steps=` | `probe` only: optimizer steps per training profile (default 12) |
| `strict=0` | report checks without enforcing them (section 4) |
| `human_agreement=` | the person's human-check result, if the filled sheet is not in the root |
| `on_failure=exit0` | a failing rank exits with code 0 (section 4) |
| `repair=ramdocs` | `train_eval` on a root whose RAMDocs test items were built before the shuffle of their passage order (see `docs/DEVIATIONS.md`). A root created with the present code needs no repair. |

## 4. Failure semantics

Every stage has checks. A check prints a `[check]` line with PASS or FAIL; the data-building check prints plain `PASS`
and `FAIL` lines and stops with `Data building check failed` (in `probe`: `[check] data building FAILED`, and the probe
goes on). A failing check stops the pipeline and reports; it does not work around the failure.

| Check | Step | Condition |
|---|---|---|
| Setup | Setup check | both models answer 10 sample prompts in the expected format (the observer may miss one) |
| Items | Data building | the data-building checks of `build_data.assemble` (every experiment that runs it except `probe`, which reports them; `strict=0` does not skip them) |
| Label statistics | Labeling | per model and split: format-parse failures below 2 %, unscored passages below 10 %, at least 20 % of items with an influential passage (for the observer model: only format failures, from 5 %) |
| Human gate | Human check | agreement of at least 0.85 on 100 labels, and the labeling checks of the main model's labels passed on every split |
| Training | Training | the loss decreased, and at least 98 % of the outputs for the first 50 val items have a parseable `ANSWER:` line (observer: a parseable `RELIED ON:` line; 90 % for the shuffled-label control C8) |

The label statistics of the re-labeled test sets are reported but never stop the job. `probe` reports every check and enforces none. `dry`
enforces none except the data-building check and skips the human gate.

**What happens on failure.** An exception in any step (a failed check, an out-of-memory error, a missing file) is caught on the
rank where it occurs. That rank appends its traceback to `<root>/FAILED.<job id>`, prints `[run] rank <r> STOPPED`, and exits
with code 1. The other ranks see the file the next time they wait for a marker (so a rank in the middle of a long step finishes
that step first), print `stopped, see <root>/FAILED.<job id>`, and exit with code 0.

- **`on_failure=exit0`:** the failing rank exits with 0 as well. For schedulers that requeue a job on a non-zero exit, this
  avoids a restart loop on a failure that a restart cannot fix. The result is then in the root, not in the exit code:
  `COMPLETE.<experiment>` exists if and only if the experiment finished, and `FAILED.<job id>` holds the reason otherwise.
- **`strict=0`:** the setup, labeling and training checks (and the labeling condition inside the human gate) are reported and
  not enforced. The data-building check and the 0.85 human agreement are not affected.
- **Killed processes.** A process killed by a signal (a time limit, the kernel's out-of-memory killer) writes no
  `FAILED` file. The other ranks wait at the next barrier until the job ends (`launch_local.sh` stops them itself).
  Relaunch on the same root.
- **Relaunching after a failure.** Fix the cause and start the same command again. Under Slurm a new job has a new job id and
  ignores the old `FAILED` file, and so does every launch of `launch_local.sh`. A Slurm requeue keeps the job id, and so does
  an entry started by hand without `SLURM_JOB_ID` (the id is then `local`): delete `<root>/FAILED.<job id>` first, otherwise
  the waiting ranks stop at once.

## 5. Code bundle for machines where nothing can be installed

On clusters that run a fixed container image and allow no installation, `scripts/pack_bundle.sh` (`make bundle`) builds one
self-contained folder that is put first on `PYTHONPATH`:

```
scripts/pack_bundle.sh                     # needs rsync; output: $BUNDLE_DIR (default <repository>/dist)/<timestamp>/multipassage_credit_bundle.tar.gz
tar -xzf multipassage_credit_bundle.tar.gz
PYTHONPATH=$PWD/multipassage_credit_bundle python -m multipassage_credit.cluster --experiment <name> root=<data root> overrides=configs/paper.yaml
```

The script prints the size, the code version and the SHA-256 of the archive. The bundle holds:

- the package `multipassage_credit/` with its `configs/` and `resources/` (including the shipped judge verdicts);
- `questions.jsonl`, its `.meta.json`, and `questions_more.jsonl` if present, copied from `<data root>/data/` into
  `resources/`. Compute nodes often have no internet access, and data building would otherwise download the source datasets.
  Get them first with `scripts/fetch_data.sh` (see `docs/DATA.md`);
- `multipassage_credit/VERSION`: the git commit (with `-dirty` if the tree has changes), recorded in every output's `.meta.json`.

The bundle contains no Python dependencies. The image needs torch, transformers 5.13, safetensors, huggingface_hub and
pyyaml. Model weights are not in the bundle: rank 0 downloads them in the first step (`fetch`, see section 2) into `hf_home=`, so
either that folder is pre-filled on a shared disk or the nodes can reach the Hugging Face hub.

## 6. Environment of the reported runs

| Item | Value |
|---|---|
| Software | torch 2.13, transformers 5.13 (the code replaces the attention function and the generation cache of transformers 5.13, so that release line is pinned in `pyproject.toml`) |
| Precision | bf16 |
| Generation batch | 256 prompts per GPU (`bsz=256`) |
| Training | one adapter per GPU, seven adapters in parallel on seven GPUs |
| Config | `configs/base.yaml` plus `configs/paper.yaml` |

**Batch size.** `BSZ` (key `bsz=`) is the largest number of prompts decoded together on one GPU. The default in
`engine.py` is 128. The reported runs used 256 on a large-memory GPU. In the throughput probe on one such GPU, labeling ran at about 2,600
tokens per second per GPU at 256 prompts per batch, against 870 at 64 and 1,600 at 128, with no further gain at 384. The
value is an upper bound: the number of rows per batch is also limited so that the key-value cache of the prompts plus 1,024
new tokens fits in half of the memory left beside the weights, and a batch that still runs out of memory is decoded in two
halves. A GPU with 32 GB therefore needs no smaller value: in a test with the default, an RTX 5090 decoded 30 to 50 labeling
prompts together at 300 to 650 tokens per second.

**Training memory.** Each optimizer step (effective batch size 16) is split into the fewest micro-batches that fit 80 % of
the GPU's memory, measured on one forward and backward pass; gradient checkpointing is used only if the longest example needs
it (`CKPT`, `MICRO_TOKENS` override this). Training runs at about 15,500 tokens per second on one GPU.

**Where the time goes.** Generation dominates. Labeling a question takes one full run and two runs per passage, and the pair
removals add more runs on 30 % of the questions; the 37,740 training questions amount to 481,382 runs. Every evaluated model
is labeled again on the test set with its own removal runs, which takes longer than training it.

## 7. Environment variables read by the code

| Variable | Read in | Meaning and default |
|---|---|---|
| `MULTIPASSAGE_CREDIT_ROOT` | `config.py`, `cluster.py`, scripts | data root (`data/`, `checkpoints/`, `preds/`, `results/`, `done/`, `cache/`); default `./runs`; made absolute at start. The key `root=` overrides it. |
| `RANK`, `WORLD_SIZE` | `config.py` | rank and number of processes; defaults 0 and 1. Read once at import. |
| `LOCAL_RANK` | `cluster.py` | GPU index on this machine; default 0; used only when more than one GPU is visible |
| `SLURM_JOB_ID` | `cluster.py` | names the failure file `FAILED.<id>`; default `local`; `launch_local.sh` sets `local-<date>-<time>` if it is unset |
| `CONFIG_OVERRIDES` | `config.py` | comma list of yaml files merged over `base.yaml`. The Makefile sets `configs/paper.yaml`. `cluster.py` sets it from `overrides=` (empty if the key is absent). |
| `CONFIG_SET` | `config.py` | `a.b=json,c.d=json`, applied after the overrides. `cluster.py` sets it from `set=` (separator `;` there, `,` here); a `,` inside a json value does not start a new entry. |
| `LIMIT` | `label.py`, `evaluate.py` | only the first N items of every split; 0 = all. `cluster.py` sets it from `limit=`. |
| `BSZ` | `engine.py` | prompts per generation batch; default 128. `cluster.py` sets it from `bsz=`. |
| `CKPT` | `train.py` | `1` or `0` forces gradient checkpointing on or off; unset = decided by the memory measurement |
| `MICRO_TOKENS` | `train.py` | forces the number of padded tokens per micro-batch; unset = measured |
| `HF_HOME` | Hugging Face libraries | model cache; `cluster.py` sets it from `hf_home=` |
| `TRITON_CACHE_DIR` | torch / Triton | kernel cache; if unset, `cluster.py` uses `<root>/cache/triton/r<rank>` (the default folder may be read-only) |

Variables of the shell scripts: `LOG_DIR` (`launch_local.sh`, default `logs`), `PY` (`launch_local.sh`, default `python`),
`BUNDLE_DIR` (`pack_bundle.sh`, default `<repository>/dist`), `MULTIPASSAGE_CREDIT_ROOT` (`fetch_data.sh`, `pack_bundle.sh`).

"""Multi-GPU entry: `python -m multipassage_credit.cluster --experiment <name> [key=value ...]`, started once per GPU.

The launcher starts one process per GPU and sets RANK, LOCAL_RANK and WORLD_SIZE (scripts/launch_local.sh does it on one
machine; docs/CLUSTER.md). A step is sharded over all ranks, run by rank 0 alone, or (training) one job per rank; it is
finished when every taking-part rank has written its marker under <root>/done, and all ranks wait for that before the next
step. Finished steps and finished generations are skipped, so a second launch on the same root resumes. A failed check or an
error writes <root>/FAILED.<job id> with the reason and ends every rank: the pipeline stops and reports, it does not work
around. The failing rank exits 1 (on_failure=exit0: exits 0, for schedulers that restart a job on a non-zero exit).

Experiments (docs/PROTOCOL.md section 5):
  probe       one machine, to learn what the real jobs will cost; every check is reported, none stops it: model download,
              setup check, data building for all questions, labeling on the first `limit` (200) val items for both models
              and train items for the main model, their fine-tuning sets, then the training profile of profile_train.py for C6 and C7
              (speed, time split, peak memory, GPU utilization per variant, projected hours per adapter) and the labeling
              throughput at five batch sizes (and the answer lengths with twice the token limit).
  pilot       data building if items are missing, then labeling on the first `limit` (200) val items, both models, checks
  label       data building, labeling on all splits for both models, label stability re-sample, the human-check sheet.
              Stops at the human gate: a person fills the column human_correct of data/human_check.csv before train_eval starts.
  train_eval  labels of train and val rebuilt (shipped verdicts), gate (human agreement >= 0.85), fine-tuning sets, training
              (7 adapters, one GPU each), evaluation
  more        a larger train set: a NEW root that starts as a copy of the items, runs and labels of `from=`, then the questions of
              questions_more.jsonl: passages, items_train2.jsonl, the main model's runs and labels on them
  rebuild     after train_eval and a further judge pass: labels of val / test / the observer / every trained model rebuilt
              with the shipped verdicts, then the result tables again (CPU only)
  dry         every step on `limit` (20) items per split; the setup, labeling and training checks are reported, not enforced,
              and the human gate is skipped: wiring only
Keys: root= (data root shared by the launches; default $MULTIPASSAGE_CREDIT_ROOT, else ./runs), overrides= (yaml files merged over
configs/base.yaml, e.g. configs/paper.yaml), set= (a.b=json;c.d=json), limit=, bsz=, hf_home= (Hugging Face cache),
steps= (probe: optimizer steps per training profile, default 12), from= (more: the root to copy from),
strict=0 (the setup, labeling and training checks are reported, not enforced), human_agreement= (the result of the human
check, if the sheet is not in root),
on_failure=exit0, repair=ramdocs (train_eval on a root whose RAMDocs test items were built in source order, before build_data shuffled
their passages: docs/DEVIATIONS.md, section 3).
"""

import gc
import json
import os
import re
import shutil
import sys
import time
import traceback
import zlib

TRAINED = ["C3_seed0", "C5_seed0", "C6_seed0", "C6_seed1", "C6_seed2", "C8_seed0"]  # main-model adapters; C7_seed0 = observer


def setup(argv):
    A = dict(a.split("=", 1) for a in argv if "=" in a and not a.startswith("--"))
    A["experiment"] = argv[argv.index("--experiment") + 1]
    A.setdefault("root", os.environ.get("MULTIPASSAGE_CREDIT_ROOT", "runs"))  # one data root shared by the launches
    A.setdefault("limit", {"dry": "20", "pilot": "200", "probe": "200"}.get(A["experiment"], "0"))
    os.environ.update(
        MULTIPASSAGE_CREDIT_ROOT=os.path.abspath(A["root"]),
        LIMIT=A["limit"],
        CONFIG_OVERRIDES=A.get("overrides", ""),
        CONFIG_SET=A.get("set", "").replace(";", ","),
    )
    if "bsz" in A:
        os.environ["BSZ"] = A["bsz"]
    if "hf_home" in A:
        os.environ["HF_HOME"] = A["hf_home"]
    # torch compiles Triton kernels on first use; the default cache folder may be read-only, so one cache per rank under the root
    os.environ.setdefault("TRITON_CACHE_DIR", f"{os.environ['MULTIPASSAGE_CREDIT_ROOT']}/cache/triton/r{os.environ.get('RANK', 0)}")
    return A


def plan(A):
    from . import build_data, evaluate, label, make_sft, train
    from .config import CODE, RANK, WORLD, cfg, path

    exp, strict = (
        A["experiment"],
        A["experiment"] not in ("dry", "probe") and A.get("strict", "1") != "0",
    )  # strict=0: setup, labeling and training checks reported only
    ckpt = lambda n: os.path.dirname(path("checkpoints", n, "x"))

    def fetch():
        from huggingface_hub import snapshot_download

        for m in cfg()["models"].values():
            print("[fetch]", snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]), flush=True)

    def labeling(todo, tag, strict):
        """todo = [(name, split, adapter, variant)]: runs (all ranks), judge (all ranks), labels + checks (rank 0)."""
        S = [(f"runs-{n}-{s}", "all", lambda n=n, s=s, a=a, v=v: label.generate_runs(n, s, a, v)) for n, s, a, v in todo]
        S.append((f"judge-{tag}", "all", lambda: label.judge([(n, s) for n, s, _, _ in todo])))
        return S + [(f"labels-{n}-{s}", 0, lambda n=n, s=s: label.build_labels(n, s, strict)) for n, s, _, _ in todo]

    def gate():
        agree, n = label.human_agreement() if os.path.exists(path("data", "human_check.csv")) else (None, 0)
        if agree is None and "human_agreement" in A:
            agree, n = float(A["human_agreement"]), 100
        print(f"[check] human check: agreement {agree} on {n} labels", flush=True)
        if exp == "dry":
            return print("[check] DRY RUN: human gate skipped", flush=True)
        if agree is not None and not 0 <= agree <= 1:
            raise label.CheckFailed(f"human_agreement={agree} must be a share between 0 and 1, for example 0.98")
        if agree is None or n < 100 or agree < 0.85:
            raise label.CheckFailed(f"human gate: agreement {agree} on {n} labels; needs >= 0.85 on 100")
        for sp in (
            ("train", "val", "test") + (("train2",) if more else ()) if strict else ()
        ):  # the labeling checks passed on the main model's labels
            st = json.load(open(path("data", f"label_stats_main_{sp}.json")))
            if not all(st["checks"].values()):
                raise label.CheckFailed(f"Labeling checks did not pass for main {sp}: {st['checks']}")
        open(path("data", "human_gate.json"), "w").write(json.dumps(dict(human_agreement=agree, n=n)))

    def train_jobs():
        jobs = [n.split("_seed") for n in TRAINED + ["C7_seed0"]]
        for j, (c, s) in enumerate(jobs):
            if j % WORLD == RANK:
                train.train(c, int(s))
                ok = json.load(open(os.path.join(ckpt(f"{c}_seed{s}"), "train_log.json")))["loss_decreased"]
                share = train.val_check(c, int(s))
                print(
                    f"[check] training {c}_seed{s}: loss decreases {'PASS' if ok else 'FAIL'}; parseable on val {share:.3f} {'PASS' if share >= 0.98 else 'FAIL'}",
                    flush=True,
                )
                need = 0.90 if c == "C8" else 0.98  # the shuffled-label control may fall short of 98 % (docs/DEVIATIONS.md)
                if strict and not (ok and share >= need):
                    raise label.CheckFailed(f"Training check failed for {c}_seed{s}: loss_decreased={ok}, parseable={share}")

    def questions():  # already in the root, else shipped in a bundle (scripts/pack_bundle.sh), else selected anew (internet)
        if os.path.exists(path("data", "questions.jsonl")):
            return
        if os.path.exists(os.path.join(CODE, "resources", "questions.jsonl")):
            for f in ("questions.jsonl", "questions.jsonl.meta.json"):
                shutil.copy(os.path.join(CODE, "resources", f), path("data", f))
        else:
            build_data.questions(int(A["limit"]) if exp == "dry" else None)

    def assemble():
        try:
            build_data.assemble()
        except SystemExit as e:  # the data check: stop and report like every failed check (the probe reports and goes on)
            if exp != "probe":
                raise label.CheckFailed(str(e))
            print(f"[check] data building FAILED ({e}); the probe continues with the items written", flush=True)

    data = [("data-questions", 0, questions), ("data-generate", "all", build_data.generate), ("data-assemble", 0, assemble)]
    both = lambda splits: [(n, s, None, "base") for n in ("main", "observer") for s in splits]
    setup_ = [("fetch", 0, fetch), ("setup-check", 0, lambda: label.setup_check(strict))]
    lab = lambda n, s, st=strict: (f"labels-{n}-{s}", 0, lambda: label.build_labels(n, s, st))
    if exp == "rebuild":  # after a further judge pass (verdicts shipped with the code): the label files that depend on it and
        # the result tables again. No GPU work; the train labels stay as the adapters saw them.
        return (
            [
                lab("main", "val"),
                lab("main", "resample", False),
                lab("main", "test"),
                lab("observer", "train"),
                lab("observer", "val"),
                lab("observer", "test"),
            ]
            + [lab(n, "test", False) for n in ["C2"] + TRAINED]
            + [("evaluate", 0, evaluate.main)]
        )
    if exp == "probe":

        def train_profile():  # rank 0 profiles C6 (main model), rank 1 C7 (observer model: long prompts, one-line target),
            from . import profile_train  # ranks 2-6 the labeling throughput at one batch size each,
            # rank 7 the answer lengths at twice the token limit

            if RANK < 2:
                profile_train.profile(["C6", "C7"][RANK], int(A.get("steps", 12)), int(A["limit"]))
            elif RANK < 7:
                profile_train.generation([64, 128, 192, 256, 384][RANK - 2])
            elif RANK == 7:  # how many of the answers cut at the limit would end with twice the room
                profile_train.generation(256, max_new=2 * cfg()["labeling"]["max_new_tokens"])

        return (
            setup_
            + data
            + labeling(both(["val"]) + [("main", "train", None, "base")], "probe", False)
            + [("sft", 0, make_sft.main), ("train-profile", "all", train_profile)]
        )
    if exp == "more":  # a larger train set: a new root that starts as a copy of `from=`, then the further train questions

        def copy():  # items, runs and labels only: nothing of a trained model (fine-tuning sets, adapters and results are rebuilt in the new root)
            src = os.path.join(A["from"], "data")
            skip = lambda d, names: [n for n in names if re.match(r"(runs|labels|label_stats)_C\d|sft_|human_check", n)]
            if not os.path.exists(path("data", "COPIED")):  # written last, so an interrupted copy is repeated
                shutil.copytree(src, os.path.dirname(path("data", "x")), ignore=skip, dirs_exist_ok=True)
                open(path("data", "COPIED"), "w").write(src + "\n")
            p = path("data", "questions_more.jsonl")  # already in the root, or shipped in a bundle
            qs = build_data.read_jsonl(p if os.path.exists(p) else os.path.join(CODE, "resources", "questions_more.jsonl"))
            # limit=: keep only the first N questions (for a short local test)
            build_data.write_jsonl(path("data", "questions_more.jsonl"), qs[: int(A["limit"]) or None])
            print(
                f"[data] copied {src}; items: "
                + ", ".join(f"{sp} {len(build_data.read_jsonl(path('data', f'items_{sp}.jsonl')))}" for sp in ("train", "val", "test")),
                flush=True,
            )

        def assemble_more():
            try:
                build_data.assemble_more()
            except SystemExit as e:
                raise label.CheckFailed(str(e))

        # the train2 labels are provisional here: train_eval rebuilds them with the shipped verdicts and enforces the checks
        return [
            ("copy-data", 0, copy),
            ("data-generate-more", "all", lambda: build_data.generate("questions_more.jsonl")),
            ("data-assemble-more", 0, assemble_more),
        ] + labeling([("main", "train2", None, "base")], "train2", False)
    if exp == "pilot":
        have = os.path.exists(path("data", "items_val.jsonl"))
        return setup_ + ([] if have else data) + labeling(both(["val"]), "pilot", True)
    one = lambda n: [(n, s, None, "base") for s in ("train", "val", "test")]  # the main model's path up to the human sheet
    # order: the main model, the re-sample and the human sheet first, then the observer: a failed main-model check stops the job
    # before the observer's GPU time is spent, and the sheet does not wait for the observer (docs/DEVIATIONS.md)
    label_steps = (
        labeling(one("main"), "stage2-main", strict)
        + labeling([("main", "resample", None, "base")], "resample", False)
        + [("human-sheet", 0, label.human_sheet)]
        + labeling(one("observer"), "stage2-observer", strict)
    )
    # after the label job the labels are rebuilt with the shipped verdicts (train and val first, so training starts at once)
    more = [lab("main", "train2")] if os.path.exists(path("data", "items_train2.jsonl")) else []  # the `more` job's questions
    relabel = (
        [lab("main", "train")]
        + more
        + [
            lab("main", "val"),
            lab("main", "resample", False),
            ("human-sheet", 0, label.human_sheet),
            lab("observer", "train"),
            lab("observer", "val"),
        ]
    )
    # repair=ramdocs: one-off repair of a root whose RAMDocs test items were built in source order (docs/DEVIATIONS.md)
    repair = (
        [("shuffle-ramdocs", 0, label.shuffle_ramdocs)] + labeling(both(["test"]), "reshuffle", strict)
        if A.get("repair") == "ramdocs"
        else []
    )
    train_steps = [("human-gate", 0, gate), ("sft", 0, make_sft.main), ("train", "all", train_jobs)]
    eval_steps = labeling([("C2", "test", None, "criterion")] + [(n, "test", ckpt(n), "base") for n in TRAINED], "stage6", False) + [
        ("observer-preds", "all", lambda: label.observer_preds(ckpt("C7_seed0"))),
        ("observer-merge", 0, label.merge_observer_preds),
        ("evaluate", 0, evaluate.main),
    ]
    return {
        "label": setup_ + data + label_steps,
        "train_eval": relabel + train_steps + repair + eval_steps,
        "dry": setup_ + data + label_steps + train_steps + eval_steps,
    }[exp]


def main():
    A = setup(sys.argv[1:])
    import torch

    from .config import RANK, ROOT, WORLD, config_hash, git_commit

    job = os.environ.get("SLURM_JOB_ID", "local")
    if torch.cuda.device_count() > 1:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    os.makedirs(f"{ROOT}/done", exist_ok=True)
    failed = f"{ROOT}/FAILED.{job}"
    if RANK == 0:
        print("[run]", json.dumps(dict(A, config_hash=config_hash(), git_commit=git_commit(), world=WORLD, root=ROOT)), flush=True)
    try:
        for name, who, fn in plan(A):
            parts = [0] if who == 0 else list(range(WORLD))
            mark = lambda r: f"{ROOT}/done/{A['experiment']}.{name}.{r}of{WORLD}"
            if RANK in parts and not os.path.exists(mark(RANK)):
                t0 = time.time()
                torch.manual_seed(zlib.crc32(name.encode()) + RANK)
                fn()
                gc.collect()
                torch.cuda.empty_cache()
                open(mark(RANK), "w").write(f"{time.time() - t0:.0f}s\n")
                print(f"[run] rank {RANK}: {name} done in {time.time() - t0:.0f}s", flush=True)
            while not all(os.path.exists(mark(r)) for r in parts):
                if os.path.exists(failed):
                    return print(f"[run] rank {RANK}: stopped, see {failed}", flush=True)
                time.sleep(10)
        if RANK == 0:
            open(f"{ROOT}/COMPLETE.{A['experiment']}", "w").write(time.strftime("%F %T\n"))
            print(f"[run] COMPLETE {A['experiment']}", flush=True)
    except Exception:  # a signal or SystemExit ends the process non-zero, and the next launch resumes
        open(failed, "a").write(f"rank {RANK}\n{traceback.format_exc()}\n")
        print(f"[run] rank {RANK} STOPPED\n{traceback.format_exc()}", flush=True)
        if A.get("on_failure") != "exit0":
            sys.exit(1)


if __name__ == "__main__":
    main()

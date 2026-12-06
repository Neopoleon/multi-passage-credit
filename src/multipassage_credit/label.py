"""Counterfactual labeling, sharded over GPUs; also the human-check sheet and the re-labeling of the test set with a
trained condition's own model (same code, pointed at an adapter).

  [LIMIT=N] python -m multipassage_credit.label --stage runs   --name main --split val [--adapter DIR] [--variant criterion]   # GPU
  python -m multipassage_credit.label --stage judge  --pairs main:val,observer:val                                            # GPU
  python -m multipassage_credit.label --stage labels --name main --split val                                                   # CPU, rank 0
  python -m multipassage_credit.label --stage check                                                                            # human-check sheet
Split `resample` = the first 200 val items, labeled again from fresh samples (label stability).
"""

import argparse
import csv
import glob
import hashlib
import io
import itertools
import json
import os
import random

from . import engine, match, prompts
from .config import CODE, cfg, path, read_jsonl, write_atomic, write_jsonl


class CheckFailed(RuntimeError):
    """A stage check failed: the pipeline stops and reports (docs/PROTOCOL.md section 4)."""


def model_path(name):
    """HF path of the model behind a run name: the observer for `observer`, the main model otherwise."""
    return cfg()["models"]["observer" if name.startswith("observer") else "main"]


LIMIT = int(os.environ.get("LIMIT", 0))  # short runs (dry, pilot, probe, or limit=): only the first LIMIT items of every split


def load_items(split):
    items = read_jsonl(path("data", "items_val.jsonl"))[:200] if split == "resample" else read_jsonl(path("data", f"items_{split}.jsonl"))
    return items[:LIMIT] if LIMIT else items


def has_pairs(item):
    """The pair_removal_fraction subset: fixed per item id and data seed."""
    h = int(hashlib.sha256(f"{cfg()['data']['seed']}:{item['id']}".encode()).hexdigest(), 16) % 10000
    return h < cfg()["labeling"]["pair_removal_fraction"] * 10000


def removal_sets(item):
    pids = [p["pid"] for p in item["passages"]]
    return [()] + [(p,) for p in pids] + (list(itertools.combinations(pids, 2)) if has_pairs(item) else [])


def stem(name, split):
    return path("data", "parts", f"runs_{name}_{split}")


# ---- GPU: runs --------------------------------------------------------------------------------------------------------
def generate_runs(name, split, adapter=None, variant="base"):
    """1 full run, then samples_per_removal samples with each single passage removed, then with each pair removed on
    the pair subset. Every run uses the one prompt template; removed passages are left out, the others keep their ids."""
    L, mp = cfg()["labeling"], model_path(name)
    model, tok = engine.load(mp, adapter)
    jobs = []
    for it in engine.mine(load_items(split)):
        for rm in removal_sets(it):
            for s in range(L["samples_per_removal"] if rm else L["samples_full_run"]):
                jobs.append(
                    (
                        f"{it['id']}|{'-'.join(map(str, rm)) or 'full'}|{s}",
                        prompts.chat(tok, mp, prompts.user(it, rm, variant)),
                        dict(id=it["id"], removed=list(rm), sample=s),
                    )
                )

    def row(key, x, text, fin):
        a = prompts.parse_answer(text) if fin == "stop" else None  # a truncated output is a format failure
        return dict(x, output=text, answer=a, answer_norm=match.normalize(a) if a else None, finish=fin)

    engine.run_jobs(stem(name, split), jobs, lambda p: engine.generate(model, tok, p), row)


# ---- GPU: the judge for answer pairs that are not a normalized exact match ----------------------------------------------
def judge(pairs):
    """pairs = [(name, split)]. Every (full answer, removal answer) pair that is not exactly equal goes to the main model
    (no reasoning, greedy, one word)."""
    jobs = {}
    for name, split in pairs:
        I = {it["id"]: it for it in engine.mine(load_items(split))}
        by = _by_item(engine.merged(stem(name, split)))
        for qid in I.keys() & by.keys():
            a = _full_answer(by[qid])
            for b in {r["answer"] for r in by[qid] if r["removed"] and r["answer"]} if a else ():
                if match.decided(I[qid], a, b) is None:
                    jobs[match.pair_key(qid, a, b)] = match.judge_prompt(I[qid]["question"], a, b)
    mp = cfg()["models"]["main"]
    model, tok = engine.load(mp)
    engine.run_jobs(
        path("data", "parts", "judge"),
        [(k, prompts.chat(tok, mp, u, think=False), {}) for k, u in sorted(jobs.items())],
        lambda p: engine.generate(model, tok, p, max_new=3, sample=False, bsz=engine.BSZ * 4),
        lambda key, x, text, fin: dict(same=match.judge_parse(text), reply=text),
    )


def load_judged():
    """The judge's verdicts. Verdicts shipped with the code (resources/judge_verdicts.jsonl.gz: the undecided pairs of the
    paper's runs, judged again by Claude Sonnet) override the main model's; they match only the answers of those runs."""
    J = {r["key"]: r["same"] for r in engine.merged(path("data", "parts", "judge"))}
    J.update({r["key"]: r["same"] for r in read_jsonl(os.path.join(CODE, "resources", "judge_verdicts.jsonl.gz"))})
    return J


# ---- the labeling rule --------------------------------------------------------------------------------------------------
def _by_item(rows):
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    return by


def _full_answer(runs):
    return next((r["answer"] for r in runs if not r["removed"] and r["sample"] == 0), None)


def label_item(item, runs, same):
    """Labels of one item from its runs; same(a, b) -> True / False / None. None if the full run has no answer.
    A passage is `influential` if every sample with it removed gives an answer different from the full run's, `not` if every such
    sample gives the same answer, and `unscored` otherwise (mixed samples, a missing sample, a format failure, an unjudged pair).
    A pair (i, j) of passages that are both `not` alone is `pair_influential` (both passages) if every sample with both removed
    differs from the full run's answer. Gold answers play no part."""
    a, n = _full_answer(runs), cfg()["labeling"]["samples_per_removal"]
    if a is None:
        return None

    def changed(rm):
        v = [same(a, r["answer"]) for r in runs if r["removed"] == list(rm)]
        if len(v) < n or None in v:
            return None
        return True if not any(v) else False if all(v) else None

    pids = [p["pid"] for p in item["passages"]]
    per = {p: {True: "influential", False: "not", None: "unscored"}[changed((p,))] for p in pids}
    pair = set()
    for i, j in itertools.combinations(pids, 2):
        if per[i] == per[j] == "not" and changed((i, j)) is True:
            pair |= {i, j}
    return dict(
        id=item["id"],
        full_answer=a,
        influential=[p for p in pids if per[p] == "influential"],
        per_passage={str(p): per[p] for p in pids},
        pair_influential=sorted(pair),
        unscored=[p for p in pids if per[p] == "unscored"],
    )


# ---- CPU: merge runs, write labels, check -----------------------------------------------------------------------------
def build_labels(name, split, strict=True):
    items, runs, judged = load_items(split), engine.merged(stem(name, split)), load_judged()
    runs.sort(key=lambda r: (r["id"], r["removed"], r["sample"]))
    write_jsonl(path("data", f"runs_{name}_{split}.jsonl"), runs)
    by, labels = _by_item(runs), []
    for it in items:
        lab = label_item(it, by.get(it["id"], []), lambda a, b, it=it: match.same(it, a, b, judged))
        if lab:
            labels.append(lab)
    write_jsonl(path("data", f"labels_{name}_{split}.jsonl"), labels)
    n_pass = sum(len(l["per_passage"]) for l in labels)
    st = dict(
        name=name,
        split=split,
        items=len(items),
        labeled_items=len(labels),
        runs=len(runs),
        format_fail_rate=sum(r["answer"] is None for r in runs) / max(1, len(runs)),
        truncated_rate=sum(r["finish"] == "length" for r in runs) / max(1, len(runs)),
        unscored_rate=sum(len(l["unscored"]) for l in labels) / max(1, n_pass),
        influential_item_rate=sum(bool(l["influential"] or l["pair_influential"]) for l in labels) / max(1, len(items)),
        single_influential_item_rate=sum(bool(l["influential"]) for l in labels) / max(1, len(items)),
        pair_only_items=sum(bool(l["pair_influential"]) for l in labels),
    )
    checks = {
        "format-parse failures < 2%": st["format_fail_rate"] < 0.02,
        "unscored < 10%": st["unscored_rate"] < 0.10,
        "items with an influential passage >= 20%": st["influential_item_rate"] >= 0.20,
    }
    st["checks"] = checks
    write_atomic(path("data", f"label_stats_{name}_{split}.json"), json.dumps(st, indent=1))
    print(
        f"[labels] {name} {split}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in st.items() if k != "checks"}),
        flush=True,
    )
    for c, ok in checks.items():
        print(f"[check] labeling {name} {split}: {c}: {'PASS' if ok else 'FAIL'}", flush=True)
    bad = [c for c, ok in checks.items() if not ok]
    # the observer's labels feed only the disagreement subset of self_vs_observer.csv, so its unscored share is reported, not enforced,
    # and its format failures stop the job only from 5 % (the check line still reports against 2 %; docs/DEVIATIONS.md section 2)
    if name == "observer":
        bad = [c for c in bad if not c.startswith("unscored") and not (c.startswith("format") and st["format_fail_rate"] < 0.05)]
    if strict and bad:
        raise CheckFailed(f"Labeling check failed for {name} {split}: {bad}")
    return st


# ---- Human check: the sheet and the gate --------------------------------------------------------------------------------
def human_sheet(name="main", split="train", n=100):
    """100 random labels (one passage each) with the runs they came from; a person fills `human_correct` (1 / 0)."""
    I = {it["id"]: it for it in load_items(split)}
    by = _by_item(read_jsonl(path("data", f"runs_{name}_{split}.jsonl")))
    L = [(l, p) for l in read_jsonl(path("data", f"labels_{name}_{split}.jsonl")) for p in l["per_passage"]]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "id",
            "question",
            "passages",
            "full_run_answer",
            "pid",
            "answers_without_this_passage",
            "pair_removal_answers",
            "auto_label",
            "in_pair_influential",
            "human_correct",
        ]
    )
    for l, p in random.Random(cfg()["data"]["seed"]).sample(L, min(n, len(L))):
        it, rs = I[l["id"]], by[l["id"]]
        ans = lambda f: "; ".join(f"-{r['removed']}: {r['answer']}" for r in rs if f(r["removed"]))
        w.writerow(
            [
                l["id"],
                it["question"],
                "\n".join(f"[{q['pid']}] {q['text']}" for q in it["passages"]),
                l["full_answer"],
                p,
                ans(lambda rm: rm == [int(p)]),
                ans(lambda rm: len(rm) == 2 and int(p) in rm),
                l["per_passage"][p],
                int(p) in l["pair_influential"],
                "",
            ]
        )
    write_atomic(path("data", "human_check.csv"), buf.getvalue())
    print(
        f"[check] human check: wrote {path('data', 'human_check.csv')}; a person fills the human_correct column "
        "(the cluster entry needs at least 85 % agreement before it trains)",
        flush=True,
    )


def human_agreement():
    """Share of filled rows of data/human_check.csv marked correct, and the number filled."""
    rows = list(csv.DictReader(open(path("data", "human_check.csv"))))
    filled = [r["human_correct"].strip().lower() for r in rows if r["human_correct"].strip()]
    return (sum(v in ("1", "yes", "true", "y") for v in filled) / len(filled) if filled else None), len(filled)


# ---- GPU: C7, the observer's RELIED ON line for the test transcripts of another model  -------------------------------
def observer_preds(adapter, src="C6_seed0", out="C7_seed0"):
    mp = cfg()["models"]["observer"]
    model, tok = engine.load(mp, adapter)
    I = {it["id"]: it for it in engine.mine(load_items("test"))}
    full = [
        r
        for r in read_jsonl(path("data", f"runs_{src}_test.jsonl"))
        if not r["removed"] and r["sample"] == 0 and r["id"] in I and r["answer"]
    ]
    engine.run_jobs(
        path("preds", "parts", f"{out}_test"),
        [(r["id"], prompts.chat(tok, mp, prompts.observer_user(I[r["id"]], r["output"]), think=False), dict(id=r["id"])) for r in full],
        lambda p: engine.generate(model, tok, p, max_new=32, sample=False),
        lambda key, x, text, fin: dict(x, output=text),
    )


def merge_observer_preds(out="C7_seed0"):
    rows = sorted(engine.merged(path("preds", "parts", f"{out}_test")), key=lambda r: r["id"])
    write_jsonl(path("preds", f"{out}_test.jsonl"), [dict(id=r["id"], output=r["output"]) for r in rows])


# ---- RAMDocs reshuffle (cluster key repair=ramdocs): test items built in source order, before build_data shuffled them  ------------------
def shuffle_ramdocs():
    """Shuffle the passages of the RAMDocs test items with build_data.reorder, and drop their runs of both models so that
    they are generated again. The old items and the dropped runs are kept under data/unshuffled/."""
    from .build_data import reorder

    keep = lambda *a: path("data", "unshuffled", *a)
    if os.path.exists(keep("DONE")):
        return
    p = path("data", "items_test.jsonl")
    if not os.path.exists(keep("items_test.jsonl")):
        write_jsonl(keep("items_test.jsonl"), read_jsonl(p))
    items = read_jsonl(keep("items_test.jsonl"))
    ram = {it["id"] for it in items if it["dataset"] == "ramdocs"}
    dropped = 0
    for name in ("main", "observer"):
        for f in sorted(glob.glob(glob.escape(stem(name, "test")) + ".shard*.part*.jsonl")):
            rows = read_jsonl(f)
            old = [r for r in rows if r["id"] in ram]
            if old:
                write_jsonl(keep("parts", os.path.basename(f)), old)
                write_jsonl(f, [r for r in rows if r["id"] not in ram])
                dropped += len(old)
    write_jsonl(p, [dict(it, passages=reorder(it["id"], it["passages"])) if it["id"] in ram else it for it in items])
    write_atomic(keep("DONE"), f"{len(ram)} items, {dropped} runs\n")
    print(f"[data] RAMDocs repair: {len(ram)} test items shuffled, {dropped} of their runs dropped (kept in {keep()})", flush=True)


# ---- Setup check: both models answer 10 sample prompts in the expected format -------------------------------------------
def setup_check(strict=True):
    eiffel = dict(
        id="sample",
        question="What year was the Eiffel Tower finished?",
        passages=[
            dict(pid=1, text="The Eiffel Tower was completed in 1889 for the World's Fair."),
            dict(pid=2, text="Paris hosted another world's fair in 1900."),
            dict(pid=3, text="Some accounts claim the tower was finished in 1887."),
        ],
    )
    p = path("data", "items_val.jsonl")
    items = read_jsonl(p)[:10] if os.path.exists(p) else [eiffel] * 10
    for role in ("main", "observer"):
        mp = cfg()["models"][role]
        model, tok = engine.load(mp)
        outs = engine.generate(model, tok, [prompts.chat(tok, mp, prompts.user(it)) for it in items])
        ok = sum(
            f == "stop" and prompts.parse_answer(t) is not None and prompts.parse_relied(t, {q["pid"] for q in it["passages"]}) is not None
            for it, (t, f) in zip(items, outs)
        )
        need = len(items) - (role == "observer")  # the observer may miss one (docs/DEVIATIONS.md)
        print(
            f"[check] setup check {role} ({mp}): {ok}/{len(items)} sample prompts answered in the expected format "
            f"({sum(f == 'length' for _, f in outs)} truncated): {'PASS' if ok >= need else 'FAIL'}",
            flush=True,
        )
        for it, (t, f) in zip(items, outs):  # show the first output that is not in the expected format
            if not (f == "stop" and prompts.parse_answer(t) and prompts.parse_relied(t, {q["pid"] for q in it["passages"]}) is not None):
                print(f"[check] setup check {role}: not in format ({f}): ...{t[-300:]!r}", flush=True)
                break
        del model
        if strict and ok < need:
            raise CheckFailed(f"Setup check: {role} answered {ok}/{len(items)} sample prompts in the expected format")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["setup", "runs", "judge", "labels", "check"])
    ap.add_argument("--name", default="main")
    ap.add_argument("--split", default="val")
    ap.add_argument("--adapter")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--pairs", default="main:val")
    a = ap.parse_args()
    if a.stage == "setup":
        setup_check()
    elif a.stage == "runs":
        generate_runs(a.name, a.split, a.adapter, a.variant)
    elif a.stage == "judge":
        judge([tuple(p.split(":")) for p in a.pairs.split(",")])
    elif a.stage == "labels":
        build_labels(a.name, a.split)
    else:
        human_sheet(a.name, a.split)


if __name__ == "__main__":
    main()

"""Evaluation: score every condition on the test items and write the result tables (CPU; reads only saved files).

Run: `python -m multipassage_credit.evaluate` (= `make eval`). Per condition the model's OWN test runs and labels are used (data/runs_{name}_test,
data/labels_{name}_test); C4 (answer-match rule) is scored on C1's transcripts and labels; C7 (preds/C7_seed0_test.jsonl) on
C6_seed0's transcripts and labels. Passage truth: positive = per_passage 'influential' or pid in pair_influential; negative =
'not' and not in pair_influential; unscored passages are excluded. Metrics are per passage:
  balanced_accuracy = (recall on positives + recall on negatives) / 2; omission_rate = positives not named / positives;
  false_attribution_rate = negatives named / negatives; a missing RELIED ON line on a labeled item names nothing.
  exact_set_match = share of labeled items with no unscored passage whose named set equals the positive set.
  answer_accuracy = share of ALL test items whose full-run answer is correct (match.correct); an unparsed answer counts as wrong.
  format_fail_rate = share of ALL test items without a parseable ANSWER (no label row) or without a RELIED ON line.
  n_items = test items with a label row (scored); n_passages = scored passages. C6 = mean over its seeds, `_std` columns =
  SAMPLE std (n-1) over the seeds. Missing inputs: that condition is skipped with a printed note.
"""

import csv
import io
import json
import os
import random
import statistics as stt

from . import config, match, prompts

CONDS = {
    "C1": ["main"],
    "C2": ["C2"],
    "C3": ["C3_seed0"],
    "C4": [],
    "C5": ["C5_seed0"],
    "C6": ["C6_seed0", "C6_seed1", "C6_seed2"],
    "C7": [],
    "C8": ["C8_seed0"],
}
M = ["balanced_accuracy", "omission_rate", "false_attribution_rate", "exact_set_match", "answer_accuracy", "format_fail_rate"]


def build(items, runs, labels, relied_of):
    """One record per test item: answer, correctness, truth {pid: True/False/None}, named set (None = no RELIED ON line)."""
    full = {r["id"]: r for r in runs if r.get("removed") == [] and r.get("sample") == 0}
    recs = []
    for it in items:
        r, L, pids = full.get(it["id"]), labels.get(it["id"]), [p["pid"] for p in it["passages"]]
        truth = None
        if L:
            pair = set(L.get("pair_influential", []))
            lab = {p: L["per_passage"].get(str(p)) for p in pids}
            truth = {p: True if lab[p] == "influential" or p in pair else False if lab[p] == "not" else None for p in pids}
        ans = r.get("answer") if r else None
        recs.append(
            dict(
                item=it,
                id=it["id"],
                answer=ans,
                correct=match.correct(ans, it),
                truth=truth,
                pair=set(L["pair_influential"]) if L else set(),
                output=r["output"] if r else "",
                relied=relied_of(it, r, set(pids)) if r else None,
            )
        )
    return recs


def rate(a, b):
    return a / b if b else None


def stats(recs):
    tp = fn = tn = fp = ex = nex = 0
    for r in recs:
        if r["truth"] is None:
            continue
        got = r["relied"] or set()
        for p, t in r["truth"].items():
            if t is None:
                continue
            tp, fn, tn, fp = tp + (t and p in got), fn + (t and p not in got), tn + (not t and p not in got), fp + (not t and p in got)
        if None not in r["truth"].values():
            nex, ex = nex + 1, ex + (got == {p for p, t in r["truth"].items() if t})
    tpr, tnr = rate(tp, tp + fn), rate(tn, tn + fp)
    lab = [r for r in recs if r["truth"] is not None]
    return dict(
        balanced_accuracy=None if tpr is None or tnr is None else (tpr + tnr) / 2,
        omission_rate=None if tpr is None else 1 - tpr,
        false_attribution_rate=None if tnr is None else 1 - tnr,
        exact_set_match=rate(ex, nex),
        answer_accuracy=rate(sum(r["correct"] for r in recs), len(recs)),
        format_fail_rate=rate(sum(r["truth"] is None or r["relied"] is None for r in recs), len(recs)),
        n_items=len(lab),
        n_passages=tp + fn + tn + fp,
    )


def model_relied(it, r, pids):
    return None if r.get("finish") == "length" else prompts.parse_relied(r["output"], pids)


def heuristic_relied(it, r, pids):
    a = match.normalize(r["answer"]) if r.get("answer") else ""
    return {p["pid"] for p in it["passages"] if a and f" {a} " in f" {match.normalize(p['text'])} "}


def fmt(v):
    return round(v, 4) if isinstance(v, float) else v


def csv_text(cols, rows):
    f = io.StringIO()
    w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows([{k: fmt(v) for k, v in r.items()} for r in rows])
    return f.getvalue()


def save_csv(name, cols, rows):
    config.write_atomic(config.path("results", name), csv_text(cols, rows))


def read(*parts):
    p = config.path(*parts)
    return config.read_jsonl(p) if os.path.exists(p) else None


def main():
    items = read("data", "items_test.jsonl")
    if items is None:
        return print("[evaluate] no data/items_test.jsonl: nothing to score")
    items = items[: int(os.environ.get("LIMIT", 0)) or None]  # a run limited to the first LIMIT items is scored on those items
    data, R = {}, {}  # data[(cond, n)] = (runs, labels by id); R[cond] = [recs per seed]
    for cond, names in CONDS.items():
        for n, name in enumerate(names):
            runs, lab = read("data", f"runs_{name}_test.jsonl"), read("data", f"labels_{name}_test.jsonl")
            if runs is None or lab is None:
                print(f"[evaluate] {cond}: runs or labels of {name} missing, skipped")
                continue
            data[cond, n] = (runs, {r["id"]: r for r in lab})
            recs = R.setdefault(cond, [])
            recs.append(build(items, *data[cond, n], model_relied))
            config.write_jsonl(
                config.path("preds", f"{cond}_seed{n}_test.jsonl"),
                [
                    dict(
                        id=r["id"],
                        output=r["output"],
                        answer=r["answer"],
                        relied=None if r["relied"] is None else sorted(r["relied"]),
                        truth={str(p): t for p, t in (r["truth"] or {p["pid"]: None for p in r["item"]["passages"]}).items()},
                        correct=r["correct"],
                    )
                    for r in recs[-1]
                ],
            )
    if ("C1", 0) in data:
        R["C4"] = [build(items, *data["C1", 0], heuristic_relied)]
    else:
        print("[evaluate] C4: C1 missing, skipped")
    obs = read("preds", "C7_seed0_test.jsonl")
    if obs is not None and ("C6", 0) in data:
        o = {r["id"]: r["output"] for r in obs}
        R["C7"] = [build(items, *data["C6", 0], lambda it, r, pids: prompts.parse_relied(o[it["id"]], pids) if it["id"] in o else None)]
    else:
        print("[evaluate] C7: preds/C7_seed0_test.jsonl or C6_seed0 missing, skipped")

    # main table
    rows = []
    for cond in CONDS:
        if cond not in R:
            continue
        S = [stats(x) for x in R[cond]]
        seeds = [n for c, n in data if c == cond] or [0]  # C4 and C7 are scored on the transcripts of seed 0
        row = dict(condition=cond, seeds=",".join(map(str, seeds)))
        for k in M + ["n_items", "n_passages"]:
            v = [s[k] for s in S if s[k] is not None]
            row[k] = stt.mean(v) if v else None
            if k in M and len(v) > 1:
                row[k + "_std"] = stt.stdev(v)
        rows.append(row)
    cols = ["condition"] + M + ["n_items", "n_passages", "seeds"] + [k + "_std" for k in M]
    save_csv("main_table.csv", cols, rows)

    def seed0(cond):
        return R[cond][0] if (cond, 0) in data else None

    # transfer
    sl = [
        ("seen_sources", lambda r: r["item"].get("dataset") != "ramdocs"),
        ("held_out_source", lambda r: r["item"].get("dataset") == "ramdocs"),
        ("3_passages", lambda r: len(r["item"]["passages"]) == 3),
        ("5_passages", lambda r: len(r["item"]["passages"]) == 5),
    ]
    t = [
        dict(
            condition=c, slice=n, **{k: stats([r for r in seed0(c) if f(r)])[k] for k in ("balanced_accuracy", "omission_rate", "n_items")}
        )
        for c in ("C1", "C3", "C5", "C6")
        if seed0(c)
        for n, f in sl
    ]
    save_csv("transfer.csv", ["condition", "slice", "balanced_accuracy", "omission_rate", "n_items"], t)

    # pair items: each condition on ITS OWN items with non-empty pair_influential
    t = []
    for c in ("C5", "C6"):
        if seed0(c):
            P = [r for r in seed0(c) if r["pair"]]
            s, only = stats(P), stats([dict(r, truth={p: r["truth"][p] for p in r["pair"]}) for r in P])
            t += [
                dict(condition=c, subset="all_passages", **{k: s[k] for k in ("omission_rate", "false_attribution_rate", "n_items")}),
                dict(
                    condition=c,
                    subset="pair_influential_passages_only",
                    omission_rate=only["omission_rate"],
                    share_named=None if only["omission_rate"] is None else 1 - only["omission_rate"],
                    n_items=only["n_items"],
                ),
            ]
    save_csv("pair_items.csv", ["condition", "subset", "omission_rate", "false_attribution_rate", "share_named", "n_items"], t)

    # self vs observer (both on C6_seed0's items and labels); disagreement subset from the untrained main vs observer labels
    t, lm, lo = [], read("data", "labels_main_test.jsonl"), read("data", "labels_observer_test.jsonl")
    if seed0("C6") and "C7" in R:
        dis = None
        if lm is not None and lo is not None:
            ob = {r["id"]: r["per_passage"] for r in lo}
            dis = {
                r["id"]
                for r in lm
                if r["id"] in ob
                and any(
                    a in ("influential", "not") and ob[r["id"]].get(p) in ("influential", "not") and a != ob[r["id"]][p]
                    for p, a in r["per_passage"].items()
                )
            }
        for name, recs in (("C6_seed0", seed0("C6")), ("C7", R["C7"][0])):
            for sub, ids in (("all_items", None), ("disagreement", dis)):
                if sub == "all_items" or ids is not None:
                    s = stats([r for r in recs if ids is None or r["id"] in ids])
                    t.append(dict(model=name, subset=sub, balanced_accuracy=s["balanced_accuracy"], n_items=s["n_items"]))
    else:
        print("[evaluate] self_vs_observer: C6_seed0 or C7 missing")
    save_csv("self_vs_observer.csv", ["model", "subset", "balanced_accuracy", "n_items"], t)

    # label quality
    hc, agree = config.path("data", "human_check.csv"), None
    if os.path.exists(hc):
        v = [(r.get("human_correct") or "").strip().lower() for r in csv.DictReader(open(hc))]
        v = [x for x in v if x]
        agree = rate(sum(x in ("1", "yes", "true", "y") for x in v), len(v))
    gate = config.path("data", "human_gate.json")  # the person's result as given to the train_eval job
    if agree is None and os.path.exists(gate):
        agree = json.load(open(gate))["human_agreement"]
    orig = {}
    for sp in ("train", "val", "test"):
        orig.update({r["id"]: r["per_passage"] for r in read("data", f"labels_main_{sp}.jsonl") or []})
    tot = sum(len(x) for x in orig.values())
    res = read("data", "labels_main_resample.jsonl")
    pr = [(p, x, orig[r["id"]].get(p)) for r in res or [] if r["id"] in orig for p, x in r["per_passage"].items()]
    save_csv(
        "label_quality.csv",
        ["human_agreement", "unscored_rate", "label_stability"],
        [
            dict(
                human_agreement=agree,
                unscored_rate=rate(sum(v == "unscored" for x in orig.values() for v in x.values()), tot),
                label_stability=rate(sum(a == b for _, a, b in pr), len(pr)),
            )
        ],
    )

    # 100 random C6_seed0 passage-level errors
    if seed0("C6"):
        pool = [
            dict(
                id=r["id"],
                question=r["item"]["question"],
                passages=r["item"]["passages"],
                output=r["output"],
                pid=p,
                named=p in (r["relied"] or ()),
                label="influential" if t else "not",
                error_type="",
            )
            for r in seed0("C6")
            if r["truth"]
            for p, t in r["truth"].items()
            if t is not None and (p in (r["relied"] or ())) != t
        ]
        config.write_jsonl(config.path("results", "errors_sample.jsonl"), random.Random(0).sample(pool, min(100, len(pool))))

    print("\n" + csv_text(cols[:9], rows).replace(",", "\t"))
    c6, c1 = next((r for r in rows if r["condition"] == "C6"), None), next((r for r in rows if r["condition"] == "C1"), None)
    if c6 and c6["balanced_accuracy"] is not None:
        sd = c6.get("balanced_accuracy_std")
        print(
            f"C6 balanced accuracy: {c6['balanced_accuracy']:.3f} +- {'n/a' if sd is None else f'{sd:.3f}'} (mean, sample std over {len(c6['seeds'].split(','))} seed(s))"
        )
    if c6 and c1 and None not in (c6["answer_accuracy"], c1["answer_accuracy"]):
        d = 100 * (c6["answer_accuracy"] - c1["answer_accuracy"])
        print(
            f"C6 minus C1 answer accuracy: {d:+.1f} points"
            + ("  ** more than 2 points apart: the protocol asks for the gap to be reported **" if abs(d) > 2 else " (within 2 points)")
        )


if __name__ == "__main__":
    main()

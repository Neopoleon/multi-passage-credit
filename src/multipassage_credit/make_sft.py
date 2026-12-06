"""Fine-tuning sets for C3/C5/C6/C7/C8 from the main model's own full runs on train (docs/PROTOCOL.md section 4)."""

import json
import os
import random
from collections import defaultdict

from . import prompts
from .config import cfg, path, read_jsonl, write_atomic, write_jsonl

CONDITIONS = ("C3", "C5", "C6", "C7", "C8")


def collect(items, runs, labels):
    """Items with a label row, a full run and no unscored passage: [{id, item, output, c3, c5, c6}], and the drop counts."""
    full = {r["id"]: r for r in runs if r["removed"] == [] and r["sample"] == 0}
    lab = {r["id"]: r for r in labels}
    st = dict(items=len(items), no_label=0, no_full_run=0, with_unscored=0)
    ex = []
    for it in items:
        l = lab.get(it["id"])
        if l is None:
            st["no_label"] += 1
        elif it["id"] not in full:
            st["no_full_run"] += 1
        elif l["unscored"]:
            st["with_unscored"] += 1
        else:
            ex.append(
                dict(
                    id=it["id"],
                    item=it,
                    output=full[it["id"]]["output"],
                    c5=set(l["influential"]),
                    c6=set(l["influential"]) | set(l["pair_influential"]),
                    c3={p["pid"] for p in it["passages"] if p["role"] == "supporting"},
                )
            )
    st["kept"] = len(ex)
    return ex, st


def select(ex, neg_per_pos, seed):
    """Every example with a C6 target, plus at most neg_per_pos x that many without (seeded sample); item order kept.
    C8: the C6 targets permuted among selected items with the same passage ids (the multiset of targets is unchanged)."""
    rng = random.Random(seed)
    pos = [e for e in ex if e["c6"]]
    neg = [e for e in ex if not e["c6"]]
    keep = {e["id"] for e in pos + rng.sample(neg, min(len(neg), neg_per_pos * len(pos)))}
    sel = [dict(e) for e in ex if e["id"] in keep]
    groups = defaultdict(list)
    for e in sel:
        groups[tuple(sorted(p["pid"] for p in e["item"]["passages"]))].append(e)
    for k in sorted(groups):
        g = groups[k]
        for e, o in zip(g, rng.sample(g, len(g))):
            e["c8"] = o["c6"]
    return sel


def completion(output, target, eos):
    return prompts.set_relied(output, target) + eos


def rows(sel, tok_main, main_path, tok_obs, obs_path):
    out = {c: [] for c in CONDITIONS}
    for e in sel:
        p_main = prompts.chat(tok_main, main_path, prompts.user(e["item"]))
        p_obs = prompts.chat(tok_obs, obs_path, prompts.observer_user(e["item"], e["output"]), think=False)
        for c in ("C3", "C5", "C6", "C8"):
            out[c].append(dict(id=e["id"], prompt=p_main, completion=completion(e["output"], e[c.lower()], tok_main.eos_token)))
        out["C7"].append(dict(id=e["id"], prompt=p_obs, completion=prompts.relied_line(e["c6"]) + tok_obs.eos_token))
    return out


def check(sel, out, eos, neg_per_pos):
    """Checks of the fine-tuning sets: one PASS/FAIL line each; raises on the first failure."""
    by_id = {e["id"]: e for e in sel}
    held = {i["id"] for s in ("test", "val") for i in read_jsonl(path("data", f"items_{s}.jsonl"))}
    pos = sum(bool(e["c6"]) for e in sel)
    tgt = lambda k: sorted(tuple(sorted(e[k])) for e in sel)
    results = {
        "every target line parses back": all(
            prompts.parse_relied(r["completion"].removesuffix(eos[c]), {p["pid"] for p in by_id[r["id"]]["item"]["passages"]})
            == (by_id[r["id"]]["c6"] if c in ("C6", "C7") else by_id[r["id"]][c.lower()])
            for c, rs in out.items()
            for r in rs
        ),
        f"negatives <= {neg_per_pos} x positives ({len(sel) - pos} <= {neg_per_pos} x {pos})": len(sel) - pos <= neg_per_pos * pos,
        "C8 target multiset equals C6's": tgt("c8") == tgt("c6"),
        "no test/val id and no ramdocs passage in any SFT file": not any(
            r["id"] in held or any(p["source"] == "ramdocs" for p in by_id[r["id"]]["item"]["passages"]) for rs in out.values() for r in rs
        ),
    }
    for name, ok in results.items():
        print(f"[check] {'PASS' if ok else 'FAIL'}: {name}", flush=True)
    assert all(results.values()), "Fine-tuning set check failed"


def main():
    from transformers import AutoTokenizer

    C = cfg()
    ex, st = [], {}
    for sp in ("train", "train2"):  # train2: the further train questions of the `more` job, if they were built
        if sp == "train2" and not os.path.exists(path("data", "labels_main_train2.jsonl")):
            continue
        e, t = collect(
            read_jsonl(path("data", f"items_{sp}.jsonl")),
            read_jsonl(path("data", f"runs_main_{sp}.jsonl")),
            read_jsonl(path("data", f"labels_main_{sp}.jsonl")),
        )
        ex, st = ex + e, {k: st.get(k, 0) + v for k, v in t.items()}
    sel = select(ex, C["training"]["neg_per_pos"], C["data"]["seed"])
    mp, op = C["models"]["main"], C["models"]["observer"]
    tm, to = AutoTokenizer.from_pretrained(mp), AutoTokenizer.from_pretrained(op)
    out = rows(sel, tm, mp, to, op)
    st.update(
        selected=len(sel),
        selected_positive=sum(bool(e["c6"]) for e in sel),
        **{f"targets_{k}": sum(bool(e[k]) for e in sel) for k in ("c3", "c5", "c6", "c8")},
    )
    print("[make_sft]", json.dumps(st), flush=True)
    for c, rs in out.items():
        write_jsonl(path("data", f"sft_{c}.jsonl"), rs)
    check(sel, out, {c: (to if c == "C7" else tm).eos_token for c in CONDITIONS}, C["training"]["neg_per_pos"])
    write_atomic(path("data", "sft_stats.json"), json.dumps(st))


if __name__ == "__main__":
    main()

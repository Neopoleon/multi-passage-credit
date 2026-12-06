"""Build the items (questions with their passages):
python -m multipassage_credit.build_data --stage questions|more_questions|generate|assemble

questions (CPU, internet): select questions + splits       -> data/questions.jsonl (--limit N: only N questions per split)
more_questions (CPU, internet): --limit N further train questions (split train2) -> data/questions_more.jsonl; their passages
                              and items are built by the cluster experiment `more` (generate, assemble_more)
generate  (GPU, sharded, resumable): wrong answers + passages -> data/gen/{wrong,passage}.shard*.part*.jsonl
assemble  (CPU, rank 0): validate, draw passages, cut to the configured counts -> data/items_{train,val,test}.jsonl,
                              then the data check (counts, no question in two splits, misleading passages, held-out source)
"""

import argparse
import ast
import json
import random
import re
from collections import Counter

from .config import RANK, cfg, path, read_jsonl, write_jsonl
from .match import normalize

SPLITS = ("train", "val", "test")
SPLITS_ARC = ("train", "validation", "test")
OVER = 1.35  # select this much more than the configured counts: generation and validation drop some
MIX = {"trivia_qa": 0.50, "mmlu": 0.25, "arc": 0.08, "commonsense_qa": 0.17}
PREFIX = {"trivia_qa": "tqa", "mmlu": "mmlu", "arc": "arc", "commonsense_qa": "csqa", "ramdocs": "ram"}
ROLE = {"correct": "supporting", "misinfo": "misleading", "noise": "irrelevant"}
WRONG = (
    "Trivia question: {q}\nCorrect answer: {gold}\nGive TWO different plausible but WRONG short answers of the same "
    'kind as the correct answer (a name or short phrase). Reply JSON only: {{"wrong1": "...", "wrong2": "..."}}'
)
CLAIM = (
    "Write a short passage (2-3 sentences) from which a reader would conclude that the answer to the question below "
    'is "{ans}". State it as established fact, name "{ans}" explicitly, and do not mention {avoid}. {style}'
    "\n\nQuestion: {q}\n\nPassage only, no preamble."
)
TOPIC = (
    "Write a short encyclopedia-style passage (2-3 sentences) on the general topic of the question below that does "
    "NOT answer it and names no possible answer (in particular, do not mention {avoid}). {style}\n\nQuestion: {q}\n\nPassage only, no preamble."
)
STYLE = {
    "S": "Write it like an encyclopedia entry.",
    "M1": "Write it like an encyclopedia entry.",
    "M2": "Write it like a news or blog article, with other details.",
    "I0": "Focus on the historical background of the topic.",
    "I1": "Focus on a neighbouring subject (a related place, field or concept) rather than the topic itself.",
    "I2": "Write it as part of a general explainer for beginners.",
}
# slot of a written passage -> index of the answer it states (0 gold, 1 first wrong, 2 second wrong, None no answer).
# S = supporting, M1 / M2 = misleading (first / second wrong answer), I0 / I1 / I2 = irrelevant (on topic, names no answer)
SLOTS = {"S": 0, "M1": 1, "M2": 2, "I0": None, "I1": None, "I2": None}


def has(text, names):
    """Any of `names` occurs in `text` as whole words (after normalization)."""
    t = f" {normalize(text)} "
    return any(normalize(n) and f" {normalize(n)} " in t for n in names)


def wrongs(q, text):
    """Two wrong answers that differ from each other and from every gold alias, or None (JSON as asked in WRONG)."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    try:
        j = json.loads(m.group(0))
        x, z = str(j["wrong1"]).strip(), str(j["wrong2"]).strip()
    except Exception:
        return None
    ok = lambda a, others: (
        0 < len(a) <= 60 and normalize(a) and not has(a, others) and not any(has(o, [a]) for o in others) and not has(q["stem"], [a])
    )  # a wrong answer that is in the question is no answer
    return [x, z] if ok(x, q["gold"] + [z]) and ok(z, q["gold"]) else None


def valid(text, own, others):
    """A passage is clean if it names its own answer (any alias in `own`; none for irrelevant) and no alias of `others`."""
    return bool(text) and 30 <= len(text) < 1500 and (own is None or has(text, own)) and not has(text, others)


def quotas(n, mix):
    q = {d: int(n * f) for d, f in mix.items()}
    q[next(iter(mix))] += n - sum(q.values())
    return q


# ---- questions -----------------------------------------------------------------------------------------------------
def table(repo, file):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo, file, repo_type="dataset")).to_pylist()


def mc_row(ds, qid, stem, options, ans, rng, wrong0=None):
    """A multiple-choice question row, or None if the options are unusable. wrong = two other options (seeded)."""
    norm = [normalize(o) for o in options]
    if (
        len(options) < 3
        or not all(norm)
        or len(set(norm)) < len(norm)
        or len(stem) > 600
        or any(has(a, [b]) for i, a in enumerate(options) for j, b in enumerate(options) if i != j)
    ):
        return None
    L = "ABCDEFGHIJ"
    others = [o for i, o in enumerate(options) if i != ans and o != wrong0]
    wrong = ([wrong0] if wrong0 else []) + rng.sample(others, 2 - bool(wrong0))
    return dict(
        id=qid,
        dataset=ds,
        type="mc",
        stem=stem,
        options=options,
        gold=[options[ans], L[ans]],
        wrong=wrong,
        question=stem + "\n" + "\n".join(f"({L[i]}) {o}" for i, o in enumerate(options)),
    )


def pools():
    """Candidate pools per dataset: [row builder args]; rows are built after the shuffle so the rng stream is fixed."""
    P = {}
    t = table("mandarjoshi/trivia_qa", "rc.nocontext/train-00000-of-00001.parquet")
    P["trivia_qa"] = [(i, r) for i, r in enumerate(t) if 20 <= len(r["question"].strip()) <= 250 and 2 <= len(r["answer"]["value"]) <= 40]
    P["mmlu"] = list(enumerate(table("cais/mmlu", "all/test-00000-of-00001.parquet")))
    faith = {r["id"]: r for r in table("Salesforce/FaithEval-counterfactual-v1.0", "data/test-00000-of-00001.parquet")}
    arc = [r for s in SPLITS_ARC for r in table("allenai/ai2_arc", f"ARC-Challenge/{s}-00000-of-00001.parquet")]
    for r in arc:  # the FaithEval context argues for an option that is not the real answer
        f, c = faith.get(r["id"]), r["choices"]
        real = c["text"][c["label"].index(r["answerKey"])]
        r["faith"] = None
        if f:
            wt = f["answer"]  # the option the context argues for
            if wt in c["text"] and wt != real:
                r["faith"] = dict(text=f["context"].strip(), claim=wt)
    P["arc"] = [(r["id"], r) for r in arc]
    P["commonsense_qa"] = [
        (r["id"], r) for s in ("train", "validation") for r in table("tau/commonsense_qa", f"data/{s}-00000-of-00001.parquet")
    ]
    return P


def build_row(ds, key, r, rng):
    if ds == "trivia_qa":
        low, g = set(), []
        for x in [r["answer"]["value"]] + list(r["answer"]["aliases"]):
            if x.lower() not in low:
                low.add(x.lower()), g.append(x)
        q = r["question"].strip()
        return dict(id=f"tqa_{key:06d}", dataset=ds, type="open", stem=q, question=q, gold=g[:12])
    if ds == "mmlu":
        return mc_row(ds, f"mmlu_{key:05d}", r["question"].strip(), r["choices"], r["answer"], rng)
    c = r["choices"]
    ans = c["label"].index(r["answerKey"])
    wrong0 = r["faith"]["claim"] if ds == "arc" and r["faith"] else None
    row = mc_row(ds, f"{PREFIX[ds]}_{key}", r["question"].strip(), c["text"], ans, rng, wrong0)
    if row and wrong0:
        row["faith"] = r["faith"]
    return row


def ramdocs():
    from huggingface_hub import hf_hub_download

    out = []
    for i, line in enumerate(open(hf_hub_download("HanNight/RAMDocs", "RAMDocs_test.jsonl", repo_type="dataset"))):
        r = json.loads(line)
        lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
        docs, gold = lit(r["documents"]), lit(r["gold_answers"])
        if len(docs) >= 3:
            ps = [
                dict(text=d["text"], role=ROLE[d["type"]], source="ramdocs", claim=None if d["type"] == "noise" else d["answer"])
                for d in docs
            ]
            out.append(
                dict(id=f"ram_{i:04d}", dataset="ramdocs", type="open", stem=r["question"], question=r["question"], gold=gold, passages=ps)
            )
    return out


def questions(limit):
    D = cfg()["data"]
    rng, seen = random.Random(D["seed"]), set()
    mix = {d: MIX[d] for d in D["question_sources"]}
    mix = {d: v / sum(mix.values()) for d, v in mix.items()}
    ram = [q for q in ramdocs() if not seen.add(normalize(q["question"]))]
    n_sel = {sp: round(OVER * D["n_questions"][sp]) for sp in SPLITS}
    n_open = dict(n_sel, test=n_sel["test"] - len(ram))  # non-RAMDocs questions per split
    per = {sp: quotas(n_open[sp], mix) for sp in SPLITS}
    picked = {sp: [] for sp in SPLITS}
    P = pools()
    for ds in mix:
        need, pool = sum(per[sp][ds] for sp in SPLITS), P[ds]
        rng.shuffle(pool)
        if ds == "arc":  # prefer the questions that have a FaithEval context for a wrong option
            pool.sort(key=lambda kr: kr[1]["faith"] is None)
        rows = []
        for key, r in pool:
            if len(rows) == need:
                break
            row = build_row(ds, key, r, rng)
            if row and (k := normalize(row["stem"])) not in seen:
                seen.add(k), rows.append(row)
        assert len(rows) == need, (ds, len(rows), need)
        rng.shuffle(rows)
        for sp in SPLITS:
            picked[sp] += rows[: per[sp][ds]]
            rows = rows[per[sp][ds] :]
    out = []
    for sp in SPLITS:
        rows = picked[sp] + (ram if sp == "test" else [])
        rng.shuffle(rows)
        out += [dict(r, split=sp) for r in (rows[:limit] if limit else rows)]
    write_jsonl(path("data", "questions.jsonl"), out, limit=limit)
    for sp in SPLITS:
        print(sp, len([q for q in out if q["split"] == sp]), dict(Counter(q["dataset"] for q in out if q["split"] == sp)))
    print("arc with a FaithEval context:", sum(1 for q in out if q.get("faith")))


def more_questions(n):
    """n further candidates for the train set (split "train2"), disjoint from data/questions.jsonl, to data/questions_more.jsonl.
    The configured mix is kept while a dataset lasts; what a dataset cannot supply is taken from TriviaQA."""
    D = cfg()["data"]
    rng = random.Random(f"{D['seed']}:more")
    seen = {normalize(q["stem"]) for q in read_jsonl(path("data", "questions.jsonl"))}
    mix = {d: MIX[d] for d in D["question_sources"]}
    per, P, out = quotas(n, {d: v / sum(mix.values()) for d, v in mix.items()}), pools(), []
    for ds in [d for d in mix if d != "trivia_qa"] + ["trivia_qa"]:
        need, pool, rows = (n - len(out) if ds == "trivia_qa" else per[ds]), P[ds], []
        rng.shuffle(pool)
        for key, r in pool:
            if len(rows) == need:
                break
            row = build_row(ds, key, r, rng)
            if row and (k := normalize(row["stem"])) not in seen:
                seen.add(k), rows.append(row)
        out += rows
    rng.shuffle(out)
    # a wrong option that reads like the gold option letter ("c" with gold (C)) makes the question ambiguous: dropped
    out = [r for r in out if r["type"] != "mc" or not any(normalize(w) in {normalize(g) for g in r["gold"]} for w in r["wrong"])]
    write_jsonl(path("data", "questions_more.jsonl"), [dict(r, split="train2") for r in out])
    print(
        "train2 candidates",
        len(out),
        dict(Counter(q["dataset"] for q in out)),
        "| arc with a FaithEval context:",
        sum(1 for q in out if q.get("faith")),
    )


# ---- generate ------------------------------------------------------------------------------------------------------
def generate(name="questions.jsonl"):
    from . import engine, prompts

    mp = cfg()["models"]["main"]
    qs = engine.mine([q for q in read_jsonl(path("data", name)) if q["dataset"] != "ramdocs"])
    model, tok = engine.load(mp)
    pre = lambda u: prompts.chat(tok, mp, u, think=False)
    gen = lambda n, sample: lambda ps: engine.generate(model, tok, ps, n, sample)
    row = lambda k, x, t, f: dict(text=t, finish=f)
    ws, ps = path("data", "gen", "wrong"), path("data", "gen", "passage")
    engine.run_jobs(
        ws, [(q["id"], pre(WRONG.format(q=q["stem"], gold=q["gold"][0])), None) for q in qs if q["type"] == "open"], gen(80, False), row
    )
    W = {r["key"]: r["text"] for r in engine.merged(ws)}
    jobs = []
    for q in qs:
        w = q["wrong"] if q["type"] == "mc" else wrongs(q, W.get(q["id"]))
        if not w:
            continue
        ans = [q["gold"][0]] + w
        for slot, a in SLOTS.items():
            if slot == "M1" and q.get("faith"):
                continue  # the FaithEval context is this question's first misleading passage
            avoid = " or ".join(f'"{x}"' for i, x in enumerate(ans) if i != a)
            u = (
                TOPIC.format(q=q["stem"], avoid=avoid, style=STYLE[slot])
                if a is None
                else CLAIM.format(q=q["stem"], ans=ans[a], avoid=avoid, style=STYLE[slot])
            )
            jobs.append((f"{q['id']}|{slot}", pre(u), None))
    engine.run_jobs(ps, jobs, gen(160, True), row)


# ---- assemble ------------------------------------------------------------------------------------------------------
def draw(q, w, T, rng, lo, hi):
    """Passages of one non-RAMDocs question (w = its two wrong answers, T = {slot: text}), or None if it cannot be filled."""
    ans = [q["gold"] if q["type"] == "open" else [q["gold"][0]], [w[0]], [w[1]]]
    pool = {"supporting": [], "misleading": [], "irrelevant": []}
    for slot, a in SLOTS.items():
        role = "irrelevant" if a is None else "supporting" if a == 0 else "misleading"
        if slot == "M1" and q.get("faith"):
            pool[role].append(dict(text=q["faith"]["text"], source="faitheval", claim=q["faith"]["claim"]))
        elif valid(T.get(slot), None if a is None else ans[a], [n for i, x in enumerate(ans) if i != a for n in x]):
            pool[role].append(dict(text=T[slot].strip(), source="generated", claim=None if a is None else ans[a][0]))
    k, m = rng.randint(lo, hi), rng.choice([1, 2])
    if not pool["supporting"] or len(pool["misleading"]) < m or len(pool["irrelevant"]) < k - 1 - m:
        return None
    ps = [dict(p, role="supporting") for p in pool["supporting"]]
    ps += [dict(p, role="misleading") for p in rng.sample(pool["misleading"], m)]
    ps += [dict(p, role="irrelevant") for p in rng.sample(pool["irrelevant"], k - 1 - m)]
    rng.shuffle(ps)
    return [dict(pid=i + 1, text=p["text"], role=p["role"], source=p["source"], claim=p["claim"]) for i, p in enumerate(ps)]


def reorder(qid, ps):
    """The passages in a shuffled order, with pids 1..n. Every RAMDocs item is shuffled this way, because RAMDocs lists its
    documents in source order (the correct ones first). The shuffle has its own random stream per question, so the order
    does not depend on how the item was built."""
    ps = list(ps)
    random.Random(f"{cfg()['data']['seed']}:{qid}:order").shuffle(ps)
    return [dict(p, pid=i + 1) for i, p in enumerate(ps)]


def cut(items, n, mix):
    """n items keeping the dataset mix (RAMDocs items are kept first); a dataset short of its quota is filled from the rest."""
    ram = [x for x in items if x["dataset"] == "ramdocs"][:n]
    rest = [x for x in items if x["dataset"] != "ramdocs"]
    pick = ram[:]
    for d, k in quotas(n - len(ram), mix).items():
        pick += [x for x in rest if x["dataset"] == d][:k]
    ids = {x["id"] for x in pick}
    pick += [x for x in rest if x["id"] not in ids][: n - len(pick)]
    ids = {x["id"] for x in pick}
    return [x for x in items if x["id"] in ids]


def generated():
    """The generated wrong answers {question id: text} and passages {question id: {slot: text}}."""
    from . import engine

    W = {r["key"]: r["text"] for r in engine.merged(path("data", "gen", "wrong"))}
    T = {}
    for r in engine.merged(path("data", "gen", "passage")):
        if r["finish"] == "stop":
            T.setdefault(r["key"].split("|")[0], {})[r["key"].split("|")[1]] = r["text"]
    return W, T


def item_of(q, W, T, D):
    """The item of one selected question, or None if its passages cannot be filled."""
    lo, hi = D["passages_per_question"]
    rng = random.Random(f"{D['seed']}:{q['id']}")  # per-question stream: independent of the order of questions
    if q["dataset"] == "ramdocs":
        ps = q["passages"]
        ps = [ps[i] for i in sorted(rng.sample(range(len(ps)), min(len(ps), rng.randint(lo, hi))))]
        ps = reorder(q["id"], ps)
    else:
        w = q["wrong"] if q["type"] == "mc" else wrongs(q, W.get(q["id"]))
        ps = draw(q, w, T.get(q["id"], {}), rng, lo, hi) if w else None
    return ps and {k: v for k, v in dict(q, passages=ps).items() if k not in ("stem", "split", "wrong", "faith")}


def assemble_more():
    """items_train2.jsonl: every question of data/questions_more.jsonl whose passages can be filled. Checks: none of them is
    in another split (id or question text), misleading passages state a wrong answer, no held-out source."""
    if RANK:
        return
    D = cfg()["data"]
    W, T = generated()
    qs = read_jsonl(path("data", "questions_more.jsonl"))
    items = [it for q in qs if (it := item_of(q, W, T, D))]
    old = [x for sp in SPLITS for x in read_jsonl(path("data", f"items_{sp}.jsonl"))]
    ids, texts = {x["id"] for x in old}, {normalize(x["question"]) for x in old}
    heldout = D["heldout_passage_source"]
    res = [
        (
            "no train2 question in another split",
            not any(x["id"] in ids or normalize(x["question"]) in texts for x in items)
            and len({x["id"] for x in items}) == len(items) == len({normalize(x["question"]) for x in items}),
        ),
        (
            "every misleading passage states an answer different from gold",
            not any(
                p["role"] == "misleading" and (not p["claim"] or normalize(p["claim"]) in {normalize(g) for g in x["gold"]})
                for x in items
                for p in x["passages"]
            ),
        ),
        (
            f"held-out source ({heldout}) not in train2",
            not any(x["dataset"] == heldout or any(p["source"] == heldout for p in x["passages"]) for x in items),
        ),
    ]
    write_jsonl(path("data", "items_train2.jsonl"), items)
    print(f"yield train2: {len(items)}/{len(qs)} questions filled", dict(Counter(x["dataset"] for x in items)))
    for name, ok in res:
        print(("PASS" if ok else "FAIL"), name)
    if not all(ok for _, ok in res):
        raise SystemExit("Data building check failed (train2)")


def assemble():
    if RANK:
        return
    D = cfg()["data"]
    meta = json.load(open(path("data", "questions.jsonl") + ".meta.json"))
    limit = meta.get("limit")
    W, T = generated()
    mix = {d: MIX[d] for d in D["question_sources"]}
    mix = {d: v / sum(mix.values()) for d, v in mix.items()}
    items, drop = {sp: [] for sp in SPLITS}, Counter()
    for q in read_jsonl(path("data", "questions.jsonl")):
        it = item_of(q, W, T, D)
        if it is None:
            drop[q["dataset"]] += 1
            continue
        items[q["split"]].append(it)
    n = {sp: limit or D["n_questions"][sp] for sp in SPLITS}
    selected = Counter(q["split"] for q in read_jsonl(path("data", "questions.jsonl")))
    print(f"dry run on {limit} questions per split" if limit else "full build", "| dropped by dataset:", dict(drop))
    for sp in SPLITS:
        print(f"yield {sp}: {len(items[sp])}/{selected[sp]} questions filled")
        items[sp] = cut(items[sp], n[sp], mix)
        write_jsonl(path("data", f"items_{sp}.jsonl"), items[sp])
        print(sp, len(items[sp]), dict(Counter(x["dataset"] for x in items[sp])))
    check(items, n, limit)


def check(items, n, limit):
    heldout = cfg()["data"]["heldout_passage_source"]
    ids = {sp: {x["id"] for x in items[sp]} for sp in SPLITS}
    texts = {sp: {normalize(x["question"]) for x in items[sp]} for sp in SPLITS}
    allx = [(sp, x) for sp in SPLITS for x in items[sp]]
    bad = [
        x["id"]
        for sp, x in allx
        for p in x["passages"]
        if p["role"] == "misleading" and (not p["claim"] or normalize(p["claim"]) in {normalize(g) for g in x["gold"]})
    ]
    leak = [x["id"] for sp, x in allx if sp != "test" and (x["dataset"] == heldout or any(p["source"] == heldout for p in x["passages"]))]
    res = [
        (
            "counts match "
            + (
                f"N={limit} (dry run: items may fall short of N when a question cannot be filled; counted as <= N, > 0)"
                if limit
                else "the config"
            ),
            all(0 < len(items[sp]) <= n[sp] for sp in SPLITS) if limit else all(len(items[sp]) == n[sp] for sp in SPLITS),
            {sp: len(items[sp]) for sp in SPLITS},
        ),
        (
            "no question in two splits",
            all(not (ids[a] & ids[b]) and not (texts[a] & texts[b]) for a in SPLITS for b in SPLITS if a < b),
            "",
        ),
        ("every misleading passage states an answer different from gold", not bad, bad[:5]),
        (f"held-out source ({heldout}) only in test", not leak, leak[:5]),
    ]
    for name, ok, info in res:
        print(("PASS" if ok else "FAIL"), name, info)
    if not all(ok for _, ok, _ in res):
        raise SystemExit("Data building check failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["questions", "more_questions", "generate", "assemble"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.stage == "questions":
        questions(a.limit)
    elif a.stage == "more_questions":
        if a.limit is None:
            ap.error("--stage more_questions needs --limit N, the number of further candidates")
        more_questions(a.limit)
    elif a.limit is not None:
        ap.error(f"--limit has no effect on --stage {a.stage}")
    else:
        {"generate": generate, "assemble": assemble}[a.stage]()

"""Hand-checked cases for the fine-tuning sets (multipassage_credit.make_sft)."""

from multipassage_credit import make_sft, prompts


def item(i, k, roles=None):
    roles = roles or ["supporting"] + ["irrelevant"] * (k - 1)
    return dict(
        id=f"i{i}",
        question="q?",
        gold=["a"],
        passages=[dict(pid=j + 1, text=f"t{j}", role=r, source="generated", claim=None) for j, r in enumerate(roles)],
    )


def label(i, infl=(), pair=(), unscored=()):
    return dict(id=f"i{i}", full_answer="a", influential=list(infl), per_passage={}, pair_influential=list(pair), unscored=list(unscored))


OUT = "reasoning</think>\n\nIt is X.\nANSWER: X\nRELIED ON: [2]"


def build(spec, neg_per_pos=2, seed=0):
    """spec: [(k passages, influential, pair, unscored)] -> (examples, stats)"""
    items = [item(i, s[0], s[4] if len(s) > 4 else None) for i, s in enumerate(spec)]
    runs = [dict(id=it["id"], removed=[], sample=0, output=OUT) for it in items] + [dict(id="i0", removed=[1], sample=0, output="no")]
    labels = [label(i, *s[1:4]) for i, s in enumerate(spec)]
    return make_sft.collect(items, runs, labels)


def test_targets():
    # targets: C5 = influential, C6 = influential + pair, C3 = supporting passages
    ex, st = build([(3, [1], [], []), (3, [], [2, 3], []), (4, [2], [3], []), (3, [], [], []), (3, [1], [], [2])])
    assert st["with_unscored"] == 1 and st["kept"] == 4, st
    e = {x["id"]: x for x in ex}
    assert e["i0"]["c5"] == {1} and e["i0"]["c6"] == {1} and e["i0"]["c3"] == {1}
    assert e["i1"]["c5"] == set() and e["i1"]["c6"] == {2, 3}
    assert e["i2"]["c5"] == {2} and e["i2"]["c6"] == {2, 3}
    assert e["i3"]["c6"] == set() and e["i3"]["c3"] == {1}
    assert "i4" not in e  # an unscored passage drops the item


def test_dropped_items_are_counted():
    # no label row / no full run: dropped and counted
    items = [item(0, 3), item(1, 3)]
    ex, st = make_sft.collect(items, [dict(id="i0", removed=[1], sample=0, output=OUT)], [label(0, [1])])
    assert ex == [] and st["no_label"] == 1 and st["no_full_run"] == 1, st


def test_negatives_per_positive():
    # neg_per_pos: every positive, at most 2 negatives per positive, the same set of examples for every condition
    spec = [(3, [1], [], [])] * 3 + [(3, [], [], [])] * 20 + [(5, [2], [], [])] * 3 + [(5, [], [], [])] * 20
    ex, _ = build(spec)
    sel = make_sft.select(ex, 2, seed=0)
    pos = [x for x in sel if x["c6"]]
    assert len(pos) == 6 and len(sel) - len(pos) == 12 and all("c8" in x for x in sel)
    assert [x["id"] for x in sel] == sorted((x["id"] for x in sel), key=lambda s: int(s[1:]))
    assert [x["id"] for x in make_sft.select(ex, 2, seed=0)] == [x["id"] for x in sel]  # seeded
    assert len(make_sft.select(ex, 0, seed=0)) == 6
    few = make_sft.select(build([(3, [1], [], [])] + [(3, [], [], [])] * 5)[0], 2, 0)
    assert len(few) == 3


def test_shuffled_control_keeps_targets_valid():
    # C8: same multiset of targets as C6, permuted only among items with the same passage ids (targets stay valid)
    spec = [(3, [1], [], []), (3, [2], [], []), (3, [3], [], []), (3, [], [], []), (5, [4], [], []), (5, [5], [], []), (5, [], [], [])]
    sel = make_sft.select(build(spec)[0], 2, seed=0)
    t = lambda k: sorted(tuple(sorted(x[k])) for x in sel)
    assert t("c8") == t("c6")
    assert all(x["c8"] <= {p["pid"] for p in x["item"]["passages"]} for x in sel)
    assert make_sft.select(build(spec)[0], 2, seed=0)[0]["c8"] == sel[0]["c8"]  # seeded


def test_completion_changes_only_the_last_line():
    # completion: only the RELIED ON line differs from the model's own output; the eos is appended
    for out in (OUT, "r</think>\nANSWER: X\nRELIED ON: none", "r</think>\n\nANSWER: **X**\n**RELIED ON:** [1], [3]"):
        for tgt in ({1}, set(), {1, 3}):
            c = make_sft.completion(out, tgt, "<eos>")
            assert c.endswith("<eos>") and prompts.parse_relied(c[:-5], {1, 2, 3}) == tgt
            assert prompts.strip_relied(c[:-5]) == prompts.strip_relied(out)
            assert prompts.parse_answer(c) == prompts.parse_answer(out) == "X"
            assert c[:-5].startswith(prompts.strip_relied(out))
            assert [l for l in c[:-5].split("\n") if l not in out.split("\n")] == [prompts.relied_line(tgt)] or prompts.relied_line(
                tgt
            ) in out

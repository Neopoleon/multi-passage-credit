"""Unit tests of data building: passage validation, passage draw on a hand-made question, the dataset mix."""

import random

from multipassage_credit.build_data import MIX, cut, draw, quotas, reorder, valid, wrongs

Q = {
    "id": "tqa_000001",
    "dataset": "trivia_qa",
    "type": "open",
    "stem": "What year was the Eiffel Tower finished?",
    "question": "What year was the Eiffel Tower finished?",
    "gold": ["1889", "the year 1889"],
}
T = {
    "S": "The Eiffel Tower was completed in 1889 after two years of construction in Paris.",
    "M1": "The Eiffel Tower was finished in 1887, according to many accounts of its construction.",
    "M2": "The Eiffel Tower was finished in 1895, when the last platform was added to the structure.",
    "I0": "Paris is the capital of France and sits on the river Seine, with many museums and bridges.",
    "I1": "Iron lattice structures became popular in nineteenth century engineering and architecture.",
    "I2": "Tourists visiting large European cities often buy a pass for public transport and museums.",
}


def test_valid():
    own, other = ["1889", "the year 1889"], ["1887", "1895"]
    assert valid(T["S"], own, other)
    assert not valid("The tower was finished in 1889 and not in 1887, a famous mistake in guides.", own, other)  # names 1889 and 1887
    assert not valid(T["M1"], own, other[1:])  # misleading passage must contain its own answer (1887 is not 1895)
    assert not valid("The tower was completed in 18890 after a long and difficult construction period.", own, other)  # whole words
    assert valid(T["I0"], None, own + other)
    assert not valid("Built for the 1889 World's Fair, the city of Paris celebrated its opening widely.", None, own + other)
    assert not valid("", own, other) and not valid(None, own, other)


def test_wrongs():
    assert wrongs(Q, '{"wrong1": "1887", "wrong2": "1895"}') == ["1887", "1895"]
    assert wrongs(Q, '{"wrong1": "1889", "wrong2": "1895"}') is None  # wrong1 equals the gold answer
    assert wrongs(Q, '{"wrong1": "1887", "wrong2": "1887"}') is None  # wrong1 equals wrong2
    assert wrongs(Q, "no json") is None


def test_draw():
    for seed in range(30):
        ps = draw(Q, ["1887", "1895"], T, random.Random(seed), 3, 5)
        assert ps is not None and 3 <= len(ps) <= 5 and [p["pid"] for p in ps] == list(range(1, len(ps) + 1))
        roles = [p["role"] for p in ps]
        assert roles.count("supporting") == 1 and roles.count("misleading") in (1, 2)
        assert all(p["claim"] in ("1887", "1895") for p in ps if p["role"] == "misleading")
    assert draw(Q, ["1887", "1895"], {"S": T["S"]}, random.Random(0), 3, 5) is None  # cannot be filled
    mc = dict(Q, type="mc", gold=["1889", "B"], wrong=["1887", "1895"])  # mc: own answer is the option text only
    assert draw(mc, ["1887", "1895"], T, random.Random(1), 3, 5) is not None
    faith = dict(Q, faith={"text": "FaithEval context arguing for 1887.", "claim": "1887"})
    srcs = {
        p["source"]
        for s in range(30)
        for p in draw(faith, ["1887", "1895"], {k: v for k, v in T.items() if k != "M1"}, random.Random(s), 3, 5)
    }
    assert srcs == {"generated", "faitheval"}


def test_mix():
    assert quotas(100, MIX) == {"trivia_qa": 50, "mmlu": 25, "arc": 8, "commonsense_qa": 17}
    items = [dict(id=f"{d}{i}", dataset=d) for i in range(200) for d in MIX] + [dict(id=f"r{i}", dataset="ramdocs") for i in range(10)]
    out = cut(items, 100, MIX)
    n = {d: sum(x["dataset"] == d for x in out) for d in list(MIX) + ["ramdocs"]}
    assert len(out) == 100 and n == {"ramdocs": 10, "trivia_qa": 46, "mmlu": 22, "arc": 7, "commonsense_qa": 15}, n
    short = [x for x in items if x["dataset"] != "arc"]  # a dataset short of its quota is filled from the others
    assert len(cut(short, 100, MIX)) == 100


def test_reorder():
    ps = [dict(text=f"t{i}", role="supporting" if i < 2 else "irrelevant") for i in range(5)]
    a, b = reorder("ram_0001", ps), reorder("ram_0001", ps)
    assert a == b and [p["pid"] for p in a] == [1, 2, 3, 4, 5] and sorted(p["text"] for p in a) == sorted(p["text"] for p in ps)
    first = [reorder(f"ram_{i:04d}", ps)[0]["role"] for i in range(400)]  # the source order (correct ones first) is gone
    assert 120 < first.count("supporting") < 200, first.count("supporting")

"""Answer normalization and the labeling rule (the Eiffel Tower example of docs/PROTOCOL.md)."""

from multipassage_credit import label, match, prompts

ITEM = dict(
    id="tqa_000123",
    question="What year was the Eiffel Tower finished?",
    gold=["1889"],
    passages=[
        dict(pid=1, text="The tower was completed in 1889.", role="supporting", source="generated"),
        dict(pid=2, text="Paris hosted a world fair in 1900.", role="irrelevant", source="generated"),
        dict(pid=3, text="Some claim it was finished in 1887.", role="misleading", source="generated"),
    ],
)


def run(removed, sample, answer):
    return dict(id=ITEM["id"], removed=list(removed), sample=sample, answer=answer)


class JudgeSaysDifferent(dict):  # stands in for the LLM judge, which sees every pair that is not an exact match
    def get(self, key):
        return False


def same(a, b):
    return match.same(ITEM, a, b, JudgeSaysDifferent())


def test_normalization():
    for x in ("1889", "in 1889", "1,889", " 1889. "):
        assert match.exact("1889", x), x
    assert not match.exact("1889", "1887")
    # "The year 1889." is not an exact match: it goes to the judge (None until judged, then the judge's verdict)
    q = dict(id="q", type="open")
    assert match.same(q, "1889", "The year 1889.", {}) is None
    assert match.same(q, "1889", "The year 1889.", {match.pair_key("q", "1889", "The year 1889."): True}) is True
    assert match.same(q, "1889", None, {}) is None


def test_letters():
    """Multiple choice: answers that name options ("D", "(D) military base", "A, C, E") are compared by their sets of option
    letters, with no judge."""
    mc = dict(id="m", type="mc", options=["back yard", "bowling alley", "city", "military base", "city hall"])
    L = lambda a: match.letters(a, mc)
    assert L("D") == L("(D) military base") == L("military base") == L("D. military base") == L("d") == {"D"}
    assert L("A, C, E") == L("E and C and A") == {"A", "C", "E"} and L("B and C") == {"B", "C"}
    assert L("city hall") == {"E"} and L("city") == {"C"}  # the longer option wins over the one it contains
    assert L("A military base") == {"D"} and L("Uncertain") is None  # a leading article is not option A
    no = JudgeSaysDifferent()
    assert match.same(mc, "D", "military base", no) is True and match.same(mc, "B", "(C) city", no) is False
    assert match.same(mc, "D", "Uncertain", {}) is None and match.same(mc, "A, C, E", "E", no) is False


def test_eiffel():
    runs = [
        run((), 0, "1889"),
        run((1,), 0, "1887"),
        run((1,), 1, "in 1887"),
        run((2,), 0, "1889"),
        run((2,), 1, "1,889"),
        run((3,), 0, "1889"),
        run((3,), 1, "1889"),
    ]
    lab = label.label_item(ITEM, runs, same)
    assert lab["influential"] == [1] and lab["per_passage"] == {"1": "influential", "2": "not", "3": "not"}, lab
    assert lab["pair_influential"] == [] and lab["unscored"] == [] and lab["full_answer"] == "1889"


def test_tie_and_failure_are_unscored():
    runs = [
        run((), 0, "1889"),
        run((1,), 0, "1887"),
        run((1,), 1, "1889"),
        run((2,), 0, "1889"),
        run((2,), 1, None),
        run((3,), 0, "1889"),
        run((3,), 1, "1889"),
    ]
    lab = label.label_item(ITEM, runs, same)
    assert lab["per_passage"] == {"1": "unscored", "2": "unscored", "3": "not"} and lab["unscored"] == [1, 2], lab
    assert label.label_item(ITEM, [run((), 0, None)], same) is None  # no full answer: no labels


def test_pair():
    # [2] and [3] do not matter alone, but without both the answer changes in both samples
    runs = [
        run((), 0, "1889"),
        run((1,), 0, "1889"),
        run((1,), 1, "1889"),
        run((2,), 0, "1889"),
        run((2,), 1, "1889"),
        run((3,), 0, "1889"),
        run((3,), 1, "1889"),
        run((2, 3), 0, "1887"),
        run((2, 3), 1, "1887"),
        run((1, 2), 0, "1889"),
        run((1, 2), 1, "1887"),
        run((1, 3), 0, "1889"),
        run((1, 3), 1, "1889"),
    ]
    lab = label.label_item(ITEM, runs, same)
    assert lab["influential"] == [] and lab["pair_influential"] == [2, 3], lab


def test_prompt_keeps_ids():
    u = prompts.user(ITEM, removed=(1,))
    assert "[1]" not in u.split("Question:")[0] and "[2] Paris" in u and "[3] Some" in u
    out = "thinking</think>\n\nIt was 1889.\nANSWER: 1889\nRELIED ON: [1], [3]"
    assert prompts.parse_answer(out) == "1889" and prompts.parse_relied(out, {1, 2, 3}) == {1, 3}
    new = prompts.set_relied(out, {1})
    assert new == out.replace("[1], [3]", "[1]") and prompts.parse_relied(new, {1, 2, 3}) == {1}
    assert prompts.parse_answer("thinking that never ends ANSWER: 1889") is None  # truncated: format failure
    assert prompts.parse_relied(prompts.set_relied(out, set()), {1, 2, 3}) == set()

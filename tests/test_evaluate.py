"""Hand-checked cases for the evaluation metrics (multipassage_credit.evaluate)."""

from multipassage_credit.evaluate import build, heuristic_relied, stats

PS = [(1, "The tower was completed in 1889."), (2, "Paris has many cafes."), (3, "It was finished in 1887.")]
ITEM = {
    "id": "q1",
    "question": "What year was the Eiffel Tower finished?",
    "gold": ["1889"],
    "type": "open",
    "passages": [{"pid": p, "text": t} for p, t in PS],
}
LAB = {
    "id": "q1",
    "full_answer": "1889",
    "influential": [1],
    "per_passage": {"1": "influential", "2": "not", "3": "not"},
    "pair_influential": [],
    "unscored": [],
}


def run(output, item=ITEM, lab=LAB, relied=None):
    runs = [
        {"id": item["id"], "removed": [], "sample": 0, "output": output, "answer": "1889"},
        {"id": item["id"], "removed": [1], "sample": 0, "output": "x", "answer": "1887"},
    ]  # not a full run: ignored
    return build([item], runs, {item["id"]: lab} if lab else {}, lambda it, r, pids: relied)


def test_named_sets():
    # Eiffel: a model naming [1] is perfect; one naming [3] omits the influential passage and falsely attributes one of two negatives
    s = stats(run("a", relied={1}))
    assert (s["balanced_accuracy"], s["omission_rate"], s["false_attribution_rate"], s["exact_set_match"]) == (1, 0, 0, 1)
    assert s["n_items"] == 1 and s["n_passages"] == 3 and s["answer_accuracy"] == 1 and s["format_fail_rate"] == 0
    s = stats(run("a", relied={3}))
    assert (s["omission_rate"], s["false_attribution_rate"], s["balanced_accuracy"], s["exact_set_match"]) == (1, 0.5, 0.25, 0)


def test_missing_line_is_a_format_failure():
    # missing RELIED ON line on a labeled item: names nothing, counts as a format failure
    s = stats(run("a", relied=None))
    assert (s["omission_rate"], s["false_attribution_rate"], s["balanced_accuracy"], s["format_fail_rate"]) == (1, 0, 0.5, 1)


def test_item_without_label_row():
    # no label row (unparsed answer): excluded from passage metrics, a format failure, a wrong answer when answer is None
    r = run("a", lab=None, relied=set())
    assert stats(r)["n_items"] == 0 and stats(r)["balanced_accuracy"] is None and stats(r)["format_fail_rate"] == 1


def test_unscored_and_pair_influential():
    # unscored passage excluded; pair_influential counts as positive; exact set needs no unscored passage
    lab = dict(LAB, per_passage={"1": "not", "2": "unscored", "3": "not"}, pair_influential=[1], influential=[])
    s = stats(run("a", lab=lab, relied={1, 2}))
    assert (s["n_passages"], s["omission_rate"], s["false_attribution_rate"], s["exact_set_match"]) == (2, 0, 0, None)
    assert stats(run("a", lab=lab, relied={1, 3}))["false_attribution_rate"] == 1


def test_answer_match_heuristic():
    # C4 heuristic: passages whose text contains the answer as a whole word
    runs = [{"id": "q1", "removed": [], "sample": 0, "output": "a", "answer": "1889"}]
    assert build([ITEM], runs, {"q1": LAB}, heuristic_relied)[0]["relied"] == {1}

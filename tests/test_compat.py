"""Compatibility anchors: values that the saved runs, labels, adapters and result tables of the paper depend on.
A failing test here means that newly written files would no longer line up with the files of the reported runs."""

import hashlib
import json
import os

import pytest

from multipassage_credit import cluster, config, match, prompts


@pytest.fixture
def fresh_config(monkeypatch):
    def load(overrides=""):
        monkeypatch.setenv("CONFIG_OVERRIDES", overrides)
        monkeypatch.delenv("CONFIG_SET", raising=False)
        monkeypatch.setattr(config, "_cfg", None)
        return config.config_hash()

    yield load
    config._cfg = None


def test_config_hashes(fresh_config):
    assert fresh_config() == "940e04f87e9c"  # the protocol's fixed config: the stamp of the question files
    assert fresh_config("configs/paper.yaml") == "92da68a7fcea"  # the stamp of every reported result table


def test_config_set_takes_scalars_and_json_values_with_commas(monkeypatch):
    monkeypatch.setenv("CONFIG_OVERRIDES", "")
    monkeypatch.setenv(
        "CONFIG_SET", 'labeling.max_new_tokens=2048,data.n_questions={"train": 8, "val": 4, "test": 4},labeling.temperature=0.5,'
    )
    monkeypatch.setattr(config, "_cfg", None)
    c = config.cfg()
    assert c["labeling"]["max_new_tokens"] == 2048 and c["labeling"]["temperature"] == 0.5
    assert c["data"]["n_questions"] == {"train": 8, "val": 4, "test": 4}


def test_committed_tables_carry_the_paper_config():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for size in ("train_12k", "train_38k"):
        meta = json.load(open(os.path.join(here, "results", size, "main_table.csv.meta.json")))
        assert meta["config_hash"] == "92da68a7fcea"


def test_prompt_text_is_frozen():
    text = prompts.INSTR + prompts.CRITERION + prompts.OBSERVER + match.JUDGE
    assert hashlib.sha256(text.encode()).hexdigest() == "15f8c7fe9f780f76a3448845b7ef8d274c70cc0b3b8c8e2539b51dac1f5b4da9"
    assert prompts.relied_line({3, 1}) == "RELIED ON: [1], [3]" and prompts.relied_line(set()) == "RELIED ON: none"


def test_shipped_verdicts_match_their_keys():
    judged = {r["key"]: r["same"] for r in config.read_jsonl(os.path.join(config.CODE, "resources", "judge_verdicts.jsonl.gz"))}
    assert len(judged) == 68067
    key = match.pair_key("tqa_000001", "The Eiffel Tower", "eiffel tower, 1,889")
    assert key == "tqa_000001 :: eiffel tower || eiffel tower 1889"  # the key format of every verdict
    assert all(" :: " in k and " || " in k for k in list(judged)[:1000])


def test_step_names_are_frozen(monkeypatch, tmp_path):
    """Step names form the resume markers under <root>/done and seed each step."""
    monkeypatch.setattr(config, "ROOT", str(tmp_path))
    monkeypatch.setattr(os, "environ", dict(os.environ))  # cluster.setup exports its keys: keep them out of the other tests
    names = lambda *argv: [n for n, _, _ in cluster.plan(cluster.setup(["--experiment", *argv, f"root={tmp_path}"]))]
    assert names("train_eval") == [
        "labels-main-train", "labels-main-val", "labels-main-resample", "human-sheet", "labels-observer-train", "labels-observer-val",
        "human-gate", "sft", "train", "runs-C2-test", "runs-C3_seed0-test", "runs-C5_seed0-test", "runs-C6_seed0-test", "runs-C6_seed1-test",
        "runs-C6_seed2-test", "runs-C8_seed0-test", "judge-stage6", "labels-C2-test", "labels-C3_seed0-test", "labels-C5_seed0-test",
        "labels-C6_seed0-test", "labels-C6_seed1-test", "labels-C6_seed2-test", "labels-C8_seed0-test", "observer-preds", "observer-merge",
        "evaluate"]  # fmt: skip
    assert names("train_eval", "repair=ramdocs")[9:16] == [
        "shuffle-ramdocs",
        "runs-main-test",
        "runs-observer-test",
        "judge-reshuffle",
        "labels-main-test",
        "labels-observer-test",
        "runs-C2-test",
    ]
    assert names("rebuild")[-1] == "evaluate" and len(names("label")) == 23 and len(names("dry")) == 44

"""The out-of-memory fallback of the decode loop (multipassage_credit.engine); no model and no GPU needed."""

import pytest
import torch

from multipassage_credit import engine


def test_batch_is_halved_on_out_of_memory(monkeypatch):
    # a batch of more than 2 prompts does not fit: it is decoded in halves, and the results keep the order of the prompts
    sizes = []

    def decode(model, tok, ids, max_new, temperature, eos):
        sizes.append(len(ids))
        if len(ids) > 2:
            raise torch.OutOfMemoryError()
        return [(x, True) for x in ids]

    monkeypatch.setattr(engine, "_decode", decode)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ids = [[i] for i in range(7)]
    assert engine._batch(None, None, ids, 8, None, None) == [(x, True) for x in ids]
    assert sizes == [7, 3, 1, 2, 4, 2, 2]


def test_single_prompt_out_of_memory_is_raised(monkeypatch):
    def decode(*a):
        raise torch.OutOfMemoryError()

    monkeypatch.setattr(engine, "_decode", decode)
    with pytest.raises(torch.OutOfMemoryError):
        engine._batch(None, None, [[1]], 8, None, None)


@pytest.mark.parametrize("family", ["Qwen3", "Llama"])  # the main model's and the observer's architecture
def test_decode_loop_equals_generate(monkeypatch, family):
    # greedy decoding of a left-padded batch, with rows that end at different steps, gives the tokens of transformers'
    # generate() on each prompt alone (a small random model on the CPU, reference with the library's own attention)
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    torch.manual_seed(0)
    config = getattr(transformers, family + "Config")(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = getattr(transformers, family + "ForCausalLM")(config).eval()
    reference = getattr(transformers, family + "ForCausalLM")(config).eval()
    reference.load_state_dict(model.state_dict())
    reference.set_attn_implementation("eager")
    prompts, max_new = [[5, 6, 7, 8, 9, 10, 11], [12, 13, 14], [15, 16, 17, 18, 19], [20, 21]], 24
    with torch.no_grad():
        free = [
            reference.generate(torch.tensor([p]), max_new_tokens=max_new, do_sample=False, eos_token_id=None, pad_token_id=0)[
                0, len(p) :
            ].tolist()
            for p in prompts
        ]
        end = free[1][6]  # the end token: a token that the second prompt emits early
        want = [(x[: x.index(end)], True) if end in x else (x, False) for x in free]
        got = engine._decode(model, type("Tok", (), {"pad_token_id": 0}), prompts, max_new, 0, torch.tensor([end]))
    assert got == want
    assert len({len(x) for x, _ in want}) > 1  # the rows do end at different steps

"""Generation and LoRA with plain torch + transformers (engine `transformers`: no vllm, peft or trl is needed).
Sharded, resumable generation: every chunk of a shard is its own part file, written atomically."""

import glob
import json
import math
import os
import time

import torch
from safetensors.torch import load_file, save_file
from transformers.cache_utils import Cache, DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .config import RANK, WORLD, cfg, read_glob, stamp, write_jsonl

BSZ = int(os.environ.get("BSZ", 128))  # most prompts per batch; generate() lowers it to what the GPU memory holds


def targets():
    return tuple(cfg()["training"]["target_modules"])


class LoRALinear(torch.nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        dev = base.weight.device
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        # the small LoRA matrices are cast to the activation's dtype (bf16 under autocast), never the activation to float32
        d = torch.nn.functional.linear(torch.nn.functional.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y + d * self.scale


def add_lora(model, r, alpha):
    """Freeze the model and wrap every target linear layer; the LoRA weights are float32 and trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(model.named_modules()):
        if name.split(".")[-1] in targets() and isinstance(mod, torch.nn.Linear):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], LoRALinear(mod, r, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def save_adapter(model, out, meta):
    os.makedirs(out, exist_ok=True)
    assert any(p.abs().max() > 0 for n, p in model.named_parameters() if n.endswith(".B")), "untrained adapter"
    save_file(
        {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad}, os.path.join(out, "adapter.safetensors")
    )
    json.dump(dict(meta, **stamp(meta.get("seed"))), open(os.path.join(out, "adapter.json"), "w"))  # written last: the commit marker


def load(path, adapter=None):
    """(model, tokenizer) on this process's GPU, in bf16, with an optional adapter directory applied (not merged)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert cfg()["labeling"]["engine"] == "transformers", (
        "labeling.engine is 'vllm' in configs/base.yaml, but this code has no vllm engine. To use the transformers engine, which "
        "deviates from the protocol, pass CONFIG_OVERRIDES=configs/paper.yaml (cluster entry: overrides=configs/paper.yaml)."
    )
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    if adapter:
        meta = json.load(open(os.path.join(adapter, "adapter.json")))
        assert meta["model"] == path, (meta["model"], path)
        add_lora(model, meta["rank"], meta["alpha"])
        missing, unexpected = model.load_state_dict(load_file(os.path.join(adapter, "adapter.safetensors")), strict=False)
        assert not unexpected and not any(m.endswith((".A", ".B")) for m in missing), (unexpected[:3], missing[:3])
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.A.data, m.B.data = m.A.data.to(torch.bfloat16), m.B.data.to(torch.bfloat16)
        model.eval()
    return model, tok


GROW = 512  # tokens of headroom the key-value buffers get whenever they are (re)allocated


class _Layer(DynamicLayer):
    """One layer's key-value cache, written in place into a buffer with headroom (transformers' own layer re-copies the whole
    cache on every decode step)."""

    def update(self, k, v, *args, **kwargs):
        s, n = self.get_seq_length(), k.shape[-2]
        if not self.is_initialized or s + n > self.buf[0].shape[-2]:
            old = self.buf if self.is_initialized else ()
            self.buf = [x.new_empty(*x.shape[:2], s + n + GROW, x.shape[-1]) for x in (k, v)]
            for new, o in zip(self.buf, old):
                new[:, :, :s] = o[:, :, :s]
            self.is_initialized = True
        self.buf[0][:, :, s : s + n], self.buf[1][:, :, s : s + n] = k, v
        self.keys, self.values = self.buf[0][:, :, : s + n], self.buf[1][:, :, : s + n]
        return self.keys, self.values

    def batch_select_indices(self, idx):
        s = self.get_seq_length()
        self.buf = [x[idx] for x in self.buf]
        self.keys, self.values = self.buf[0][:, :, :s], self.buf[1][:, :, :s]


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """Attention of a decode step (one query token per row). With a padding mask, transformers' version first expands the
    cached keys and values of all rows to every head (4x the cache, every step); here the heads that share a key head are
    the query rows of one product, so the cache is only read."""
    if query.shape[2] != 1 or module.training:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )
    B, H, _, D = query.shape
    q = query.view(B, key.shape[1], -1, D) * (D**-0.5 if scaling is None else scaling)
    w = torch.matmul(q, key.transpose(-1, -2)).float()
    if attention_mask is not None:
        w = w.masked_fill(~attention_mask, float("-inf")) if attention_mask.dtype == torch.bool else w + attention_mask
    return torch.matmul(torch.softmax(w, -1).to(value.dtype), value).reshape(B, 1, H, D), None


ALL_ATTENTION_FUNCTIONS["sdpa"] = _attention


def _pick(logits, temperature):
    """Next token per row: greedy, or sampled at the temperature from the top 20 tokens cut at cumulative probability 0.95."""
    if not temperature:
        return logits.argmax(-1)
    v, i = torch.topk(logits.float() / temperature, 20)
    p = torch.softmax(v, -1)
    p = p.masked_fill(p.cumsum(-1) - p >= 0.95, 0)
    return i.gather(-1, torch.multinomial(p, 1)).squeeze(-1)


def _decode(model, tok, ids, max_new, temperature, eos):
    """Decode one batch of token-id prompts: [(new token ids, finished)]. Rows leave the batch (and the cache) when they end."""
    B, L = len(ids), max(len(x) for x in ids)
    inp = torch.full((B, L), tok.pad_token_id, dtype=torch.long)
    mask = torch.ones((B, L + max_new), dtype=torch.long)
    for r, x in enumerate(ids):
        inp[r, L - len(x) :] = torch.tensor(x)
        mask[r, : L - len(x)] = 0
    inp, mask = inp.cuda(), mask.cuda()
    pos = (mask[:, :L].cumsum(-1) - 1).clamp(min=0)  # positions count the real tokens, as generate() derives them from the mask
    new = torch.zeros((B, max_new), dtype=torch.long, device=inp.device)
    length = torch.full((B,), max_new, device=inp.device)  # tokens before the end token; max_new = never ended
    alive, nxt = torch.arange(B, device=inp.device), pos[:, -1] + 1
    cache = Cache(layer_class_to_replicate=_Layer)
    # logits_to_keep=1: the prompt pass computes the vocabulary logits of the last position only
    logits = model(
        input_ids=inp, attention_mask=mask[:, :L], position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1
    ).logits[:, -1]
    for t in range(max_new):
        token = _pick(logits, temperature)
        new[alive, t] = token
        done = torch.isin(token, eos)
        if done.any():
            length[alive[done]] = t
            keep = (~done).nonzero().squeeze(1)
            if not len(keep):
                break
            alive, token, mask, nxt = alive[keep], token[keep], mask[keep], nxt[keep]
            cache.batch_select_indices(keep)
        if t + 1 < max_new:
            logits = model(
                input_ids=token[:, None],
                attention_mask=mask[:, : L + t + 1],
                position_ids=(nxt + t)[:, None],
                past_key_values=cache,
                use_cache=True,
            ).logits[:, -1]
    new, length = new.tolist(), length.tolist()
    return [(new[r][: length[r]], length[r] < max_new) for r in range(B)]


def _batch(model, tok, ids, max_new, temperature, eos):
    """Calls _decode; a batch that runs out of memory (more long answers than the memory estimate assumed) is decoded in two halves."""
    try:
        return _decode(model, tok, ids, max_new, temperature, eos)
    except torch.OutOfMemoryError:
        if len(ids) == 1:
            raise
    torch.cuda.empty_cache()  # outside the handler: the failed attempt's tensors are released with its traceback
    h = len(ids) // 2
    return _batch(model, tok, ids[:h], max_new, temperature, eos) + _batch(model, tok, ids[h:], max_new, temperature, eos)


@torch.inference_mode()
def generate(model, tok, prompts, max_new=None, sample=True, bsz=None):
    """[(text, 'stop' | 'length')] per prompt, sampled at labeling.temperature (top_p 0.95, top_k 20: Qwen3's thinking-mode
    settings) or greedy. Own decode loop on the model's forward (see _Layer, _attention): prompts of similar length share a
    batch, and a row leaves its batch when it ends, so the few very long answers do not hold the others' memory."""
    L = cfg()["labeling"]
    max_new, bsz, t0 = max_new or L["max_new_tokens"], bsz or BSZ, time.time()
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(sorted(set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}), device=model.device)
    # rows per batch: at most bsz, and few enough that the cache of prompt + 1,024 new tokens per row fits in half of the
    # memory left beside the weights (answers have a median of ~750 tokens and the long ones outlive the others)
    c = model.config
    per_token = c.num_hidden_layers * 2 * c.num_key_value_heads * getattr(c, "head_dim", c.hidden_size // c.num_attention_heads) * 2
    budget = 0.5 * (torch.cuda.get_device_properties(model.device).total_memory - torch.cuda.memory_allocated()) / per_token
    order, out, s = sorted(range(len(ids)), key=lambda i: -len(ids[i])), [None] * len(ids), 0
    torch.cuda.reset_peak_memory_stats()
    while s < len(order):
        idx = order[s : s + max(1, min(bsz, int(budget // (len(ids[order[s]]) + min(max_new, 1024)))))]
        s += len(idx)
        for i, r in zip(idx, _batch(model, tok, [ids[i] for i in idx], max_new, L["temperature"] if sample else None, eos)):
            out[i] = r
    n = sum(len(x) for x, _ in out)
    print(
        f"  [generate] {len(ids)} prompts, {n} new tokens in {time.time() - t0:.0f}s = {n / max(time.time() - t0, 1e-9):.0f} tokens/s, "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB",
        flush=True,
    )
    return [(tok.decode(x), "stop" if f else "length") for x, f in out]


def mine(xs):
    """This rank's share of a list (one process per GPU)."""
    return [x for i, x in enumerate(xs) if i % WORLD == RANK]


def run_jobs(stem, jobs, fn, row, chunk=None):
    """Resumable sharded generation. jobs = [(key, prompt, extra)]; for each, row(key, extra, text, finish) is written to
    <stem>.shard<RANK>of<WORLD>.part<n>.jsonl, one atomic file per chunk. Keys present in any part of <stem> are skipped."""
    done = {r["key"] for r in read_glob(glob.escape(stem) + ".shard*.part*.jsonl")}
    jobs = sorted((j for j in jobs if j[0] not in done), key=lambda j: -len(j[1]))  # similar lengths share a batch
    n0 = len(glob.glob(f"{glob.escape(stem)}.shard{RANK}of{WORLD}.part*.jsonl"))
    chunk, t0 = chunk or BSZ * 4, time.time()
    for n, s in enumerate(range(0, len(jobs), chunk)):
        part = jobs[s : s + chunk]
        res = fn([p for _, p, _ in part])
        write_jsonl(
            f"{stem}.shard{RANK}of{WORLD}.part{n0 + n}.jsonl", [dict(key=k, **row(k, x, t, f)) for (k, _, x), (t, f) in zip(part, res)]
        )
        print(f"  [{os.path.basename(stem)}] {min(s + chunk, len(jobs))}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)


def merged(stem):
    """All rows of a sharded output, one per key (rank 0 merges after every rank has finished)."""
    return list({r["key"]: r for r in read_glob(glob.escape(stem) + ".shard*.part*.jsonl")}.values())

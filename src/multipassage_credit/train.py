"""LoRA fine-tuning in plain torch (no peft or trl needed): one process trains one adapter on one GPU.
python -m multipassage_credit.train --condition C6 --seed 0 [--probe N]
Each optimizer step is training.effective_batch_size examples of similar length, run as the fewest micro-batches that fit a
measured share of the GPU's memory; gradient checkpointing only if the longest example needs it (env CKPT, MICRO_TOKENS
override). --probe N: N steps, nothing saved; prints tokens/s, peak memory and GPU utilization."""

import argparse
import json
import math
import os
import random
import subprocess
import threading
import time

import torch

from . import engine, prompts
from .config import cfg, path, read_jsonl, write_atomic

MAX_LEN = 6144


def model_path(condition):
    return cfg()["models"]["observer" if condition == "C7" else "main"]


def encode(tok, e, max_len=MAX_LEN, loss_from="</think>"):
    """(ids, mask) or None if too long. Prompt and completion are tokenized separately, as at inference; the loss is on the
    completion after its last `</think>` (answer + RELIED ON line), on the whole completion if it has none (C7)."""
    p = tok(e["prompt"], add_special_tokens=False)["input_ids"]
    j = e["completion"].rfind(loss_from) + len(loss_from) if loss_from in e["completion"] else 0
    c0 = tok(e["completion"][:j], add_special_tokens=False)["input_ids"] if j else []
    c1 = tok(e["completion"][j:], add_special_tokens=False)["input_ids"]
    ids = p + c0 + c1
    return (ids, [0] * (len(p) + len(c0)) + [1] * len(c1)) if len(ids) <= max_len else None


def groups_of(X, eff, seed):
    """One epoch as optimizer steps: groups of `eff` examples of similar length (shuffle, sort by length inside windows of
    64 groups, shuffle the groups), each group longest first."""
    rng = random.Random(seed)
    X = X[:]
    rng.shuffle(X)
    G = []
    for i in range(0, len(X), eff * 64):
        w = sorted(X[i : i + eff * 64], key=lambda x: -len(x[0]))
        G += [w[j : j + eff] for j in range(0, len(w), eff)]
    rng.shuffle(G)
    return G


def micro_batches(group, budget):
    """A group (longest first) split into as few micro-batches as stay within `budget` padded tokens each."""
    out, cur = [], []
    for x in group:
        if cur and (len(cur) + 1) * len(cur[0][0]) > budget:
            out, cur = out + [cur], []
        cur.append(x)
    return out + [cur]


def tensors(batch, pad):
    L = max(len(i) for i, _ in batch)
    ids = torch.tensor([i + [pad] * (L - len(i)) for i, _ in batch]).cuda()
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in batch]).cuda()
    lab = torch.tensor([[t if m else -100 for t, m in zip(i, mk)] + [-100] * (L - len(i)) for i, mk in batch]).cuda()
    return ids, att, lab


def loss_sum(model, batch, pad):
    """Summed cross-entropy over the trained tokens of a micro-batch, and their number. The LM head runs only on the
    positions that predict a trained token (the answer section), not on the whole sequence."""
    ids, _, lab = tensors(batch, pad)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # no padding mask: the padding is on the right, where causal attention never looks from a real token, and without
        # a mask the attention runs in the fused causal kernel (no attention matrix, no copy of the keys per head)
        h = model.base_model(input_ids=ids).last_hidden_state
        tgt = lab[:, 1:]
        m = tgt != -100
        logits = model.lm_head(h[:, :-1][m])
    return torch.nn.functional.cross_entropy(logits.float(), tgt[m], reduction="sum"), int(m.sum())


def set_checkpointing(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        model.gradient_checkpointing_disable()


def calibrate(model, X, pad, share=0.8, force=None):
    """(padded tokens per micro-batch that fit in `share` of the GPU, gradient checkpointing on?). Memory per token is
    measured on one forward + backward of about 1,024 tokens; checkpointing (one extra forward per step) is turned on
    only if the longest example would not fit without it. CKPT=1 / CKPT=0 forces it, MICRO_TOKENS forces the budget."""
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    base = torch.cuda.memory_allocated()
    longest = max(len(i) for i, _ in X)
    probe = sorted(X, key=lambda x: abs(len(x[0]) - 1024))[:1]

    def per_token(ckpt):
        set_checkpointing(model, ckpt)
        torch.cuda.reset_peak_memory_stats()
        try:
            loss, n = loss_sum(model, probe, pad)
            (loss / n).backward()
        except torch.OutOfMemoryError:
            return float("inf")
        finally:
            model.zero_grad(set_to_none=True)
        return (torch.cuda.max_memory_allocated() - base) / len(probe[0][0])

    forced = {True: "1", False: "0"}.get(force, os.environ.get("CKPT"))
    for ckpt in [forced == "1"] if forced in ("0", "1") else [False, True]:
        budget = int(share * (total - base) / per_token(ckpt))
        if budget >= longest or ckpt:
            break
    torch.cuda.empty_cache()
    budget = int(os.environ.get("MICRO_TOKENS", budget))
    assert budget >= longest or force is not None or forced == "0", f"the longest example ({longest} tokens) does not fit ({budget})"
    return budget, ckpt


class Util:
    """GPU utilization of this process's GPU, sampled once a second by nvidia-smi in a thread (None if unavailable)."""

    def __init__(self):
        self.v, self.on = [], True
        self.uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while self.on:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"], timeout=5
                ).decode()
                self.v += [float(l.split(",")[1]) for l in out.splitlines() if str(self.uuid) in l]
            except Exception:
                return
            time.sleep(1)

    def mean(self):
        self.on = False
        return round(sum(self.v) / len(self.v), 1) if self.v else None


def train(condition, seed, max_steps=None):
    out = os.path.dirname(path("checkpoints", f"{condition}_seed{seed}", "x")) + "/"
    if os.path.exists(out + "adapter.json") and not max_steps:
        return print(f"[train] {out} exists", flush=True)
    T = cfg()["training"]
    assert T["method"] == "lora" and T["loss_on"] == "answer_and_attribution" and T["lora_dropout"] == 0 and T["precision"] == "bf16"
    assert T["epochs"] == 1 and T["schedule"] == "cosine", "one epoch with a cosine schedule is what is implemented"
    torch.manual_seed(seed)
    mp = model_path(condition)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mp)
    rows = read_jsonl(path("data", f"sft_{condition}.jsonl"))
    X = [x for x in (encode(tok, e) for e in rows) if x]
    print(
        f"[train] {condition} seed {seed}: {len(X)}/{len(rows)} examples ({len(rows) - len(X)} dropped, longer than {MAX_LEN} tokens)",
        flush=True,
    )
    assert X, "no training examples"
    model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
    params = engine.add_lora(model, T["lora_rank"], T["lora_alpha"])
    model.train()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    budget, ckpt = calibrate(model, X, pad)
    G = groups_of(X, T["effective_batch_size"], seed)[:max_steps]
    steps = len(G)
    opt = torch.optim.AdamW(params, lr=T["lr"], weight_decay=0.0, fused=True)
    warm = max(1, round(T["warmup_ratio"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    print(
        f"[train] {steps} steps of {T['effective_batch_size']} examples; micro-batches of up to {budget} padded tokens; "
        f"gradient checkpointing {'on' if ckpt else 'off'}; attention {model.config._attn_implementation}",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    losses, n_micro, tokens, util, t0 = [], 0, 0, Util(), time.time()
    for s, group in enumerate(G, 1):
        n_trained = sum(sum(m) for _, m in group)  # the step's loss is the mean over all its trained tokens
        total = 0.0
        for batch in micro_batches(group, budget):
            loss, _ = loss_sum(model, batch, pad)
            (loss / n_trained).backward()
            total += loss.item()
            n_micro += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total / n_trained)
        tokens += sum(len(i) for i, _ in group)
        if s % 10 == 0 or s == steps:
            print(
                f"[train] {condition}_seed{seed} step {s}/{steps} loss {losses[-1]:.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{time.time() - t0:.0f}s {tokens / (time.time() - t0):.0f} tok/s",
                flush=True,
            )
    k = max(1, len(losses) // 10)
    first, last = sum(losses[:k]) / k, sum(losses[-k:]) / k
    ok = last < first
    print(
        f"[check] {'PASS' if ok else 'FAIL'}: loss decreases (mean of first {k} steps {first:.4f}, last {k} steps {last:.4f})", flush=True
    )
    secs, peak = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
    gpu_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
    log = dict(
        condition=condition,
        seed=seed,
        losses=losses,
        examples=len(X),
        dropped_too_long=len(rows) - len(X),
        steps=steps,
        micro_batches_per_step=round(n_micro / steps, 2),
        micro_token_budget=budget,
        gradient_checkpointing=ckpt,
        first_mean=first,
        last_mean=last,
        loss_decreased=ok,
        seconds=secs,
        tokens_per_s=round(tokens / secs),
        peak_gb=round(peak, 1),
        gpu_memory_used_share=round(peak / gpu_gb, 2),
        gpu_util_mean=util.mean(),
    )
    print("[train] " + json.dumps({k: v for k, v in log.items() if k != "losses"}), flush=True)
    if not max_steps:  # a probe (max_steps) saves nothing
        write_atomic(out + "train_log.json", json.dumps(log), seed)
        engine.save_adapter(
            model, out, dict(model=mp, rank=T["lora_rank"], alpha=T["lora_alpha"], seed=seed, condition=condition, examples=len(X))
        )
    del model, opt
    torch.cuda.empty_cache()
    return log


def val_check(condition, seed, n=50):
    """Share of the first n val items whose output has a parseable ANSWER line (C7: a parseable RELIED ON line); PASS >= 0.98."""
    d = os.path.dirname(path("checkpoints", f"{condition}_seed{seed}", "x")) + "/"
    mp = model_path(condition)
    model, tok = engine.load(mp, d)
    items = read_jsonl(path("data", "items_val.jsonl"))
    if condition == "C7":
        full = {r["id"]: r["output"] for r in read_jsonl(path("data", "runs_main_val.jsonl")) if r["removed"] == [] and r["sample"] == 0}
        items = [i for i in items if i["id"] in full][:n]
        ps = [prompts.chat(tok, mp, prompts.observer_user(i, full[i["id"]]), think=False) for i in items]
        outs = [t for t, _ in engine.generate(model, tok, ps, max_new=32, sample=False)]
        ok = [prompts.parse_relied(o, {p["pid"] for p in i["passages"]}) is not None for i, o in zip(items, outs)]
    else:
        items = items[:n]
        outs = [
            t for t, _ in engine.generate(model, tok, [prompts.chat(tok, mp, prompts.user(i)) for i in items])
        ]  # sampled, as in labeling: greedy thinking can loop
        ok = [prompts.parse_answer(o) is not None for o in outs]
    share = sum(ok) / max(1, len(ok))
    print(
        f"[check] {'PASS' if share >= 0.98 else 'FAIL'}: val_check {condition}_seed{seed}: {sum(ok)}/{len(ok)} parseable = {share:.3f}",
        flush=True,
    )
    write_atomic(
        d + "val_check.json", json.dumps(dict(share=share, n=len(ok), passed=share >= 0.98, sample_output=outs[0] if outs else None)), seed
    )
    del model
    torch.cuda.empty_cache()
    return share


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", type=int, help="run this many steps, save nothing, report speed and memory")
    a = ap.parse_args()
    train(a.condition, a.seed, a.probe)

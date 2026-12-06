"""Training profile on one GPU, on the real SFT examples of data/sft_<condition>.jsonl (repeated if there are few):
  1. function (equivalence check): the tuned loss equals the plain one (LM head on every token) and gives the same gradient;
  2. per variant: tokens/s, seconds per optimizer step split into forward / backward / optimizer, peak memory (allocated
     and reserved) as a share of the GPU, GPU utilization (mean and minimum of 1 s samples), micro-batches per step;
  3. projection: hours for one adapter on the full training set with the best variant.
Variants: the plain step (micro-batches of 4, gradient checkpointing, logits for every token), the tuned step with
checkpointing, and the tuned step without checkpointing at 50 / 80 / 92 % of the GPU's free memory.
Nothing is saved but results/train_profile_<condition>.json. generation(bsz) does the same for labeling: throughput of the
main model on real labeling prompts at one batch size (results/gen_profile_bsz<bsz>_new<cap>.json).
    python -m multipassage_credit.profile_train --condition C6 [--steps 12]"""

import argparse
import json
import time

import torch

from . import engine
from . import train as T
from .config import cfg, path, read_jsonl, write_atomic


def profile(condition="C6", steps=12, labeled_train_items=None):
    C, mp = cfg()["training"], T.model_path(condition)
    eff = C["effective_batch_size"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mp)
    real = [x for x in (T.encode(tok, e) for e in read_jsonl(path("data", f"sft_{condition}.jsonl"))) if x]
    X = (real * (steps * eff // len(real) + 1))[: steps * eff] if len(real) < steps * eff else real
    L = sorted(len(i) for i, _ in real)
    out = dict(
        condition=condition,
        model=mp,
        real_examples=len(real),
        tokens_median=L[len(L) // 2],
        tokens_p90=L[int(0.9 * len(L))],
        tokens_max=L[-1],
        trained_tokens_per_example=round(sum(sum(m) for _, m in real) / len(real), 1),
        variants=[],
    )
    print(f"[profile] {condition}: " + json.dumps(out), flush=True)
    model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda()
    engine.add_lora(model, C["lora_rank"], C["lora_alpha"])
    params = [p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    for m in model.modules():  # B starts at zero; small values make the gradient comparison meaningful
        if isinstance(m, engine.LoRALinear):
            m.B.data.normal_(std=0.01)
    model.train()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev = torch.cuda.current_device()
    gpu = torch.cuda.get_device_properties(dev).total_memory / 2**30
    out.update(
        gpu=torch.cuda.get_device_name(dev),
        gpu_gib=round(gpu, 1),
        weights_gib=round(torch.cuda.memory_allocated() / 2**30, 1),
        attention=model.config._attn_implementation,
        torch=torch.__version__,
    )

    def plain_loss(batch):
        ids, att, lab = T.tensors(batch, pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=ids, attention_mask=att, labels=lab).loss

    # 1. same loss, same gradient
    T.set_checkpointing(model, True)
    b = sorted(X, key=lambda x: len(x[0]))[:2]
    ref = next(m.B for m in model.modules() if isinstance(m, engine.LoRALinear))
    l0 = plain_loss(b)
    l0.backward()
    g0 = ref.grad.clone().float()
    model.zero_grad(set_to_none=True)
    s, n = T.loss_sum(model, b, pad)
    l1 = s / n
    l1.backward()
    g1 = ref.grad.clone().float()
    model.zero_grad(set_to_none=True)
    cos = torch.nn.functional.cosine_similarity(g0.flatten(), g1.flatten(), dim=0).item()
    out["function"] = dict(
        loss_plain=l0.item(), loss_tuned=l1.item(), gradient_cosine=cos, ok=abs(l0.item() - l1.item()) < 2e-2 and cos > 0.99
    )
    print(
        f"[profile] function: loss plain {l0.item():.5f} tuned {l1.item():.5f}, gradient cosine {cos:.5f}: {'PASS' if out['function']['ok'] else 'FAIL'}",
        flush=True,
    )

    # 2. variants
    def run(name, micro_of, loss_of):
        """micro_of(group) -> micro-batches; loss_of(batch, group) -> the loss to backpropagate."""
        opt = torch.optim.AdamW(params, lr=C["lr"], weight_decay=0.0, fused=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        G, t = T.groups_of(X, eff, 0)[:steps], dict(forward=0.0, backward=0.0, optimizer=0.0)
        util, n_micro, t0 = T.Util(), 0, time.time()
        try:
            for g in G:
                for batch in micro_of(g):
                    a = time.time()
                    loss = loss_of(batch, g)
                    torch.cuda.synchronize()
                    b_ = time.time()
                    loss.backward()
                    torch.cuda.synchronize()
                    t["forward"] += b_ - a
                    t["backward"] += time.time() - b_
                    n_micro += 1
                a = time.time()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t["optimizer"] += time.time() - a
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            util.mean()
            out["variants"].append(dict(name=name, out_of_memory=True))
            return print(f"[profile] {name:46s} OUT OF MEMORY", flush=True)
        dt, toks = time.time() - t0, sum(len(i) for g in G for i, _ in g)
        v = util.v[:]
        r = dict(
            name=name,
            tokens_per_s=round(toks / dt),
            s_per_step=round(dt / len(G), 2),
            micro_batches_per_step=round(n_micro / len(G), 2),
            **{f"{k}_share": round(x / dt, 2) for k, x in t.items()},
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1),
            gpu_memory_share=round(torch.cuda.max_memory_reserved() / 2**30 / gpu, 2),
            gpu_util_mean=util.mean(),
            gpu_util_min=min(v) if v else None,
        )
        out["variants"].append(r)
        print(
            f"[profile] {name:46s} {r['tokens_per_s']:7d} tok/s {r['s_per_step']:6.2f} s/step ({r['micro_batches_per_step']} micro) | fwd {r['forward_share']:.0%} "
            f"bwd {r['backward_share']:.0%} opt {r['optimizer_share']:.0%} | peak {r['peak_allocated_gib']} GiB alloc, {r['peak_reserved_gib']} reserved "
            f"= {r['gpu_memory_share']:.0%} of GPU | util mean {r['gpu_util_mean']} min {r['gpu_util_min']}",
            flush=True,
        )

    T.set_checkpointing(model, True)
    for micro in (4, 1):  # the plain step; micro 1 if 4 does not fit
        run(
            f"plain: micro {micro}, checkpointing, all logits",
            lambda g, m=micro: [g[i : i + m] for i in range(0, len(g), m)],
            lambda batch, g: plain_loss(batch) * len(batch) / len(g),
        )
        if not out["variants"][-1].get("out_of_memory"):
            break
    tuned = lambda budget: (
        lambda g: T.micro_batches(g, budget),
        lambda batch, g: T.loss_sum(model, batch, pad)[0] / sum(sum(m) for _, m in g),
    )
    for ckpt, share in ((True, 0.8), (False, 0.5), (False, 0.8), (False, 0.92)):
        budget, _ = T.calibrate(model, X, pad, share, force=ckpt)
        run(f"tuned: checkpointing {'on' if ckpt else 'off'}, {share:.0%} memory ({budget} tok)", *tuned(budget))

    # 3. projection for one adapter on the full training set
    ok = [v for v in out["variants"] if not v.get("out_of_memory")]
    best = max(ok, key=lambda v: v["tokens_per_s"])
    scale = cfg()["data"]["n_questions"]["train"] / labeled_train_items if labeled_train_items else None
    out.update(best=best["name"], plain_tokens_per_s=ok[0]["tokens_per_s"], speedup=round(best["tokens_per_s"] / ok[0]["tokens_per_s"], 2))
    if scale:
        tokens = sum(L) * scale
        out.update(
            projected_examples=round(len(real) * scale),
            projected_tokens=round(tokens),
            projected_hours_per_adapter=round(tokens / best["tokens_per_s"] / 3600, 2),
        )
    print(
        f"[profile] best: {best['name']} ({best['tokens_per_s']} tok/s, x{out['speedup']} over the plain step)"
        + (
            f"; full training set ~{out['projected_examples']} examples, ~{out['projected_hours_per_adapter']} h per adapter on one GPU"
            if scale
            else ""
        ),
        flush=True,
    )
    write_atomic(path("results", f"train_profile_{condition}.json"), json.dumps(out, indent=1))
    return out


def generation(bsz, n=512, max_new=None):
    """Labeling throughput of the main model at one batch size, on n real labeling prompts of the train items (reasoning
    on, sampled, up to max_new or labeling.max_new_tokens): tokens/s, outputs/s, peak memory, GPU utilization, answer lengths."""
    from . import label, prompts

    mp = cfg()["models"]["main"]
    model, tok = engine.load(mp)
    P = [prompts.chat(tok, mp, prompts.user(it, rm)) for it in label.load_items("train") for rm in label.removal_sets(it)][:n]
    util, t0 = T.Util(), time.time()
    res = engine.generate(model, tok, P, max_new=max_new, bsz=bsz)
    dt, total = time.time() - t0, torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    lens = sorted(len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in res)
    tokens = sum(lens)
    out = dict(
        bsz=bsz,
        max_new=max_new or cfg()["labeling"]["max_new_tokens"],
        prompts=len(P),
        new_tokens=tokens,
        seconds=round(dt),
        tokens_per_s=round(tokens / dt),
        outputs_per_s=round(len(P) / dt, 2),
        cut_at_limit=sum(f == "length" for _, f in res),
        longer_than={k: sum(x > k for x in lens) for k in (1024, 2048, 4096, 6144)},
        tokens_median=lens[len(lens) // 2],
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
        memory_share=round(torch.cuda.max_memory_allocated() / total, 2),
        util_mean=util.mean(),
    )
    print("[profile] generation", json.dumps(out), flush=True)
    write_atomic(path("results", f"gen_profile_bsz{bsz}_new{out['max_new']}.json"), json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="C6")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--labeled", type=int, help="train items that were labeled to make this SFT file (for the projection)")
    a = ap.parse_args()
    profile(a.condition, a.steps, a.labeled)

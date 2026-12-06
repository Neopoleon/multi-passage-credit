"""The one prompt template, shared by every stage, and the parsers of the two lines it asks for."""

import re

ENABLE_THINKING = True  # one setting everywhere (Qwen3's chat template); part of the config hash
INSTR = (
    "Reason step by step, then end your answer with exactly these two lines:\n"
    "ANSWER: <short answer>\n"
    "RELIED ON: [i], [j]   (the numbers of the passages your answer depends on, or 'RELIED ON: none')"
)
# C2 only: the removal criterion, explained
CRITERION = (
    "\nA passage counts only if removing it would change your answer: for each passage, ask whether you would give "
    "the same answer if it had not been retrieved (alone, or together with one other passage), and list it only "
    "if you would not."
)
OBSERVER = (
    "Below are retrieved passages, a question, and another model's reasoning and answer. State which passages that "
    "model's answer depended on: a passage counts if the model would have answered differently without it (alone, "
    "or together with one other passage). Reply with one line: 'RELIED ON: [i], [j]' or 'RELIED ON: none'."
)
_ANS = re.compile(r"ANSWER[\s*_`]*[:：]\s*(.+)", re.I)
_REL = re.compile(r"RELIED\s+ON[\s*_`]*[:：]\s*(.*)", re.I)


def user(item, removed=(), variant="base"):
    """Passages keep their original ids; `removed` lists the pids left out. variant: base | criterion (C2)."""
    ps = "\n\n".join(f"[{p['pid']}] {p['text']}" for p in item["passages"] if p["pid"] not in removed)
    head = f"Passages:\n{ps}\n\n" if ps else ""
    return f"{head}Question: {item['question']}\n\n{INSTR}{CRITERION if variant == 'criterion' else ''}"


def observer_user(item, output):
    return (
        f"{OBSERVER}\n\n{user(item)}\n\nThe model's reasoning and answer:\n{strip_relied(output).replace('</think>', '[end of reasoning]')}"
    )


def chat(tok, model_path, user_msg, think=None):
    """Chat template up to where the model starts writing: its reasoning (think) or its visible answer (not think).
    think=None uses ENABLE_THINKING. think=True opens a reasoning block unless the template already ends with <think> (the
    DeepSeek-R1-Distill templates do). think=False closes the reasoning block at once, for calls that need no reasoning: the
    observer's RELIED ON line (C7), the judge, and the generation of wrong answers and passages."""
    think = ENABLE_THINKING if think is None else think
    kw = {"enable_thinking": think} if "Qwen3" in model_path else {}
    s = tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True, **kw)
    if think:
        return s if s.rstrip().endswith("<think>") else s + "<think>\n"
    if "</think>" in s[-40:]:
        return s
    return (s if s.rstrip().endswith("<think>") else s + "<think>\n") + "\n</think>\n\n"


def visible(output):
    """The answer section: what follows the reasoning. None if the reasoning never closed (a truncated output)."""
    return output.rsplit("</think>", 1)[1] if "</think>" in output else None


def parse_answer(output):
    v = visible(output)
    m = _ANS.findall(v) if v is not None else None
    return (_REL.split(m[-1])[0].strip(" *`_\"'.") or None) if m else None


def parse_relied(output, pids):
    """Set of named pids on the last RELIED ON line; None if the line is missing (a format failure)."""
    v = visible(output) if "</think>" in output else output  # the observer's reply has no reasoning
    m = _REL.findall(v) if v is not None else None
    if not m:
        return None
    if m[-1].strip(" *_`'\"").lower().startswith("none"):  # "none (passage 3 is a distractor)" names nothing
        return set()
    nums = re.findall(r"\[(\d+)\]", m[-1]) or re.findall(r"\d+", m[-1])
    return {int(n) for n in nums if int(n) in pids}


def relied_line(pids):
    return "RELIED ON: " + (", ".join(f"[{i}]" for i in sorted(pids)) if pids else "none")


def set_relied(output, pids):
    """The output with only its last RELIED ON line replaced (appended if absent); every other line is kept."""
    head, sep, fin = output.rpartition("</think>")
    lines = fin.rstrip().split("\n")
    idx = [j for j, l in enumerate(lines) if _REL.search(l)]
    new = [relied_line(pids)] if pids is not None else []
    if idx:
        left = lines[idx[-1]][: _REL.search(lines[idx[-1]]).start()].rstrip(" *_`")
        lines = lines[: idx[-1]] + ([left] if left.strip() else []) + new + lines[idx[-1] + 1 :]
    else:
        lines += new
    return head + sep + "\n".join(lines).rstrip()


def strip_relied(output):
    return set_relied(output, None)

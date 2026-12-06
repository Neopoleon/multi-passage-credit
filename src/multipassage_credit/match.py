"""Answer matching: normalized exact match (for multiple choice: the same set of option letters), then an LLM judge for
the pairs it leaves undecided (config: labeling.answer_match).
Gold answers are never used here: influence labels compare the model's own answers with each other."""

import re
import string

JUDGE = (
    "Question: {q}\nAnswer A: {a}\nAnswer B: {b}\nDo A and B give the same answer to the question (the same entity, "
    "name, option or value, allowing different wording)? Reply with one word: yes or no."
)
_LEAD = {"a", "an", "the", "in", "on", "at", "by", "of", "about", "around"}


def normalize(s):
    """Lowercase, '1,889' -> '1889', punctuation to spaces, articles dropped, leading 'in' / 'the' / ... dropped."""
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(s).lower())
    w = "".join(c if c not in string.punctuation else " " for c in s).split()
    w = [x for x in w if x not in ("a", "an", "the")] or w  # the option letter "A" alone is an answer, not an article
    while len(w) > 1 and w[0] in _LEAD:
        w = w[1:]
    return " ".join(w)


def exact(a, b):
    return a is not None and b is not None and normalize(a) == normalize(b)


def pair_key(qid, a, b):
    return qid + " :: " + " || ".join(sorted((normalize(a), normalize(b))))


_FILL = {"and", "or", "option", "options", "answer", "answers", "both"}


def letters(answer, item):
    """The set of options a multiple-choice answer names, or None if it cannot be read: the answer is only letters
    ("B", "A, C", "B and C"), or carries a letter in "(B)" / "B." / "B:" form, or contains the text of an option."""
    L = "ABCDEFGHIJ"[: len(item["options"])]
    s, low = answer.strip(), set(L.lower())
    tok = re.findall(r"[A-Za-z0-9]+", s)
    if tok and all(t.lower() in low | _FILL for t in tok):
        return frozenset(t.upper() for t in tok if t.lower() in low) or None
    mark = re.findall(rf"\(([{L}])\)", s) or re.findall(rf"^\W*([{L}])\s*[.:)\-]", s)
    if mark:
        return frozenset(mark)
    t = f" {normalize(s)} "
    hit = {L[k]: normalize(o) for k, o in enumerate(item["options"]) if normalize(o) and f" {normalize(o)} " in t}
    hit = {k for k, o in hit.items() if not any(o != p and f" {o} " in f" {p} " for p in hit.values())}  # "city" inside "city hall"
    return frozenset(hit) or None


def decided(item, a, b):
    """True / False where no judge is needed: a normalized exact match, or both answers name options of a multiple-choice
    item (compared as sets of letters); None otherwise."""
    if exact(a, b):
        return True
    if item.get("type") == "mc":
        x, y = letters(a, item), letters(b, item)
        if x and y:
            return x == y
    return None


def same(item, a, b, judged):
    """True / False; None if an answer is missing (format failure) or the pair is undecided and has no judgment yet."""
    if a is None or b is None:
        return None
    d = decided(item, a, b)
    return judged.get(pair_key(item["id"], a, b)) if d is None else d


def judge_prompt(question, a, b):
    return JUDGE.format(q=question, a=a[:200], b=b[:200])


def judge_parse(text):
    return text.strip().lower().startswith("yes")


def correct(answer, item):
    """Answer accuracy against gold (reporting only; never an input to influence labels). Multiple choice items
    (item['type'] == 'mc', gold = [option text, letter]): the letter, or the option's text; open items: a gold alias."""
    if answer is None:
        return False
    a = f" {normalize(answer)} "
    if item.get("type") == "mc":  # the letter is read from the raw answer: "A", "(A)", "A. Paris"
        text, m = item["gold"][0], re.match(r"\W*([A-Za-z])\b", answer.strip())
        return bool(m and m.group(1).upper() == item["gold"][1].upper()) or f" {normalize(text)} " in a
    return any(f" {normalize(g)} " == a or (len(normalize(g)) > 3 and f" {normalize(g)} " in a) for g in item["gold"])

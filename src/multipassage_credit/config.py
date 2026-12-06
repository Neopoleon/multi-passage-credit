"""Config (configs/base.yaml + explicitly named overrides), its hash, the stamp every output carries, paths, JSONL I/O."""

import copy
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess

import yaml

CODE = os.path.dirname(os.path.abspath(__file__))  # the package folder: configs/ and resources/ ship inside it
ROOT = os.path.abspath(os.environ.get("MULTIPASSAGE_CREDIT_ROOT", "runs"))  # data/ checkpoints/ preds/ results/ live here
RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
_cfg = None


def cfg():
    """base.yaml, then the yaml files named in CONFIG_OVERRIDES (comma list), then CONFIG_SET ('a.b=json,c.d=json'; a comma
    inside a json value does not start a new entry)."""
    global _cfg
    if _cfg is None:
        c = yaml.safe_load(open(os.path.join(CODE, "configs", "base.yaml")))
        for p in filter(None, os.environ.get("CONFIG_OVERRIDES", "").split(",")):
            _merge(c, yaml.safe_load(open(p if os.path.isabs(p) else os.path.join(CODE, p))))
        for kv in filter(None, re.split(r",+(?=[\w.]+=)|,+$", os.environ.get("CONFIG_SET", ""))):
            k, v = kv.split("=", 1)
            d = c
            for part in k.split(".")[:-1]:
                d = d[part]
            d[k.split(".")[-1]] = json.loads(v)
        _cfg = c
    return _cfg


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)


def config_hash():
    from . import prompts

    blob = json.dumps(dict(cfg(), enable_thinking=prompts.ENABLE_THINKING), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_commit():
    p = os.path.join(CODE, "VERSION")  # written by scripts/pack_bundle.sh: a bundle has no .git
    if os.path.exists(p):
        return open(p).read().strip()
    try:  # only in a checkout of this repository: an installed copy may sit inside another project's git tree
        git = lambda *a: subprocess.check_output(["git", "-C", CODE, "rev-parse", *a], stderr=subprocess.DEVNULL).decode().strip()
        if os.path.samefile(os.path.join(git("--show-toplevel"), "src", "multipassage_credit"), CODE):
            return git("--short", "HEAD")
    except Exception:
        pass
    return "uncommitted"


def stamp(seed=None, **extra):
    return dict(config_hash=config_hash(), git_commit=git_commit(), seed=cfg()["data"]["seed"] if seed is None else seed, **extra)


def path(*parts):
    p = os.path.join(ROOT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def read_jsonl(p):
    with gzip.open(p, "rt") if p.endswith(".gz") else open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def read_glob(pattern):
    return [r for p in sorted(glob.glob(pattern)) for r in read_jsonl(p)]


def write_atomic(p, text, seed=None, **extra):
    """Write a file via temp + rename, and its stamp (config hash, git commit, seed) to <file>.meta.json."""
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    for q, t in ((p, text), (p + ".meta.json", json.dumps(stamp(seed, **extra)))):
        tmp = f"{q}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(t)
        os.replace(tmp, q)


def write_jsonl(p, rows, seed=None, **extra):
    write_atomic(p, "".join(json.dumps(r) + "\n" for r in rows), seed, rows=len(rows), **extra)

"""Experiment 1c (v3): the SAME misspelled string fed in different segmentations, plus the plain typo baseline.

For every (word, typo) pair the typo string is segmented as
  canon       the tokenizer's own segmentation
  neutral     canon with ONE extra cut inside a token that is not shared with the clean word and is not the last one
              (control: cost of a non-canonical segmentation as such)
  break_last  only when canon keeps the clean word's last token: that token is cut in two (or merged with the previous
              one), so the last token is no longer shared; everything else is as in canon
  maxov       segmentation with more tokens of the clean word than canon (dynamic programme), when one exists
  minov       segmentation with NO token of the clean word, when canon shares at least one
Measured: read_L<l> - the model writes the CLEAN word from state l of the last token; agree0 / tf_agree - next-token
predictions equal to those after the clean word; nll_* - the true continuation.
Sources: word sets (whole / multi) with MulTypo typos and CAPS; natural typos (RUSpellRU, JFLEG) with canon only.
Usage: exp1_typo.py <model tag> [--limit N]   -> results/v3/exp1_typo_<name>.parquet
"""
import sys, time, argparse, random
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, TYPOS, jsonl_read, load_items, match, seg_search, extra_cut, merge_last

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--adapter", default=None); ap.add_argument("--name", default=None); ap.add_argument("--family", default=None)
ap.add_argument("--kinds", default="whole,multi,natural"); ap.add_argument("--segs", default="all"); ap.add_argument("--max-per", type=int, default=0)
ap.add_argument("--dtype", default="bfloat16")   # float32 is used for the full-precision check of results obtained on CUDA
args = ap.parse_args()
family = args.family or ("ruadapt" if args.tag == "ruadapt" else "qwen"); name = args.name or args.tag
lm = LM(args.tag, adapter=args.adapter, dtype=getattr(torch, args.dtype))
LAYERS = [l for l in [2, 4, 6, 8, 10, 12] if l < lm.NL]
kinds = args.kinds.split(",")
words = [w for w in jsonl_read(DATA / f"words_{family}.jsonl") if w["kind"] in kinds]
if "natural" in kinds:
    for it in load_items("items.jsonl", "natural"):
        if lm.context(it) is not None:
            words.append(dict(it, kind="natural", dev=0, id=100000 + it["id"], word_ids=lm.enc(" " + it["word"]), n_char=len(it["word"])))
if args.max_per:
    r0 = random.Random(5); keep = []
    for lang in ("en", "ru"):
        for k in kinds:
            g = [w for w in words if w["lang"] == lang and w["kind"] == k]; r0.shuffle(g); keep += g[:args.max_per]
    words = keep
if args.limit:
    words = [w for lang in ("en", "ru") for k in kinds for w in [x for x in words if x["lang"] == lang and x["kind"] == k][:args.limit]]
out_path = OUT / f"exp1_typo_{name}.parquet"
done = pd.read_parquet(out_path) if out_path.exists() and not args.limit else None
rows = [] if done is None else done.to_dict("records")
seen = set() if done is None else set(done.id)
todo = [w for w in words if w["id"] not in seen]
print(f"{name}: {len(words)} words, {len(todo)} to do, layers {LAYERS}", flush=True)

import json as _json
_real = {k: set(v) for k, v in _json.loads((DATA / "real_words.json").read_text(encoding="utf-8")).items()}   # built by precompute.py
def real_word(s, lang):
    return s in _real[lang]


def segmentations(w):
    c = w["word_ids"]; cs = set(c); rng = random.Random(w["id"]); out = [("clean", "clean", w["word"], c)]
    for t, s in w["variants"].items():
        canon = lm.enc(" " + s); out.append((t, "canon", s, canon))
        if t not in TYPOS or args.segs != "all":
            continue
        nt = extra_cut(lm, canon, c, "other", rng)
        if nt: out.append((t, "neutral", s, nt))
        if canon[-1] == c[-1]:
            bl = extra_cut(lm, canon, c, "last", rng) or merge_last(lm, canon, c)
            if bl: out.append((t, "break_last", s, bl))
        sh = len(set(canon) & cs)
        mx = seg_search(lm, s, c, "max")
        if mx and mx != canon and (len(set(mx) & cs) > sh or (mx[-1] == c[-1]) > (canon[-1] == c[-1])):
            out.append((t, "maxov", s, mx))
        if sh > 0:
            mn = seg_search(lm, s, c, "min")
            if mn: out.append((t, "minov", s, mn))
    return out


t0 = time.time(); CH = 4
for s0 in range(0, len(todo), CH):
    chunk = todo[s0:s0 + CH]; seqs, meta = [], []
    for w in chunk:
        pre, cont = lm.context(w)
        for (t, seg, s, ids) in segmentations(w):
            seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1)); meta.append((w, t, seg, s, ids))
    res = lm.run(seqs, layers=LAYERS)
    base = {m[0]["id"]: r for m, r in zip(meta, res) if m[2] == "clean"}
    for lang in ("en", "ru"):
        sel = [k for k, m in enumerate(meta) if m[0]["lang"] == lang]
        for a in range(0, len(sel), 12):
            sub = sel[a:a + 12]
            T = min(max(len(meta[k][0]["word_ids"]) for k in sub) + 4, 16)
            texts = lm.decode(lang, torch.stack([res[k]["hs"] for k in sub]), LAYERS, T)
            for k, tx in zip(sub, texts):
                w, t, seg, sv, ids = meta[k]; r = res[k]; b = base[w["id"]]; c = w["word_ids"]; n = min(len(r["top"]), len(b["top"]))
                row = dict(id=w["id"], lang=lang, kind=w["kind"], word=w["word"], passage=w["passage"], dev=w["dev"], ttype=t, seg=seg, typo=sv,
                           n_tok=len(ids), n_clean_tok=len(c), n_char=w["n_char"], last_same=float(ids[-1] == c[-1]),
                           n_shared=len(set(ids) & set(c)), jac=len(set(ids) & set(c)) / len(set(ids) | set(c)),
                           pieces="|".join(p.strip() for p in lm.pieces(ids)), real_word=float(seg != "clean" and real_word(sv, lang)),
                           agree0=float(r["top"][0] == b["top"][0]), tf_agree=float(np.mean([x == y for x, y in zip(r["top"][:n], b["top"][:n])])),
                           nll_first=r["nll"][0], nll_rest=float(np.sum(r["nll"][1:])), clean_nll_first=b["nll"][0], clean_nll_rest=float(np.sum(b["nll"][1:])),
                           n_cont=len(r["nll"]), cont_chars=len(w["cont"]), out_L6=tx[LAYERS.index(6)])
                for l, o in zip(LAYERS, tx):
                    row[f"read_L{l}"] = float(match(o, w["word"]))
                rows.append(row)
    if (s0 // CH) % 50 == 0:
        el = time.time() - t0
        print(f"  {s0 + len(chunk)}/{len(todo)}  {el:.0f}s  eta {el / (s0 + len(chunk)) * (len(todo) - s0 - len(chunk)) / 60:.0f} min", flush=True)
        if not args.limit:
            pd.DataFrame(rows).to_parquet(out_path, index=False)
df = pd.DataFrame(rows)
if not args.limit:
    df.to_parquet(out_path, index=False)
d = df[(df.dev == 0)] if not args.limit else df
d = d.assign(grp=np.where(d.seg == "clean", "clean", np.where(d.ttype.isin(TYPOS), "typo", d.ttype)))
print(d.groupby(["lang", "kind", "grp", "seg"]).agg(n=("id", "size"), tok=("n_tok", "mean"), last=("last_same", "mean"), L4=("read_L4", "mean"), L6=("read_L6", "mean"),
                                                    L8=("read_L8", "mean"), agree0=("agree0", "mean"), tf=("tf_agree", "mean")).round(3).to_string())
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_path}")

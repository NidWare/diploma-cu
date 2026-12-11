"""Experiment 1a (v3): CUT a whole-token word into pieces. Same model, same word, same context; only the segmentation changes.

Conditions for every word that is ONE token: whole | split2 | split3 (exactly 2 / 3 single-token pieces, random cut) |
morph (cut at the stem|ending boundary, where both parts are tokens) | rand (another whole-token word: specificity control).
Measured for each condition:
  read_L<l>  the model writes the word when it is given only the state l of the word's last token (Patchscopes), l in LAYERS
  agree0     the next-token prediction is the same as with the whole word;  tf_agree: the same over the next 12 tokens
  nll_*      -log p of the true continuation (first token / the rest)
Control per word: copy_ok - the model copies the word when it is given as text in the same prompt.
Usage: exp1_split.py <model tag> [--limit N]   -> results/v3/exp1_split_<tag>.parquet
"""
import sys, time, argparse
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, jsonl_read, match

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--adapter", default=None); ap.add_argument("--name", default=None); ap.add_argument("--family", default=None)
ap.add_argument("--kinds", default="whole"); ap.add_argument("--max-per", type=int, default=0)
args = ap.parse_args()
family = args.family or ("ruadapt" if args.tag == "ruadapt" else "qwen")
name = args.name or args.tag
lm = LM(args.tag, adapter=args.adapter)
LAYERS = [l for l in [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16] if l < lm.NL]
words = [w for w in jsonl_read(DATA / f"words_{family}.jsonl") if w["kind"] in args.kinds.split(",")]
if args.max_per:      # random subsample of test words (used when many models are compared)
    import random
    r0 = random.Random(3); keep = []
    for lang in ("en", "ru"):
        g = [w for w in words if w["lang"] == lang and not w["dev"]]; r0.shuffle(g); keep += g[:args.max_per]
    words = keep
if args.limit:
    words = [w for lang in ("en", "ru") for w in [x for x in words if x["lang"] == lang][:args.limit]]
out_path = OUT / f"exp1_split_{name}.parquet"
done = pd.read_parquet(out_path) if out_path.exists() and not args.limit else None
rows = [] if done is None else done.to_dict("records")
seen = set() if done is None else set(done.id)
todo = [w for w in words if w["id"] not in seen]
print(f"{name}: {len(words)} words, {len(todo)} to do, layers {LAYERS}", flush=True)
t0 = time.time(); CH = 8
for s in range(0, len(todo), CH):
    chunk = todo[s:s + CH]; seqs = []; meta = []
    for w in chunk:
        pre, cont = lm.context(w)
        conds = {"whole": w["word_ids"]}
        for c in ("split2", "split3", "morph"):
            if w.get(c):
                conds[c] = w[c]["ids"]
        conds["rand"] = lm.enc(" " + w["ctrl_rand"])
        for c, ids in conds.items():
            seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1)); meta.append((w, c, ids))
    res = lm.run(seqs, layers=LAYERS)
    base = {}
    for (w, c, ids), r in zip(meta, res):
        if c == "whole":
            base[w["id"]] = r
    copies = {}
    for lang in ("en", "ru"):
        ws = [w for w in chunk if w["lang"] == lang]
        if ws:
            copies.update({w["id"]: match(o, w["word"]) for w, o in zip(ws, lm.copy_control(lang, [w["word"] for w in ws], T=10))})
        sel = [k for k, (w, c, ids) in enumerate(meta) if w["lang"] == lang]
        for a in range(0, len(sel), 8):
            sub = sel[a:a + 8]
            T = min(max(len(meta[k][0]["word_ids"]) for k in sub) + 7, 16)
            texts = lm.decode(lang, torch.stack([res[k]["hs"] for k in sub]), LAYERS, T)
            for k, tx in zip(sub, texts):
                w, c, ids = meta[k]; r = res[k]; b = base[w["id"]]; n = min(len(r["top"]), len(b["top"]))
                row = dict(id=w["id"], lang=lang, word=w["word"], passage=w["passage"], dev=w["dev"], kind=w["kind"], cond=c,
                           n_tok=len(ids), n_char=w["n_char"], pieces="|".join(p.strip() for p in lm.pieces(ids)),
                           agree0=float(r["top"][0] == b["top"][0]), tf_agree=float(np.mean([x == y for x, y in zip(r["top"][:n], b["top"][:n])])),
                           nll_first=r["nll"][0], nll_rest=float(np.sum(r["nll"][1:])), n_cont=len(r["nll"]), cont_chars=len(w["cont"]),
                           copy_ok=float(copies[w["id"]]), out_L4=tx[LAYERS.index(4)], out_L6=tx[LAYERS.index(6)])
                for l, t in zip(LAYERS, tx):
                    row[f"read_L{l}"] = float(match(t, w["word"]))
                rows.append(row)
    if (s // CH) % 25 == 0:
        el = time.time() - t0
        print(f"  {s + len(chunk)}/{len(todo)}  {el:.0f}s  eta {el / (s + len(chunk)) * (len(todo) - s - len(chunk)) / 60:.0f} min", flush=True)
        if not args.limit:
            pd.DataFrame(rows).to_parquet(out_path, index=False)
df = pd.DataFrame(rows)
if not args.limit:
    df.to_parquet(out_path, index=False)
d = df[df.dev == 0] if not args.limit else df
print(d.groupby(["lang", "cond"]).agg(n=("id", "size"), tok=("n_tok", "mean"), L2=("read_L2", "mean"), L4=("read_L4", "mean"), L6=("read_L6", "mean"),
                                       L8=("read_L8", "mean"), agree0=("agree0", "mean"), tf=("tf_agree", "mean"), copy=("copy_ok", "mean")).round(3).to_string())
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_path}")

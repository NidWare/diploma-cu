"""Training data for experiment 3 (v3): Russian Wikipedia paragraphs in two versions that differ ONLY in noise.

In every paragraph each eligible word (>= 4 Russian letters, preceded by a single space) is selected with probability P_SEL.
  clean version  the selected words are left as they are
  noise version  a selected word gets a keyboard typo (MulTypo, one edit) or, with equal probability, a random
                 non-canonical segmentation (one extra cut; a whole-token word becomes two pieces)
The tokens of the selected words are never used as TARGETS in either version, so the loss is computed on exactly the same
text positions; the only difference between the conditions is what the model reads at the selected words.
Usage: train_data.py <tokenizer tag> [--tokens 3200000] [--seed 0]
       -> data/v3/train_<tag>_s<seed>.pt  (lists of int32 arrays: clean, noise, mask_clean, mask_noise; plus a validation split)
"""
import sys, re, random, argparse, time
import numpy as np, torch
import pyarrow.parquet as pq
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_data import Typo
from v3.common import Tok, DATA, ROOT, TYPOS, splits

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--tokens", type=int, default=3_200_000)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--maxlen", type=int, default=256); ap.add_argument("--val", type=int, default=400)
args = ap.parse_args()
P_SEL = 0.15
lm = Tok(args.tag); rng = random.Random(args.seed); random.seed(args.seed)
typo = Typo("ru", rng)
WORD = re.compile(r"(?<=[^\s] )([А-Яа-яЁё]{4,})(?![А-Яа-яЁё\w\-’'])")
CYR = re.compile(r"[А-Яа-яЁё]")


def paragraphs():
    pf = pq.ParquetFile(ROOT / "data" / "corpus" / "ruwiki-00007.parquet")
    for b in pf.iter_batches(batch_size=500, columns=["text"]):
        for text in b.column("text").to_pylist():
            for p in text.split("\n"):
                p = p.strip()
                if 300 <= len(p) <= 1500 and len(CYR.findall(p)) / len(p) > 0.6 and "|" not in p and "{" not in p:
                    yield p


def recut(ids):
    """one extra cut inside a random token of the word (non-canonical segmentation of a correctly spelled word)"""
    strs = lm.pieces(ids); order = list(range(len(ids))); rng.shuffle(order)
    for k in order:
        s = strs[k]; lead = s.startswith(" "); body = s[1:] if lead else s
        cuts = list(range(1, len(body))); rng.shuffle(cuts)
        for c in cuts:
            a, b = lm.single(body[:c], lead), lm.single(body[c:], False)
            if a is not None and b is not None:
                return ids[:k] + [a, b] + ids[k + 1:]
    return None


def noise_word(w):
    canon = lm.enc(" " + w)
    if rng.random() < 0.5:
        v = typo(w, rng.choice(TYPOS))
        if v is not None:
            return lm.enc(" " + v), "typo"
    r = recut(canon)
    return (r, "recut") if r is not None else (None, None)


def build(p):
    """returns (clean ids, noise ids, clean mask, noise mask) or None"""
    c_ids, n_ids, c_m, n_m = [], [], [], []; pos = 0; kinds = []
    for m in WORD.finditer(p):
        if rng.random() >= P_SEL:
            continue
        w = m.group(1); span = p[pos:m.start() - 1]            # text before the space that precedes the word
        nz, kind = noise_word(w)
        if nz is None:
            continue
        s_ids = lm.enc(span); cw = lm.enc(" " + w)
        if len(c_ids) + len(s_ids) + len(cw) > args.maxlen or len(n_ids) + len(s_ids) + len(nz) > args.maxlen:
            break
        c_ids += s_ids + cw; c_m += [1] * len(s_ids) + [0] * len(cw)
        n_ids += s_ids + nz; n_m += [1] * len(s_ids) + [0] * len(nz)
        pos = m.end(); kinds.append(kind)
    else:
        tail = lm.enc(p[pos:]); room = args.maxlen - max(len(c_ids), len(n_ids)); tail = tail[:max(room, 0)]
        c_ids += tail; n_ids += tail; c_m += [1] * len(tail); n_m += [1] * len(tail)
    if len(c_ids) < 64 or not kinds:
        return None
    return c_ids, n_ids, c_m, n_m, kinds


t0 = time.time(); ex = []; tot = 0; bad = 0; kc = {"typo": 0, "recut": 0}
for p in paragraphs():
    full = lm.enc(p)
    r = build(p)
    if r is None:
        continue
    if r[0] != full[:len(r[0])]:          # piecewise encoding must equal the encoding of the paragraph
        bad += 1; continue
    ex.append(r[:4]); tot += len(r[0])
    for k in r[4]: kc[k] += 1
    if tot >= args.tokens + args.val * 200:
        break
rng.shuffle(ex)
val, train = ex[:args.val], ex[args.val:]
pack = lambda lst, j: [np.asarray(e[j], dtype=np.int32) for e in lst]
out = dict(train=dict(clean=pack(train, 0), noise=pack(train, 1), mask_clean=pack(train, 2), mask_noise=pack(train, 3)),
           val=dict(clean=pack(val, 0), noise=pack(val, 1), mask_clean=pack(val, 2), mask_noise=pack(val, 3)),
           meta=dict(tag=args.tag, seed=args.seed, p_sel=P_SEL, maxlen=args.maxlen, noise_counts=kc))
torch.save(out, DATA / f"train_{args.tag}_s{args.seed}.pt")
nc = sum(len(e[0]) for e in train); nn = sum(len(e[1]) for e in train); tg = sum(sum(e[2]) for e in train)
print(f"{args.tag}: {len(train)} train / {len(val)} val paragraphs; tokens clean {nc} noise {nn}; target positions {tg} ({tg / nc:.1%} of clean tokens); "
      f"noised words {kc}; dropped for encoding mismatch {bad}; {time.time() - t0:.0f}s")
i = 0; e = train[0]
print("clean :", lm.tok.decode(e[0][:60]).replace("\n", " "))
print("noise :", lm.tok.decode(e[1][:60]).replace("\n", " "))

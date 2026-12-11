"""Experiment 2 (v3): activation patching. The state of the word's LAST token at one place in the network is replaced.

Two runs of the same sentence: clean (word spelled correctly) and corrupted (typo / CAPS / natural error, canonical tokens).
  denoising  corrupted run, state l of the word's last token := the state from the clean run        (l in PL)
  noising    clean run,     state l of the word's last token := the state from the corrupted run    (l in NLAY)
  dose       corrupted run, state := (1 - a) * corrupted + a * clean at states DOSE_L, a in ALPHAS
Outcome for every patched run: -log p of the true continuation, separately for the FIRST token after the word (read
directly from the patched position) and for the REST (positions that must look back at the word), and whether the
next-token prediction equals the clean run's. Shares of the damage that come back are computed in analyze3.py.
Usage: exp2_patch.py <model tag> [--limit N] [--max-per 600]   -> results/v3/exp2_patch_<name>.parquet
"""
import sys, time, argparse, random
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, jsonl_read, load_items

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--adapter", default=None); ap.add_argument("--name", default=None); ap.add_argument("--family", default=None)
ap.add_argument("--max-per", type=int, default=600); ap.add_argument("--dtype", default="auto"); ap.add_argument("--ttypes", default="typo_replace,typo_transpose,case_upper,natural")
ap.add_argument("--kinds", default="whole,multi,natural")
args = ap.parse_args()
family = args.family or ("ruadapt" if args.tag == "ruadapt" else "qwen"); name = args.name or args.tag
from v3.common import DEV as _DEV
_dt = {"auto": torch.float32 if _DEV == "cuda" else torch.bfloat16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
lm = LM(args.tag, adapter=args.adapter, dtype=_dt); print(f"device {_DEV}, dtype {_dt}", flush=True)
PL = [l for l in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26] if l < lm.NL]
NLAY = [l for l in [0, 2, 4, 6, 8, 12, 16, 20, 24] if l < lm.NL]
DOSE_L = [4, 8, 12]; ALPHAS = [0.25, 0.5, 0.75]; MAXC = 20
kinds = args.kinds.split(","); ttypes = args.ttypes.split(",")
words = [w for w in jsonl_read(DATA / f"words_{family}.jsonl") if w["kind"] in kinds and not w["dev"]]
if "natural" in kinds:
    for it in load_items("items.jsonl", "natural"):
        if lm.context(it) is not None:
            words.append(dict(it, kind="natural", dev=0, id=100000 + it["id"], word_ids=lm.enc(" " + it["word"])))
r0 = random.Random(7); keep = []
for lang in ("en", "ru"):
    for k in kinds:
        g = [w for w in words if w["lang"] == lang and w["kind"] == k]; r0.shuffle(g)
        keep += g[:(args.limit or (args.max_per if k != "natural" else 10 ** 6))]
words = keep
out_path = OUT / f"exp2_patch_{name}.parquet"
done = pd.read_parquet(out_path) if out_path.exists() and not args.limit else None
rows = [] if done is None else done.to_dict("records")
seen = set() if done is None else set(done.id)
todo = [w for w in words if w["id"] not in seen]
print(f"{name}: {len(words)} words, {len(todo)} to do; denoise states {PL}; noise states {NLAY}", flush=True)
cosf = torch.nn.functional.cosine_similarity


def split_nll(r):
    return float(r["nll"][0]), float(np.sum(r["nll"][1:]))


t0 = time.time(); CH = 4; checked = 0
for s0 in range(0, len(todo), CH):
    chunk = todo[s0:s0 + CH]; seqs, meta = [], []
    for w in chunk:
        pre, cont = lm.context(w); c = w["word_ids"]
        seqs.append(dict(ids=pre + c + cont, last=len(pre) + len(c) - 1)); meta.append((w, "clean", w["word"], c))
        for t in ttypes:
            if t in w["variants"]:
                ids = lm.enc(" " + w["variants"][t])
                seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1)); meta.append((w, t, w["variants"][t], ids))
    res = lm.run(seqs, layers=PL, max_cont=MAXC)
    cl = {m[0]["id"]: (q, r) for m, q, r in zip(meta, seqs, res) if m[1] == "clean"}
    pseqs, pmeta = [], []
    for (w, t, sv, ids), q, r in zip(meta, seqs, res):
        if t == "clean":
            continue
        qc, rc = cl[w["id"]]; hc = dict(zip(PL, rc["hs"])); ht = dict(zip(PL, r["hs"])); key = (w["id"], t)
        for l in PL:
            pseqs.append(dict(ids=q["ids"], last=q["last"], patch=(l, q["last"], hc[l]))); pmeta.append((key, "den", l, None))
        for l in NLAY:
            pseqs.append(dict(ids=qc["ids"], last=qc["last"], patch=(l, qc["last"], ht[l]))); pmeta.append((key, "noi", l, None))
        for l in DOSE_L:
            for a in ALPHAS:
                mix = (1 - a) * ht[l].float() + a * hc[l].float()
                pseqs.append(dict(ids=q["ids"], last=q["last"], patch=(l, q["last"], mix))); pmeta.append((key, "dose", l, float(cosf(mix, hc[l].float(), dim=0))))
        if checked < 3:   # sanity: a run patched with its own states must not change
            own = [dict(ids=q["ids"], last=q["last"], patch=(l, q["last"], ht[l])) for l in PL]

            def pf(idx, S=own):
                by = {}
                for j, i in enumerate(idx):
                    l, pos, v = S[i]["patch"]; by.setdefault(l, []).append((j, pos, v))
                for l, lst in by.items():
                    lm.set_patch(l, [x[0] for x in lst], [x[1] for x in lst], torch.stack([x[2] for x in lst]))
            chk = lm.run(own, bs=len(own), max_cont=MAXC, patch_fn=pf)
            dv = max(abs(float(np.sum(x["nll"])) - float(np.sum(r["nll"]))) for x in chk)
            print(f"  sanity: max |NLL change| when a run is patched with its own states = {dv:.4f}", flush=True)
            assert dv < 0.3, dv
            checked += 1

    def patch_fn(idx):
        by = {}
        for j, i in enumerate(idx):
            l, pos, v = pseqs[i]["patch"]; by.setdefault(l, []).append((j, pos, v))
        for l, lst in by.items():
            lm.set_patch(l, [x[0] for x in lst], [x[1] for x in lst], torch.stack([x[2] for x in lst]))
    pres = lm.run(pseqs, bs=64, max_cont=MAXC, patch_fn=patch_fn)
    agg = {}
    for (key, kind, l, extra), r in zip(pmeta, pres):
        f, rest = split_nll(r); agg.setdefault(key, {}).setdefault(kind, []).append((l, extra, f, rest, r["top"][0]))
    for (w, t, sv, ids), q, r in zip(meta, seqs, res):
        if t == "clean":
            continue
        qc, rc = cl[w["id"]]; c = w["word_ids"]; a = agg[(w["id"], t)]; cf, cr = split_nll(rc); tf_, tr = split_nll(r)
        rows.append(dict(id=w["id"], lang=w["lang"], kind=w["kind"], word=w["word"], passage=w["passage"], ttype=t, typo=sv,
                         n_tok_c=len(c), n_tok_t=len(ids), last_same=float(ids[-1] == c[-1]), n_shared=len(set(ids) & set(c)),
                         n_cont=len(r["nll"]), cont_chars=len(w["cont"]), c_first=cf, c_rest=cr, t_first=tf_, t_rest=tr,
                         agree0=float(r["top"][0] == rc["top"][0]),
                         den_first=[x[2] for x in a["den"]], den_rest=[x[3] for x in a["den"]], den_agree=[float(x[4] == rc["top"][0]) for x in a["den"]],
                         noi_first=[x[2] for x in a["noi"]], noi_rest=[x[3] for x in a["noi"]], noi_agree=[float(x[4] == rc["top"][0]) for x in a["noi"]],
                         dose_first=[x[2] for x in a["dose"]], dose_rest=[x[3] for x in a["dose"]], dose_agree=[float(x[4] == rc["top"][0]) for x in a["dose"]],
                         dose_cos=[x[1] for x in a["dose"]],
                         cos_ct=[float(cosf(dict(zip(PL, r["hs"]))[l].float(), dict(zip(PL, rc["hs"]))[l].float(), dim=0)) for l in DOSE_L]))
    if (s0 // CH) % 25 == 0:
        el = time.time() - t0
        print(f"  {s0 + len(chunk)}/{len(todo)} words  {el:.0f}s  eta {el / (s0 + len(chunk)) * (len(todo) - s0 - len(chunk)) / 60:.0f} min", flush=True)
        if not args.limit:
            pd.DataFrame(rows).to_parquet(out_path, index=False)
df = pd.DataFrame(rows)
df.attrs = {}
if not args.limit:
    df.to_parquet(out_path, index=False)
(OUT / f"exp2_patch_{name}.layers.json").write_text(__import__("json").dumps(dict(PL=PL, NLAY=NLAY, DOSE_L=DOSE_L, ALPHAS=ALPHAS, MAXC=MAXC)))
for lang in ("en", "ru"):
    d = df[(df.lang == lang) & df.ttype.str.startswith("typo")]
    if len(d):
        gap_r = (d.t_rest - d.c_rest).sum(); gap_f = (d.t_first - d.c_first).sum()
        print(lang, "typos n", len(d), "| restored REST by state:", [round(float((d.t_rest - d.den_rest.str[k]).sum() / gap_r), 2) for k in range(len(PL))])
        print(lang, "              | restored FIRST by state:", [round(float((d.t_first - d.den_first.str[k]).sum() / gap_f), 2) for k in range(len(PL))])
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_path}")

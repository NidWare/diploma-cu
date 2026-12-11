"""Cosine vs CKA on the same words: do the two metrics differ, and which one is more objective.

Words: whole-token test words (not dev) in their FLORES sentences, the same number N for English and Russian.
For every word the state of its last token is taken at states 0..NL-1 in four runs:
  clean   - the word as one token
  split2  - the same word cut into two tokens (as in experiment 1a)
  typo    - one MulTypo substitution typo (typo_replace), canonical tokenization (as in experiment 1c)
  other   - another whole-token word in the same place (control: same sentence, different word)
Metrics of similarity between the clean set X and a perturbed set Y (rows = words, d = 1536):
  cos_raw - mean over words of cos(x_i, y_i)
  cos_c   - the same after subtracting the mean clean vector of the layer (the variant used in the earlier version of the work)
  cka     - debiased linear CKA of X and Y (Kornblith et al. 2019; unbiased HSIC, Song et al. 2012)
Tests (written before looking at the numbers):
  T1 control: value for `other`, and margin perturbed - other
  T2 link to the model's output: the words are divided by the outcome measured in experiments 1a/1c
     (read from the vector by Patchscopes or not; extra loss on the true continuation above / below the median);
     z = (metric(good) - metric(bad) - mean_null) / sd_null, null = 1000 random relabelings with the same group sizes
  T3 one large coordinate: the metric after removing the 1 / 3 coordinates with the largest mean |value|
  T4 uncertainty: half-samples of passages (500), 2.5 and 97.5 percentiles
Usage: cka_vs_cos.py [tag]   (states cached in results/v3/states/; output results/v3/cka_vs_cos_<tag>.json and tables/)
"""
import sys, json, random, argparse
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import DATA, OUT, DEV, jsonl_read

ap = argparse.ArgumentParser(); ap.add_argument("tag", nargs="?", default="qwen"); ap.add_argument("--reps", type=int, default=500)
args = ap.parse_args()
TAG = args.tag; FAM = "ruadapt" if TAG == "ruadapt" else "qwen"
ST = OUT / "states"; ST.mkdir(exist_ok=True)
CACHE = ST / f"cka_states_{TAG}.npz"
CONDS = ("split2", "typo", "other")
LN2 = np.log(2)


# 1. states (model run once, then cached)
def collect():
    from v3.common import LM
    lm = LM(TAG, dtype=torch.float32)
    words = {}
    for lang in ("en", "ru"):
        ws = [w for w in jsonl_read(DATA / f"words_{FAM}.jsonl") if w["lang"] == lang and w["kind"] == "whole" and not w["dev"]
              and w.get("split2") and "typo_replace" in w["variants"] and lm.context(w) is not None]
        words[lang] = ws
    n = min(len(v) for v in words.values())
    out = {"layers": np.arange(lm.NL)}
    for lang, ws in words.items():
        random.Random(0).shuffle(ws); ws = sorted(ws[:n], key=lambda w: w["id"])
        f = {"clean": lambda w: w["word_ids"], "split2": lambda w: w["split2"]["ids"],
             "typo": lambda w: lm.enc(" " + w["variants"]["typo_replace"]), "other": lambda w: lm.enc(" " + w["ctrl_rand"])}
        for c, g in f.items():
            seqs = []
            for w in ws:
                pre, cont = lm.context(w); ids = g(w); seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1))
            r = lm.run(seqs, layers=list(range(lm.NL)), bs=16, max_cont=1)
            out[f"{lang}_{c}"] = np.stack([x["hs"].float().cpu().numpy() for x in r]).astype(np.float32)   # [n, L, d]
            print(lang, c, out[f"{lang}_{c}"].shape, flush=True)
        out[f"{lang}_id"] = np.array([w["id"] for w in ws]); out[f"{lang}_passage"] = np.array([w["passage"] for w in ws])
    np.savez(CACHE, **out)


if not CACHE.exists():
    collect()
Z = np.load(CACHE, allow_pickle=False)
LAY = Z["layers"].tolist()


# 2. metrics
def gram_c(X):
    X = X - X.mean(0); return X @ X.T


def hsic_u(K, L):
    n = K.shape[0]; K = K.copy(); L = L.copy(); np.fill_diagonal(K, 0); np.fill_diagonal(L, 0)
    s = K.sum() * L.sum() / ((n - 1) * (n - 2)) - 2 / (n - 2) * (K.sum(0) @ L.sum(1))
    return (np.sum(K * L) + s) / (n * (n - 3))


def cka_from_grams(K, L, idx=None):
    if idx is not None:
        K = K[np.ix_(idx, idx)]; L = L[np.ix_(idx, idx)]     # re-center the sub-Gram (same as centering the rows of the subset)
        K = K - K.mean(0) - K.mean(1)[:, None] + K.mean(); L = L - L.mean(0) - L.mean(1)[:, None] + L.mean()
    return float(hsic_u(K, L) / np.sqrt(max(hsic_u(K, K), 1e-30) * max(hsic_u(L, L), 1e-30)))


def cosines(X, Y, center=None):
    if center is not None:
        X = X - center; Y = Y - center
    return np.sum(X * Y, 1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(Y, axis=1) + 1e-12)


# 3. per-word outcomes from experiments 1a / 1c
sp = pd.read_parquet(OUT / f"exp1_split_{TAG}.parquet"); sp = sp[sp.dev == 0].copy()
sp["nll"] = sp.nll_first + sp.nll_rest
base = sp[sp.cond == "whole"].set_index("id")
sp["dbit"] = (sp.nll - sp.id.map(base.nll)) / LN2 / sp.n_cont.clip(lower=1)
sp = sp[sp.cond == "split2"].set_index("id")
ty = pd.read_parquet(OUT / f"exp1_typo_{TAG}.parquet"); ty = ty[(ty.dev == 0) & (ty.ttype == "typo_replace") & (ty.seg == "canon")].copy()
ty["dbit"] = ((ty.nll_first + ty.nll_rest) - (ty.clean_nll_first + ty.clean_nll_rest)) / LN2 / ty.n_cont.clip(lower=1)
ty = ty.drop_duplicates("id").set_index("id")
OUTC = {"split2": sp, "typo": ty}
READ_STATES = {"split2": [int(c[6:]) for c in sp.columns if c.startswith("read_L")], "typo": [int(c[6:]) for c in ty.columns if c.startswith("read_L")]}

rng = np.random.default_rng(0)
res = {"model": TAG, "layers": LAY, "n": {}, "curves": {}, "ci": {}, "outlier": {}, "link": {}, "outcome": {}}
rows_curve, rows_link = [], []
for lang in ("en", "ru"):
    ids = Z[f"{lang}_id"]; pas = Z[f"{lang}_passage"]; n = len(ids); res["n"][lang] = int(n)
    up = np.unique(pas); pidx = {p: np.where(pas == p)[0] for p in up}
    halves = []
    for _ in range(args.reps):
        sel = rng.permutation(len(up))[:len(up) // 2]; halves.append(np.concatenate([pidx[up[k]] for k in sel]))
    Xall = Z[f"{lang}_clean"]
    res["curves"][lang] = {}; res["ci"][lang] = {}; res["outlier"][lang] = {}
    G_clean = [gram_c(Xall[:, k].astype(np.float64)) for k in range(len(LAY))]
    mu = [Xall[:, k].astype(np.float64).mean(0) for k in range(len(LAY))]
    per_word = {}
    for c in CONDS:
        Y = Z[f"{lang}_{c}"]
        cur = {"cos_raw": [], "cos_c": [], "cka": []}; ci = {"cos_raw": [], "cos_c": [], "cka": []}; outl = {"cos_raw": [], "cos_c": [], "cka": []}
        per_word[c] = {"cos_raw": [], "cos_c": [], "G": []}
        for k in range(len(LAY)):
            X = Xall[:, k].astype(np.float64); Yk = Y[:, k].astype(np.float64)
            cr = cosines(X, Yk); cc = cosines(X, Yk, mu[k]); G = gram_c(Yk)
            per_word[c]["cos_raw"].append(cr); per_word[c]["cos_c"].append(cc); per_word[c]["G"].append(G)
            v = {"cos_raw": cr.mean(), "cos_c": cc.mean(), "cka": cka_from_grams(G_clean[k], G)}
            for m in v:
                cur[m].append(float(v[m]))
            hs = {"cos_raw": [cr[h].mean() for h in halves], "cos_c": [cc[h].mean() for h in halves],
                  "cka": [cka_from_grams(G_clean[k], G, h) for h in halves[:200]]}
            for m in hs:
                ci[m].append([float(np.percentile(hs[m], 2.5)), float(np.percentile(hs[m], 97.5))])
            # T3: drop the coordinates with the largest mean |value| of the clean vectors
            big = np.argsort(-np.abs(X).mean(0))
            o = {}
            for kk in (1, 3):
                keep = np.setdiff1d(np.arange(X.shape[1]), big[:kk]); Xs, Ys = X[:, keep], Yk[:, keep]
                o[kk] = {"cos_raw": float(cosines(Xs, Ys).mean()), "cos_c": float(cosines(Xs, Ys, Xs.mean(0)).mean()),
                         "cka": cka_from_grams(gram_c(Xs), gram_c(Ys))}
            o["top_ratio"] = float(np.abs(X).mean(0)[big[0]] / np.median(np.abs(X).mean(0)))
            o["top_dims"] = big[:3].tolist()
            for m in ("cos_raw", "cos_c", "cka"):
                outl[m].append({"drop1": o[1][m], "drop3": o[3][m]})
            outl.setdefault("top_ratio", []).append(o["top_ratio"]); outl.setdefault("top_dims", []).append(o["top_dims"])
            rows_curve.append(dict(lang=lang, cond=c, state=LAY[k], **{m: cur[m][-1] for m in cur},
                                   **{m + "_lo": ci[m][-1][0] for m in ci}, **{m + "_hi": ci[m][-1][1] for m in ci},
                                   **{m + "_drop1": outl[m][-1]["drop1"] for m in cur}, **{m + "_drop3": outl[m][-1]["drop3"] for m in cur},
                                   top_ratio=o["top_ratio"]))
        res["curves"][lang][c] = cur; res["ci"][lang][c] = ci; res["outlier"][lang][c] = outl
        print(lang, c, " ".join(f"L{LAY[k]}:{cur['cos_raw'][k]:.2f}/{cur['cos_c'][k]:.2f}/{cur['cka'][k]:.2f}" for k in (0, 2, 4, 6, 8, 12, 16, 20, 24, 27)), flush=True)

    # T2: link to the model's output
    res["link"][lang] = {}; res["outcome"][lang] = {}
    for c in ("split2", "typo"):
        oc = OUTC[c].reindex(ids)
        res["outcome"][lang][c] = {"read": {s: float(oc[f"read_L{s}"].mean()) for s in READ_STATES[c]}, "dbit": float(oc.dbit.mean())}
        labels = {f"read_L{s}": oc[f"read_L{s}"].to_numpy() for s in READ_STATES[c]}
        med = np.nanmedian(oc.dbit); labels["low_harm"] = np.where(oc.dbit.isna(), np.nan, (oc.dbit <= med).astype(float))
        res["link"][lang][c] = {}
        for lab, y in labels.items():
            ok = ~np.isnan(y); good = np.where(ok & (y == 1))[0]; bad = np.where(ok & (y == 0))[0]
            if min(len(good), len(bad)) < 30:
                continue
            states = [int(lab[6:])] if lab.startswith("read") else LAY
            for s in states:
                k = LAY.index(s); allidx = np.concatenate([good, bad]); ng = len(good)
                stat = {}
                for m in ("cos_raw", "cos_c", "cka"):
                    def diff(g, b, m=m):
                        if m == "cka":
                            return cka_from_grams(G_clean[k], per_word[c]["G"][k], g) - cka_from_grams(G_clean[k], per_word[c]["G"][k], b)
                        v = per_word[c][m][k]; return v[g].mean() - v[b].mean()
                    obs = diff(good, bad); null = []
                    for _ in range(300 if m == "cka" else 1000):
                        p = rng.permutation(allidx); null.append(diff(p[:ng], p[ng:]))
                    stat[m] = dict(diff=float(obs), z=float((obs - np.mean(null)) / (np.std(null) + 1e-12)),
                                   p=float((np.sum(np.abs(np.array(null) - np.mean(null)) >= abs(obs - np.mean(null))) + 1) / (len(null) + 1)))
                    if m != "cka":   # per-word ranking quality (only cosine has a value per word)
                        v = per_word[c][m][k]; a = v[good][:, None] > v[bad][None, :]; e = v[good][:, None] == v[bad][None, :]
                        stat[m]["auc"] = float(a.mean() + 0.5 * e.mean())
                res["link"][lang][c].setdefault(lab, {})[s] = dict(n_good=int(len(good)), n_bad=int(len(bad)), **stat)
                rows_link.append(dict(lang=lang, cond=c, outcome=lab, state=s, n_good=len(good), n_bad=len(bad),
                                      **{f"{m}_diff": stat[m]["diff"] for m in stat}, **{f"{m}_z": stat[m]["z"] for m in stat},
                                      **{f"{m}_p": stat[m]["p"] for m in stat}, cos_raw_auc=stat["cos_raw"]["auc"], cos_c_auc=stat["cos_c"]["auc"]))
        print(lang, c, "link done", flush=True)

(OUT / f"cka_vs_cos_{TAG}.json").write_text(json.dumps(res, indent=1))
TAB = OUT / "tables"; TAB.mkdir(exist_ok=True)
pd.DataFrame(rows_curve).to_csv(TAB / f"cka_cos_curves_{TAG}.csv", index=False)
pd.DataFrame(rows_link).to_csv(TAB / f"cka_cos_link_{TAG}.csv", index=False)
print("saved")

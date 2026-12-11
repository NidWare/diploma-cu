"""Representational similarity by CKA (Kornblith et al., 2019), debiased estimator (Song et al., 2012; Nguyen et al., 2021).
For each language: N whole-token test words in their FLORES sentences. Matrix X = states of the word's last token over the
N words (one row per word) in the clean run; Y = the same rows when the word is (a) cut into two pieces, (b) misspelled
(MulTypo, one edit), (c) replaced by another word (control: CKA expected near 0). CKA(X, Y) per layer: 1 = the set of
vectors keeps its geometry, 0 = no relation. Same N for both languages.
Usage: cka.py <model tag> [--n 500]  -> results/v3/cka_<tag>.json
"""
import sys, json, random, argparse
import numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, DEV, jsonl_read
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--n", type=int, default=500); args = ap.parse_args()
lm = LM(args.tag, dtype=torch.float32 if DEV == "cuda" else torch.bfloat16)
LAY = [l for l in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24) if l < lm.NL] + [lm.NL - 1]


def ucka(X, Y):
    """debiased linear CKA of two [n, d] matrices"""
    def hsic(K, L):
        n = K.shape[0]; K = K.copy(); L = L.copy(); np.fill_diagonal(K, 0); np.fill_diagonal(L, 0)
        one = np.ones(n)
        return (np.sum(K * L) + one @ K @ one * (one @ L @ one) / ((n - 1) * (n - 2)) - 2 / (n - 2) * (one @ K @ (L @ one))) / (n * (n - 3))
    X = X - X.mean(0); Y = Y - Y.mean(0); K, L = X @ X.T, Y @ Y.T
    return float(hsic(K, L) / np.sqrt(hsic(K, K) * hsic(L, L)))


res = {"model": args.tag, "n": args.n, "layers": LAY, "cka": {}}
fam = "ruadapt" if args.tag == "ruadapt" else "qwen"
for lang in ("en", "ru"):
    ws = [w for w in jsonl_read(DATA / f"words_{fam}.jsonl") if w["lang"] == lang and w["kind"] == "whole" and not w["dev"] and w.get("split2")
          and "typo_replace" in w["variants"] and lm.context(w) is not None]
    random.Random(0).shuffle(ws); ws = ws[:args.n]
    conds = {"clean": lambda w: w["word_ids"], "split2": lambda w: w["split2"]["ids"], "typo": lambda w: lm.enc(" " + w["variants"]["typo_replace"]),
             "other_word": lambda w: lm.enc(" " + w["ctrl_rand"])}
    H = {}
    for c, f in conds.items():
        seqs = []
        for w in ws:
            pre, cont = lm.context(w); ids = f(w); seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1))
        r = lm.run(seqs, layers=LAY, bs=16, max_cont=1)
        H[c] = np.stack([x["hs"].float().cpu().numpy() for x in r]).astype(np.float64)   # [n, L, d]
    res["cka"][lang] = {c: [ucka(H["clean"][:, k], H[c][:, k]) for k in range(len(LAY))] for c in ("split2", "typo", "other_word")}
    res["cos"] = res.get("cos", {}); res["cos"][lang] = {c: [float(np.mean(np.sum((H["clean"][:, k] - H["clean"][:, k].mean(0)) * (H[c][:, k] - H["clean"][:, k].mean(0)), 1)
                       / (np.linalg.norm(H["clean"][:, k] - H["clean"][:, k].mean(0), axis=1) * np.linalg.norm(H[c][:, k] - H["clean"][:, k].mean(0), axis=1)))) for k in range(len(LAY))]
                       for c in ("split2", "typo", "other_word")}
    print(lang, len(ws), {c: " ".join(f"L{l}:{v:.2f}" for l, v in zip(LAY, res["cka"][lang][c])) for c in res["cka"][lang]}, flush=True)
(OUT / f"cka_{args.tag}.json").write_text(json.dumps(res, indent=1)); print("saved")

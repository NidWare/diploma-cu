"""Experiment 1b (v3): GLUE a multi-token word into ONE new token, without training.

The new token's input embedding is e_new(w) = A * mean_c h_L(w | c) + b: the state L of the word's last sub-token (mean over
three neutral contexts), mapped to embedding space by a ridge regression fitted on words that already are single tokens.
Same model, same word, same context; conditions: canon (the usual pieces) | merged (the single new token).
Measured: read_L<l> (the word is written from state l), agree0 / tf_agree with the canon run, loss on the true continuation.
Usage: exp1_merge.py <model tag> [--limit N] [--src-layer 10]   -> results/v3/exp1_merge_<name>.parquet
"""
import sys, time, argparse, random, re
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, DEV, jsonl_read, match

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--src-layer", type=int, default=10)
ap.add_argument("--name", default=None)
args = ap.parse_args(); name = args.name or args.tag
lm = LM(args.tag); model, tok = lm.model, lm.tok
LAYERS = [l for l in [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16] if l < lm.NL]; SL = args.src_layer
CTX = {"ru": ["Вчера я вспомнил слово", "Вот короткая заметка:", "Мой друг недавно написал:"],
       "en": ["Yesterday I remembered the word", "Here is a short note:", "My friend recently wrote:"]}
CYR = re.compile(r"^[А-Яа-яЁё]{3,}$"); LAT = re.compile(r"^[A-Za-z]{3,}$")


def neutral_state(words, lang):
    """mean over neutral contexts of state SL at the last sub-token of ' w'"""
    acc = np.zeros((len(words), lm.H), dtype=np.float64)
    for c in CTX[lang]:
        pre = lm.enc(c); seqs = [dict(ids=pre + lm.enc(" " + w), last=len(pre) + len(lm.enc(" " + w)) - 1) for w in words]
        for s in range(0, len(seqs), 256):
            r = lm.run(seqs[s:s + 256], layers=[SL], bs=64)
            acc[s:s + len(r)] += np.stack([x["hs"][0].float().cpu().numpy() for x in r]) / len(CTX[lang])
    return acc


V = model.get_input_embeddings().weight.shape[0]
E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
train = {"ru": [], "en": []}
for t, i in tok.get_vocab().items():
    s = tok.convert_tokens_to_string([t])
    if s.startswith(" ") and lm.enc(s) == [i]:
        w = s[1:]
        if CYR.match(w): train["ru"].append((w, i))
        elif LAT.match(w) and w.islower(): train["en"].append((w, i))
rng = random.Random(0)
for k in train: rng.shuffle(train[k])
tr = {"ru": train["ru"][:3000], "en": train["en"][:2000]}
X = np.vstack([neutral_state([w for w, _ in tr[l]], l) for l in ("ru", "en")]); Y = np.vstack([E[[i for _, i in tr[l]]] for l in ("ru", "en")])
Xb = np.hstack([X, np.ones((len(X), 1))]); lam = 1e-2 * np.trace(X.T @ X) / X.shape[1]
perm = np.random.default_rng(0).permutation(len(X)); cut = int(0.9 * len(X))
def fit(idx):
    A = Xb[idx].T @ Xb[idx] + lam * np.eye(Xb.shape[1]); A[-1, -1] -= lam
    return np.linalg.solve(A, Xb[idx].T @ Y[idx])
P = Xb[perm[cut:]] @ fit(perm[:cut]); T_ = Y[perm[cut:]]
held = float(((P * T_).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T_, axis=1))).mean())
W = fit(np.arange(len(X)))
print(f"{name}: map from state {SL} fitted on {len(X)} single-token words; held-out cosine with the true embedding {held:.3f}", flush=True)

words = [w for w in jsonl_read(DATA / "words_qwen.jsonl") if w["kind"] == "multi"]
if args.limit:
    words = [w for lang in ("en", "ru") for w in [x for x in words if x["lang"] == lang][:args.limit]]
newE = np.vstack([np.hstack([neutral_state([w["word"] for w in words if w["lang"] == l], l), np.ones((sum(w["lang"] == l for w in words), 1))]) @ W for l in ("en", "ru")])
order = [w for l in ("en", "ru") for w in words if w["lang"] == l]
model.resize_token_embeddings(V + len(newE), mean_resizing=False)
with torch.no_grad():
    model.get_input_embeddings().weight[V:] = torch.tensor(newE, dtype=model.get_input_embeddings().weight.dtype, device=DEV)
orig_head = model.lm_head
class Head(torch.nn.Module):          # the model may only OUTPUT tokens of the original vocabulary
    def forward(self, x):
        return orig_head(x)[..., :V]
model.lm_head = Head()
new_id = {w["id"]: V + k for k, w in enumerate(order)}

rows = []; t0 = time.time(); CH = 8
for s in range(0, len(order), CH):
    chunk = order[s:s + CH]; seqs, meta = [], []
    for w in chunk:
        pre, cont = lm.context(w)
        for c, ids in (("canon", w["word_ids"]), ("merged", [new_id[w["id"]]])):
            seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1)); meta.append((w, c, ids))
    res = lm.run(seqs, layers=LAYERS)
    base = {m[0]["id"]: r for m, r in zip(meta, res) if m[1] == "canon"}
    for lang in ("en", "ru"):
        sel = [k for k, m in enumerate(meta) if m[0]["lang"] == lang]
        for a in range(0, len(sel), 8):
            sub = sel[a:a + 8]; T = min(max(len(meta[k][0]["word_ids"]) for k in sub) + 4, 16)
            texts = lm.decode(lang, torch.stack([res[k]["hs"] for k in sub]), LAYERS, T)
            for k, tx in zip(sub, texts):
                w, c, ids = meta[k]; r = res[k]; b = base[w["id"]]; n = min(len(r["top"]), len(b["top"]))
                row = dict(id=w["id"], lang=lang, word=w["word"], passage=w["passage"], dev=w["dev"], cond=c, n_tok=len(ids), n_canon=len(w["word_ids"]),
                           agree0=float(r["top"][0] == b["top"][0]), tf_agree=float(np.mean([x == y for x, y in zip(r["top"][:n], b["top"][:n])])),
                           nll=float(np.sum(r["nll"])), canon_nll=float(np.sum(b["nll"])), n_cont=len(r["nll"]), out_L4=tx[LAYERS.index(4)])
                for l, o in zip(LAYERS, tx):
                    row[f"read_L{l}"] = float(match(o, w["word"]))
                rows.append(row)
    if (s // CH) % 25 == 0:
        print(f"  {s + len(chunk)}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df["heldout_cos"] = held
if not args.limit:
    df.to_parquet(OUT / f"exp1_merge_{name}.parquet", index=False)
d = df[df.dev == 0] if not args.limit else df
print(d.groupby(["lang", "cond"]).agg(n=("id", "size"), tok=("n_tok", "mean"), L2=("read_L2", "mean"), L4=("read_L4", "mean"), L6=("read_L6", "mean"), L8=("read_L8", "mean"),
                                       agree0=("agree0", "mean"), tf=("tf_agree", "mean"), dnll=("nll", "mean"), canon_nll=("canon_nll", "mean")).round(3).to_string())
print(f"done in {(time.time() - t0) / 60:.1f} min")

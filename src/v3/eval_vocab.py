"""Belebele for a model with OUR extended vocabulary (training-free, the construction of experiment 1b).

The N most frequent Russian word forms that the tokenizer splits (data/v3/vocab_words.json, built from Wikipedia by
vocab_words.py) become single new tokens. The input embedding of a new token is e_new(w) = A * mean_c h_L(w | c) + b:
state L of the word's last sub-token in three neutral contexts, mapped to the embedding space by a ridge regression
fitted on words that already are single tokens. No weight of the model is trained.
A prompt is split into the tokenizer's own pre-tokens; a pre-token " word" that has a new token is replaced by it, all
other pre-tokens keep their usual pieces (a misspelled word has no new token, exactly as with a re-trained tokenizer).
N = 0 is the unchanged model and must reproduce eval_tasks.py.
Usage: eval_vocab.py <model tag> [--sizes 0,1000,5000,20000] [--src-layer 10] [--n 450]
 -> results/v3/tasks_<tag>_vocab<N>.parquet and .json (same prompts as eval_tasks.py, plus token statistics)
"""
import sys, json, time, argparse, random, re, unicodedata
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, DEV, jsonl_read

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--sizes", default="0,1000,5000,20000"); ap.add_argument("--src-layer", type=int, default=10)
ap.add_argument("--n", type=int, default=450); ap.add_argument("--bs", type=int, default=8)
args = ap.parse_args(); sizes = [int(x) for x in args.sizes.split(",")]; SL = args.src_layer
lm = LM(args.tag); model, tok = lm.model, lm.tok
CTX = {"ru": ["Вчера я вспомнил слово", "Вот короткая заметка:", "Мой друг недавно написал:"],
       "en": ["Yesterday I remembered the word", "Here is a short note:", "My friend recently wrote:"]}
CYR = re.compile(r"^[А-Яа-яЁё]{3,}$"); LAT = re.compile(r"^[A-Za-z]{3,}$"); RUW = re.compile(r"^ ?[А-Яа-яЁё]+$")


def neutral_state(words, lang):
    acc = np.zeros((len(words), lm.H), dtype=np.float64)
    for c in CTX[lang]:
        pre = lm.enc(c); seqs = [dict(ids=pre + lm.enc(" " + w), last=len(pre) + len(lm.enc(" " + w)) - 1) for w in words]
        for s in range(0, len(seqs), 256):
            r = lm.run(seqs[s:s + 256], layers=[SL], bs=64)
            acc[s:s + len(r)] += np.stack([x["hs"][0].float().cpu().numpy() for x in r]) / len(CTX[lang])
    return acc


# the map "state SL -> input embedding", fitted on words that are single tokens (same as exp1_merge.py)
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
A = Xb.T @ Xb + lam * np.eye(Xb.shape[1]); A[-1, -1] -= lam
Wm = np.linalg.solve(A, Xb.T @ Y)

# new tokens
vocab = [w for w, _ in json.loads((DATA / "vocab_words.json").read_text(encoding="utf-8"))][:max(sizes)]
vocab = [w for w in vocab if len(lm.enc(" " + w)) >= 2]
t0 = time.time()
newE = np.hstack([neutral_state(vocab, "ru"), np.ones((len(vocab), 1))]) @ Wm
print(f"{args.tag}: map fitted on {len(X)} single-token words; {len(vocab)} new tokens built in {time.time() - t0:.0f}s", flush=True)
model.resize_token_embeddings(V + len(vocab), mean_resizing=False)
with torch.no_grad():
    model.get_input_embeddings().weight[V:] = torch.tensor(newE, dtype=model.get_input_embeddings().weight.dtype, device=DEV)
new_id = {" " + w: V + k for k, w in enumerate(vocab)}
pre_tok = tok.backend_tokenizer.pre_tokenizer


def encode(text, n_new):
    """returns ids, number of replaced words, number of Russian words, tokens spent on Russian words, ok flag"""
    text = unicodedata.normalize("NFC", text); full = tok(text, add_special_tokens=False)["input_ids"]
    ids, canon, rep, nw, wt = [], [], 0, 0, 0
    for _, (a, b) in pre_tok.pre_tokenize_str(text):
        piece = text[a:b]; c = lm.enc(piece); canon += c; k = new_id.get(piece)
        isw = bool(RUW.match(piece)) and len(piece.strip()) >= 1
        if k is not None and k < V + n_new:
            ids.append(k); rep += 1; nw += 1; wt += 1
        else:
            ids += c
            if isw: nw += 1; wt += len(c)
    if canon != full:                       # the pieces did not add up to the usual tokenization: keep the usual one
        return full, 0, nw, wt, False
    return ids, rep, nw, wt, True


prompts = [r for r in jsonl_read(DATA / "belebele_prompts.jsonl") if r["q"] < args.n]
choice_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in "ABCD"]
base_pred = None
for n_new in sizes:
    n_new = min(n_new, len(vocab)); rows = []; bad = 0
    for r in prompts:
        ids, rep, nw, wt, ok = encode(r["prompt"], n_new); bad += (not ok)
        rows.append(dict({k: v for k, v in r.items() if k != "prompt"}, ids=ids, n_tok=len(ids), n_replaced=rep, n_ru_words=nw, ru_word_tokens=wt))
    order = np.argsort([len(r["ids"]) for r in rows])
    with torch.no_grad():
        for s in range(0, len(rows), args.bs):
            idx = order[s:s + args.bs]; T = max(len(rows[i]["ids"]) for i in idx)
            inp = torch.full((len(idx), T), lm.pad); att = torch.zeros((len(idx), T), dtype=torch.long)
            for j, i in enumerate(idx):
                n = len(rows[i]["ids"]); inp[j, :n] = torch.tensor(rows[i]["ids"]); att[j, :n] = 1
            h = model.model(input_ids=inp.to(DEV), attention_mask=att.to(DEV)).last_hidden_state
            logits = model.lm_head(h[torch.arange(len(idx)), (att.sum(1) - 1).to(DEV)]).float()[:, choice_ids].cpu().numpy()
            for j, i in enumerate(idx):
                rows[i]["pred"] = int(logits[j].argmax())
    name = f"{args.tag}_vocab{n_new}"
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "ids"} for r in rows]); df["correct"] = (df.pred == df.gold).astype(int); df["model"] = name
    df.to_parquet(OUT / f"tasks_{name}.parquet", index=False)
    if n_new == 0: base_pred = df.pred.values
    ru = df[df.lang == "ru"]
    res = dict(name=name, n_new=n_new, src_layer=SL, belebele={f"{l}/{r}": float(v) for (l, r), v in df.groupby(["lang", "rate"]).correct.mean().round(4).items()},
               tokens_per_ru_word={str(r): float(g.ru_word_tokens.sum() / g.n_ru_words.sum()) for r, g in ru.groupby("rate")},
               share_ru_words_replaced={str(r): float(g.n_replaced.sum() / g.n_ru_words.sum()) for r, g in ru.groupby("rate")},
               prompt_tokens_ru={str(r): float(g.n_tok.mean()) for r, g in ru.groupby("rate")}, prompts_not_aligned=int(bad),
               same_answer_as_unchanged=None if base_pred is None else float((df.pred.values == base_pred).mean()))
    (OUT / f"tasks_{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)
print(f"done in {(time.time() - t0) / 60:.1f} min")

"""Task-level evaluation (v3) for a base model or a base model + adapter:
  Belebele reading comprehension (zero-shot, 4 options) with MulTypo typos in 0 / 30 / 50% of the words of the passage,
  and bits per character on clean FLORES passages (language-model quality on clean text).
Usage: eval_tasks.py <model tag> [--adapter DIR] [--name NAME] [--n 450]  -> results/v3/tasks_<name>.parquet, tasks_<name>.json
"""
import sys, json, time, argparse
import numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, DEV, jsonl_read

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--adapter", default=None); ap.add_argument("--name", default=None)
ap.add_argument("--n", type=int, default=450); ap.add_argument("--rates", default="0,0.3,0.5"); ap.add_argument("--bs", type=int, default=8)
args = ap.parse_args(); name = args.name or args.tag
lm = LM(args.tag, adapter=args.adapter, hooks=False); tok, model = lm.tok, lm.model
rates = [float(x) for x in args.rates.split(",")]
rows = [dict(r, ids=tok(r.pop("prompt"), add_special_tokens=False)["input_ids"]) for r in jsonl_read(DATA / "belebele_prompts.jsonl")
        if r["q"] < args.n and r["rate"] in rates]
choice_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in "ABCD"]
order = np.argsort([len(r["ids"]) for r in rows]); t0 = time.time()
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
        if (s // args.bs) % 100 == 0:
            print(f"  belebele {s + len(idx)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame([{k: v for k, v in r.items() if k != "ids"} for r in rows]); df["correct"] = (df.pred == df.gold).astype(int); df["model"] = name
df.to_parquet(OUT / f"tasks_{name}.parquet", index=False)

# bits per character on clean passages
bpc = {}
clean = jsonl_read(DATA / "flores_clean.jsonl")
with torch.no_grad():
    for lang in ("en", "ru"):
        nll = chars = 0
        for s in range(0, len(clean), 8):
            texts = [c[lang] for c in clean[s:s + 8]]
            enc = [tok(t, add_special_tokens=False)["input_ids"][:400] for t in texts]; T = max(map(len, enc))
            inp = torch.full((len(enc), T), lm.pad); att = torch.zeros((len(enc), T), dtype=torch.long)
            for j, e in enumerate(enc):
                inp[j, :len(e)] = torch.tensor(e); att[j, :len(e)] = 1
            lg = model(input_ids=inp.to(DEV), attention_mask=att.to(DEV)).logits.float()
            lp = torch.log_softmax(lg[:, :-1], -1).gather(2, inp[:, 1:, None].to(DEV)).squeeze(2)
            m = att[:, 1:].to(DEV).float()
            nll += float(-(lp * m).sum())
            chars += sum(len(tok.decode(e[1:])) for e in enc)
        bpc[lang] = nll / chars / np.log(2)
acc = df.groupby(["lang", "rate"]).correct.mean().round(4)
res = dict(name=name, bpc=bpc, belebele={f"{l}/{r}": float(v) for (l, r), v in acc.items()}, n=args.n)
(OUT / f"tasks_{name}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res)); print(f"done in {(time.time() - t0) / 60:.1f} min")

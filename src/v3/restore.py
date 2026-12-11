"""Word restoration (v3): an objective, input -> output test. The model sees a sentence in which one word is marked and
must write that word correctly (plain completion with the prompt fixed in data/v3/protocol.json).
Conditions: clean (the word is correct and must come back unchanged - the false-correction control), 4 MulTypo typos,
CAPS, natural errors (RUSpellRU / JFLEG).
Usage: restore.py <model tag> [--max-per 600] [--limit N]   -> results/v3/restore_<name>.parquet
"""
import sys, time, argparse, random
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, TYPOS, jsonl_read, load_items, match, norm, first_word, protocol

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--adapter", default=None); ap.add_argument("--name", default=None); ap.add_argument("--family", default=None)
ap.add_argument("--max-per", type=int, default=600); ap.add_argument("--kinds", default="whole,multi,natural")
args = ap.parse_args()
family = args.family or ("ruadapt" if args.tag == "ruadapt" else "qwen"); name = args.name or args.tag
P = protocol(); TPL = P["restore_prompt"]; marked = P["restore_variant"] == "R3"
lm = LM(args.tag, adapter=args.adapter, hooks=False)
kinds = args.kinds.split(",")
words = [w for w in jsonl_read(DATA / f"words_{family}.jsonl") if w["kind"] in kinds and not w["dev"]]
if "natural" in kinds:
    for it in load_items("items.jsonl", "natural"):
        if it["prefix"].endswith(" "):
            words.append(dict(it, kind="natural", dev=0, id=100000 + it["id"]))
r0 = random.Random(11); keep = []
for lang in ("en", "ru"):
    for k in kinds:
        g = [w for w in words if w["lang"] == lang and w["kind"] == k]; r0.shuffle(g)
        keep += g[:(args.limit or (args.max_per if k != "natural" else 10 ** 6))]
jobs = []
for w in keep:
    for cond in ["clean"] + [c for c in TYPOS + ["case_upper", "natural"] if c in w["variants"]]:
        v = w["word"] if cond == "clean" else w["variants"][cond]
        sent = (w["prefix"] + ("*" + v + "*" if marked else v) + w["cont"]).strip()
        jobs.append((w, cond, v, TPL[w["lang"]].format(sent=sent, w=v)))
print(f"{name}: {len(keep)} words, {len(jobs)} prompts, prompt variant {P['restore_variant']}", flush=True)
t0 = time.time(); outs = []
for s in range(0, len(jobs), 800):
    outs += lm.generate([j[3] for j in jobs[s:s + 800]])
    print(f"  {len(outs)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
rows = []
for (w, cond, v, _), o in zip(jobs, outs):
    line = o.split("\n")[0].strip()
    rows.append(dict(id=w["id"], lang=w["lang"], kind=w["kind"], word=w["word"], passage=w["passage"], cond=cond, given=v, out=line[:60],
                     ok=float(match(line, w["word"])), echo=float(norm(first_word(line)) == norm(v))))
df = pd.DataFrame(rows)
if not args.limit:
    df.to_parquet(OUT / f"restore_{name}.parquet", index=False)
df["grp"] = np.where(df.cond.isin(TYPOS), "typo", df.cond)
print(df.groupby(["lang", "kind", "grp"]).agg(n=("id", "size"), ok=("ok", "mean"), echo=("echo", "mean")).round(3).to_string())
print(f"done in {(time.time() - t0) / 60:.1f} min")

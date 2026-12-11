"""How much does the result of one and the same run depend on batch composition? (numerical noise of the device)
The same sequences are run in batches of 4 and of 32; reported: |difference| of the summed continuation NLL (nat) and
the share of identical next-token predictions. Usage: diag_batch_noise.py <model tag> <bfloat16|float32>
"""
import sys, json, random
import numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, OUT, jsonl_read
tag, dt = sys.argv[1], sys.argv[2]
lm = LM(tag, dtype=getattr(torch, dt)); fam = "ruadapt" if tag == "ruadapt" else "qwen"
words = [w for w in jsonl_read(DATA / f"words_{fam}.jsonl") if not w["dev"]]; random.Random(1).shuffle(words); seqs = []
for w in words[:256]:
    pre, cont = lm.context(w)
    for ids in (w["word_ids"], lm.enc(" " + w["variants"]["typo_replace"])):
        seqs.append(dict(ids=pre + ids + cont, last=len(pre) + len(ids) - 1))
a = lm.run(seqs, layers=[4], bs=4); b = lm.run(seqs, layers=[4], bs=32)
d = np.array([abs(float(np.sum(x["nll"])) - float(np.sum(y["nll"]))) for x, y in zip(a, b)]); tot = np.array([float(np.sum(x["nll"])) for x in a])
res = dict(model=tag, dtype=dt, n=len(seqs), mean_abs=float(d.mean()), p95=float(np.percentile(d, 95)), max=float(d.max()), mean_total_nll=float(tot.mean()),
           same_next_token=float(np.mean([x["top"][0] == y["top"][0] for x, y in zip(a, b)])))
(OUT / f"batch_noise_{tag}_{dt}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))

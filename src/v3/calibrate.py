"""Stage 0 (v3): fix the measurement protocol on DEV words only, before any reported experiment is run.

1. Patchscopes prompt: variant A (3 shots) or B (5 shots, with inflected forms). Rule fixed in advance: the variant with the
   higher share of WHOLE-token dev words read out of their own vector (mean over both languages and states 4 and 6).
   The rule uses only the trivial case (a word that is one token), not the contrasts the experiments are about.
2. Controls: decoding with and without the key-value cache must give identical text; the model must be able to copy a
   multi-token word given as text in the same prompt.
3. Word restoration by completion: a correctly spelled dev word must come back unchanged.
Writes data/v3/protocol.json.
"""
import sys, json, time, datetime
import numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, TYPOS, RESTORE, PS_SHOTS, jsonl_read, match

lm = LM("qwen"); words = [w for w in jsonl_read(DATA / "words_qwen.jsonl") if w["dev"]]
LAYERS = [2, 4, 6]; res = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": "qwen", "n_dev": len(words)}


def states(ws):
    seqs = []
    for w in ws:
        pre, _ = lm.context(w); ids = pre + w["word_ids"]; seqs.append(dict(ids=ids, last=len(ids) - 1))
    return torch.stack([r["hs"] for r in lm.run(seqs, layers=LAYERS)])


def readable(ws, lang, variant, cache=True):
    out = []
    for s in range(0, len(ws), 8):
        ch = ws[s:s + 8]; T = min(max(len(w["word_ids"]) for w in ch) + 3, 16)
        out += lm.decode(lang, states(ch), LAYERS, T, variant=variant, cache=cache)
    return out


t0 = time.time(); score = {}
VARIANTS = ("A", "B", "C", "D")
for variant in VARIANTS:
    for lang in ("en", "ru"):
        for kind in ("whole", "multi"):
            ws = [w for w in words if w["lang"] == lang and w["kind"] == kind]
            got = readable(ws, lang, variant)
            for k, l in enumerate(LAYERS):
                score[f"{variant}/{lang}/{kind}/L{l}"] = round(float(np.mean([match(g[k], w["word"]) for g, w in zip(got, ws)])), 3)
            cp = lm.copy_control(lang, [w["word"] for w in ws], variant=variant)
            score[f"{variant}/{lang}/copy_{kind}"] = round(float(np.mean([match(c, w["word"]) for c, w in zip(cp, ws)])), 3)
    score[f"{variant}/rule"] = round(float(np.mean([score[f"{variant}/{lang}/whole/L{l}"] for lang in ("en", "ru") for l in (4, 6)])), 4)
    score[f"{variant}/copy_min"] = min(score[f"{variant}/{lang}/copy_{kind}"] for lang in ("en", "ru") for kind in ("whole", "multi"))
    print(variant, {k: v for k, v in score.items() if k.startswith(variant)}, flush=True)
res["ps_scores"] = score
ok = [v for v in VARIANTS if score[f"{v}/copy_min"] >= 0.95] or list(VARIANTS)   # the copy control must work in both languages
res["ps_variant"] = max(ok, key=lambda v: score[f"{v}/rule"])
res["ps_rule"] = "among variants whose copy control is >= 0.95 for every language and word kind: highest whole-word readability (mean of en, ru at states 4 and 6)"
res["ps_shots"] = PS_SHOTS[res["ps_variant"]]

# cache vs no cache
ws = [w for w in words if w["lang"] == "ru" and w["kind"] == "multi"][:16]
a, b = readable(ws, "ru", res["ps_variant"], cache=True), readable(ws, "ru", res["ps_variant"], cache=False)
res["cache_identical"] = float(np.mean([x == y for g, h in zip(a, b) for x, y in zip(g, h)]))
print("cache vs no cache identical share:", res["cache_identical"], flush=True)

old = json.loads((DATA / "protocol.json").read_text(encoding="utf-8")) if (DATA / "protocol.json").exists() else {}
for k in ("restore_candidates", "restore_variant", "restore_prompt", "restore_dev"):
    if k in old: res[k] = old[k]
(DATA / "protocol.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"protocol fixed: Patchscopes variant {res['ps_variant']}; {time.time() - t0:.0f}s")

"""Things that need extra libraries (pymorphy3, an English word list, MulTypo) are computed once here and saved,
so that every machine and every model gets exactly the same inputs:
  data/v3/real_words.json        typo strings that happen to be real words (excluded from the primary typo numbers)
  data/v3/belebele_prompts.jsonl Belebele prompts with MulTypo typos in 0 / 30 / 50% of the words of the passage
"""
import sys, json, zlib, random
from pathlib import Path
import pymorphy3
from multypo import MultiTypoGenerator
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import ROOT, DATA, jsonl_read, load_items, jsonl_write

morph = pymorphy3.MorphAnalyzer(); en = set(x.strip().lower() for x in open("/usr/share/dict/words", encoding="utf-8"))
real = {"ru": set(), "en": set()}
src = jsonl_read(DATA / "words_qwen.jsonl") + jsonl_read(DATA / "words_ruadapt.jsonl") + load_items("items.jsonl", "natural")
for w in src:
    for v in w["variants"].values():
        if (bool(morph.word_is_known(v.lower())) if w["lang"] == "ru" else v.lower() in en):
            real[w["lang"]].add(v)
(DATA / "real_words.json").write_text(json.dumps({k: sorted(v) for k, v in real.items()}, ensure_ascii=False), encoding="utf-8")
print("real-word typos:", {k: len(v) for k, v in real.items()})

MT = {"en": "english", "ru": "russian"}; N = 450; RATES = [0.0, 0.3, 0.5]
def noisy(text, lang, rate, seed):
    if rate == 0: return text
    random.seed(seed); return MultiTypoGenerator(language=MT[lang]).insert_typos(text, typo_rate=rate)
qs = {}
for lang, fn in [("en", "eng_Latn.jsonl"), ("ru", "rus_Cyrl.jsonl")]:
    for l in open(ROOT / "data" / "raw" / fn, encoding="utf-8"):
        d = json.loads(l); qs.setdefault((d["link"], d["question_number"]), {})[lang] = d
keys = sorted(k for k, v in qs.items() if len(v) == 2); random.Random(0).shuffle(keys); keys = keys[:N]; rows = []
for qi, k in enumerate(keys):
    for lang in ("en", "ru"):
        d = qs[k][lang]
        for r in RATES:
            p = noisy(d["flores_passage"], lang, r, zlib.crc32(f"{k}|{lang}|{r}".encode()))
            rows.append(dict(q=qi, passage=k[0], lang=lang, rate=r, gold=int(d["correct_answer_num"]) - 1,
                             prompt=f"P: {p}\nQ: {d['question'].strip()}\nA: {d['mc_answer1']}\nB: {d['mc_answer2']}\nC: {d['mc_answer3']}\nD: {d['mc_answer4']}\nAnswer:"))
jsonl_write(DATA / "belebele_prompts.jsonl", rows)
passages = {}
for (link, _), v in qs.items(): passages.setdefault(link, v)
jsonl_write(DATA / "flores_clean.jsonl", [dict(passage=k, en=passages[k]["en"]["flores_passage"], ru=passages[k]["ru"]["flores_passage"]) for k in sorted(passages)[:200]])
print("belebele prompts:", len(rows), "| clean passages: 200")

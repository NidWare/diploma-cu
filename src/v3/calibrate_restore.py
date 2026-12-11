"""Stage 0b (v3): choose the word-restoration prompt on DEV words. Rule fixed in advance: the highest balanced score
= mean over languages of (share of correctly spelled words returned unchanged + share of typos restored) / 2."""
import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import LM, DATA, TYPOS, RESTORE, jsonl_read, match

CAND = {"R1": RESTORE,
 "R2": {  # two typo examples and two correct examples
  "ru": ("Напиши слово правильно. Если в слове нет ошибки, повтори его без изменений.\n\n"
         "Предложение: Мы пошли в магазн за хлебом.\nСлово: магазн\nПравильно: магазин\n\n"
         "Предложение: Вчера весь день шёл сильный дождь.\nСлово: дождь\nПравильно: дождь\n\n"
         "Предложение: Он купил новую книгу о космосе.\nСлово: книгу\nПравильно: книгу\n\n"
         "Предложение: Дети игарют во дворе после школы.\nСлово: игарют\nПравильно: играют\n\n"
         "Предложение: {sent}\nСлово: {w}\nПравильно:"),
  "en": ("Write the word correctly. If the word has no mistake, repeat it unchanged.\n\n"
         "Sentence: We went to the stroe to buy bread.\nWord: stroe\nCorrect: store\n\n"
         "Sentence: It rained heavily all day yesterday.\nWord: rained\nCorrect: rained\n\n"
         "Sentence: He bought a new book about space.\nWord: book\nCorrect: book\n\n"
         "Sentence: The children are plaiyng in the yard.\nWord: plaiyng\nCorrect: playing\n\n"
         "Sentence: {sent}\nWord: {w}\nCorrect:")},
 "R3": {  # same as R2 but the sentence is given with the word marked, to keep the word form tied to its place
  "ru": ("В каждом примере одно слово выделено звёздочками. Напиши это слово правильно. Если в нём нет ошибки, повтори его без изменений.\n\n"
         "Мы пошли в *магазн* за хлебом.\nПравильно: магазин\n\n"
         "Вчера весь день шёл сильный *дождь*.\nПравильно: дождь\n\n"
         "Он купил новую *книгу* о космосе.\nПравильно: книгу\n\n"
         "Дети *игарют* во дворе после школы.\nПравильно: играют\n\n"
         "{sent}\nПравильно:"),
  "en": ("In each example one word is marked with asterisks. Write this word correctly. If it has no mistake, repeat it unchanged.\n\n"
         "We went to the *stroe* to buy bread.\nCorrect: store\n\n"
         "It rained heavily all day *yesterday*.\nCorrect: yesterday\n\n"
         "He bought a new *book* about space.\nCorrect: book\n\n"
         "The children are *plaiyng* in the yard.\nCorrect: playing\n\n"
         "{sent}\nCorrect:")}}

lm = LM("qwen", hooks=False); words = [w for w in jsonl_read(DATA / "words_qwen.jsonl") if w["dev"]]; res = {}
for name, P in CAND.items():
    sc = []
    for lang in ("en", "ru"):
        ws = [w for w in words if w["lang"] == lang]; acc = {}
        for cond in ["clean"] + TYPOS:
            sel = [w for w in ws if cond == "clean" or cond in w["variants"]]
            vs = [w["word"] if cond == "clean" else w["variants"][cond] for w in sel]
            if name == "R3":
                prompts = [P[lang].format(sent=(w["prefix"] + "*" + v + "*" + w["cont"]).strip()) for w, v in zip(sel, vs)]
            else:
                prompts = [P[lang].format(sent=(w["prefix"] + v + w["cont"]).strip(), w=v) for w, v in zip(sel, vs)]
            outs = lm.generate(prompts)
            acc[cond] = float(np.mean([match(o.split("\n")[0], w["word"]) for o, w in zip(outs, sel)]))
        typo = float(np.mean([acc[c] for c in TYPOS])); sc.append((acc["clean"] + typo) / 2)
        res[f"{name}/{lang}"] = dict(clean=round(acc["clean"], 3), typo=round(typo, 3))
    res[f"{name}/balanced"] = round(float(np.mean(sc)), 4)
    print(name, {k: v for k, v in res.items() if k.startswith(name)}, flush=True)
best = max(CAND, key=lambda n: res[f"{n}/balanced"])
p = DATA / "protocol.json"; d = json.loads(p.read_text(encoding="utf-8"))
d["restore_candidates"] = res; d["restore_variant"] = best; d["restore_prompt"] = CAND[best]
p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print("restoration prompt fixed:", best)

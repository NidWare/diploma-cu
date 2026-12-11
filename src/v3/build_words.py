"""Word sets for experiment 1 (v3), built from the 488 parallel FLORES-200 passages.

For a tokenizer family (qwen / ruadapt) and each language:
  whole  - unique words (>= 4 letters, mid-sentence, preceded by a space) that are ONE token; up to N_MAX
  multi  - unique words that the tokenizer cuts into >= 2 tokens; up to N_MAX
Every word gets: its sentence context, one random split into exactly 2 and exactly 3 single-token pieces (whole words),
4 MulTypo typos + CAPS, a random control word of similar length, and a dev flag (10% of the words, by hash; used only
to fix the prompts in calibrate.py and excluded from all reported numbers).
Usage: build_words.py qwen|ruadapt
"""
import sys, json, random, zlib, re
from pathlib import Path
import snowballstemmer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_data import flores_passages, candidates, SENT_SPLIT, cut_cont, Typo, LETTERS
from v3.common import Tok, DATA, TYPOS, norm, splits, jsonl_write

FAMILY = sys.argv[1]; N_MAX = 1300; SEED = 13
STEM = {"en": snowballstemmer.stemmer("english"), "ru": snowballstemmer.stemmer("russian")}


def pick_split(lm, w, k, rng):
    cand = splits(lm, w, k)
    if not cand:
        return None
    good = [c for c in cand if all(len(p) >= 2 for p in c[0])]
    p, ids = rng.choice(good or cand)
    return dict(pieces=p, ids=ids)


def morph_split(lm, w, lang):
    st = STEM[lang].stemWord(w.lower()); b = len(st)
    if not (2 <= b < len(w)) or not w.lower().startswith(st):
        return None
    a, c = lm.single(w[:b], True), lm.single(w[b:], False)
    return None if a is None or c is None else dict(pieces=[w[:b], w[b:]], ids=[a, c])


def main():
    lm = Tok(FAMILY); rng = random.Random(SEED); random.seed(SEED)
    passages = flores_passages(); links = sorted(passages); rows = []; stats = {}
    for lang in ("en", "ru"):
        typo = Typo(lang, rng); occ = {}
        for k in links:
            ss = SENT_SPLIT.split(passages[k][lang].strip())
            for si in range(1, len(ss)):
                for (a, b, w) in candidates(ss[si], lang):
                    it = dict(lang=lang, passage=k, prev=ss[si - 1], prefix=ss[si][:a], word=w, cont=cut_cont(ss[si][b:]))
                    if lm.context(it) is None:
                        continue
                    occ.setdefault(norm(w), []).append(it)
        uniq = [rng.choice(v) for _, v in sorted(occ.items())]
        for it in uniq:
            it["n_tok"] = len(lm.enc(" " + it["word"]))
        sets = {"whole": [it for it in uniq if it["n_tok"] == 1], "multi": [it for it in uniq if it["n_tok"] >= 2]}
        stats[lang] = dict(unique=len(uniq), whole=len(sets["whole"]), multi=len(sets["multi"]))
        for kind, lst in sets.items():
            rng.shuffle(lst); lst = lst[:N_MAX]
            pool = [x["word"] for x in lst]
            for it in lst:
                w = it["word"]
                it.update(kind=kind, family=FAMILY, dev=int(zlib.crc32(norm(w).encode()) % 10 == 0), n_char=len(w),
                          word_ids=lm.enc(" " + w), variants={})
                for p in TYPOS + ["case_upper"]:
                    v = typo(w, p)
                    if v is not None and v != w:
                        it["variants"][p] = v
                c = [x for x in pool if abs(len(x) - len(w)) <= 2 and norm(x)[:4] != norm(w)[:4]] or [x for x in pool if norm(x) != norm(w)]
                it["ctrl_rand"] = rng.choice(c)
                if kind == "whole":
                    it["split2"], it["split3"], it["morph"] = pick_split(lm, w, 2, rng), pick_split(lm, w, 3, rng), morph_split(lm, w, lang)
                rows.append(it)
    for i, it in enumerate(rows):
        it["id"] = i
    jsonl_write(DATA / f"words_{FAMILY}.jsonl", rows)
    print(FAMILY, json.dumps(stats))
    for lang in ("en", "ru"):
        for kind in ("whole", "multi"):
            R = [r for r in rows if r["lang"] == lang and r["kind"] == kind]
            line = f"  {lang} {kind}: n={len(R)} dev={sum(r['dev'] for r in R)} mean chars={sum(r['n_char'] for r in R) / max(len(R), 1):.2f} mean tokens={sum(r['n_tok'] for r in R) / max(len(R), 1):.2f}"
            if kind == "whole":
                line += f" | split2 ok={sum(r['split2'] is not None for r in R)} split3 ok={sum(r['split3'] is not None for r in R)} morph ok={sum(r['morph'] is not None for r in R)}"
            print(line)
    ex = [r for r in rows if r["kind"] == "whole" and r["lang"] == "ru"][:4] + [r for r in rows if r["kind"] == "whole" and r["lang"] == "en"][:3]
    for r in ex:
        print("   ", r["word"], "| split2", r["split2"] and r["split2"]["pieces"], "| split3", r["split3"] and r["split3"]["pieces"], "| morph", r["morph"] and r["morph"]["pieces"], "|", r["variants"])


if __name__ == "__main__":
    main()

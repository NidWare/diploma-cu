"""Build the evaluation sets from public benchmarks (no hand-made word lists).

D1  FLORES-200 parallel passages (taken from Belebele, Bandarkar et al. 2024), English and Russian.
    Target = a word of >= 4 letters inside a natural sentence (not the first word). Perturbations: 2 case changes + 4 keyboard typos
    produced with MulTypo (Liu et al., ACL 2026), one edit per word, first letter never touched.
D2  Natural non-word spelling errors: RUSpellRU (SpellRuEval 2016) for Russian, JFLEG (Napoles et al. 2017) for English.
    Minimal pair = the corrected sentence vs the same sentence with only that one word in its erroneous form.

Every item: prev (previous sentence) + prefix + WORD + cont. Controls: random word in the same slot, the same clean word
with a different previous sentence (ceiling).
Output: data/items.jsonl, data/pool_<lang>.json (candidate words for model-specific controls), data/belebele.jsonl
"""
import json, os, random, re, difflib
from collections import defaultdict
from pathlib import Path
import pandas as pd
import pymorphy3
from multypo import MultiTypoGenerator

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEED = int(os.environ.get("SEED", 13))          # SEED=14 builds an independent replication sample
OUT_NAME = "items.jsonl" if SEED == 13 else f"items_seed{SEED}.jsonl"
LETTERS = {"en": "A-Za-z", "ru": "А-Яа-яЁё"}
MT_LANG = {"en": "english", "ru": "russian"}
PERTS = ["case_first", "case_upper", "typo_replace", "typo_insert", "typo_delete", "typo_transpose"]
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"«(]?[A-ZА-ЯЁ0-9])")
MIN_LEN, MAX_CONT = 4, 100


def word_re(lang):
    L = LETTERS[lang]
    return re.compile(rf"(?<![{L}\w\-’'])([{L}]+)(?![{L}\w\-’'])")


def dl_distance(a, b):
    """Damerau-Levenshtein (optimal string alignment)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1): d[i][0] = i
    for j in range(len(b) + 1): d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def cut_cont(s):
    s = s[:MAX_CONT]
    if len(s) == MAX_CONT and " " in s[20:]:
        s = s[: s.rfind(" ")]
    return s


class Typo:
    def __init__(self, lang, rng):
        self.g = MultiTypoGenerator(language=MT_LANG[lang])
        self.ops = {"typo_replace": self.g._replace, "typo_insert": self.g._insert,
                    "typo_delete": self.g._delete, "typo_transpose": self.g._transpose}
        self.lang = lang

    def __call__(self, word, kind):
        if kind == "case_upper":
            return word.upper()
        if kind == "case_first":
            f = word[0]
            return (f.lower() if f.isupper() else f.upper()) + word[1:]
        for _ in range(50):
            new, _ = self.ops[kind](word)
            if new != word and re.fullmatch(rf"[{LETTERS[self.lang]}]+", new):
                return new
        return None


def flores_passages():
    out = {}
    for lang, fn in [("en", "eng_Latn.jsonl"), ("ru", "rus_Cyrl.jsonl")]:
        for l in open(RAW / fn, encoding="utf-8"):
            d = json.loads(l)
            out.setdefault(d["link"], {})[lang] = d["flores_passage"]
    return {k: v for k, v in out.items() if len(v) == 2}


def candidates(sentence, lang):
    """Mid-sentence content words with enough right context."""
    res = []
    for m in word_re(lang).finditer(sentence):
        w = m.group(1)
        if m.start() == 0 or len(w) < MIN_LEN or w.isupper():
            continue
        cont = sentence[m.end():]
        if len(cont.strip()) < 15:
            continue
        res.append((m.start(), m.end(), w))
    return res


def build_flores(rng):
    passages = flores_passages()
    links = sorted(passages)
    items, pools = [], defaultdict(set)
    sents = {lang: {k: SENT_SPLIT.split(passages[k][lang].strip()) for k in links} for lang in ("en", "ru")}
    all_sents = {lang: [(k, s) for k in links for s in sents[lang][k]] for lang in ("en", "ru")}
    typo = {lang: Typo(lang, rng) for lang in ("en", "ru")}
    for lang in ("en", "ru"):
        for k in links:
            ss = sents[lang][k]
            cands = []
            for si in range(1, len(ss)):
                for (a, b, w) in candidates(ss[si], lang):
                    pools[lang].add(w)
                    cands.append((si, a, b, w))
            rng.shuffle(cands)
            used_s, chosen = set(), []
            for c in cands:  # at most 3 targets per passage, from different sentences
                if c[0] in used_s:
                    continue
                used_s.add(c[0]); chosen.append(c)
                if len(chosen) == 3:
                    break
            for si, a, b, w in chosen:
                s = ss[si]
                other = rng.choice([x for x in all_sents[lang] if x[0] != k])[1]
                it = dict(dataset="flores", lang=lang, passage=k, prev=ss[si - 1], prev_alt=other,
                          prefix=s[:a], word=w, cont=cut_cont(s[b:]), variants={})
                for p in PERTS:
                    v = typo[lang](w, p)
                    if v is not None and v != w:
                        it["variants"][p] = v
                items.append(it)
    return items, pools


def align_words(src, cor, lang):
    """1-to-1 word substitutions between an erroneous sentence and its correction."""
    tok = re.compile(r"\w+|[^\w\s]", re.UNICODE)
    a = [(m.group(), m.start(), m.end()) for m in tok.finditer(src)]
    b = [(m.group(), m.start(), m.end()) for m in tok.finditer(cor)]
    sm = difflib.SequenceMatcher(a=[x[0] for x in a], b=[x[0] for x in b], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace" and i2 - i1 == 1 and j2 - j1 == 1:
            out.append((a[i1][0], b[j1]))
    return out


def build_natural(rng, flores_pools):
    items = []
    # Russian: RUSpellRU (test + train)
    ru_pairs = [json.loads(l) for f in ("RUSpellRU_test.jsonl", "RUSpellRU_train.jsonl") for l in open(RAW / f, encoding="utf-8")]
    ru_pairs = [(d["source"].replace("﻿", "").strip(), d["correction"].replace("﻿", "").strip()) for d in ru_pairs]
    # English: JFLEG (validation + test); detokenize the space-separated punctuation
    def detok(s):
        s = re.sub(r"\s+([.,!?;:%)])", r"\1", s.strip()); s = re.sub(r"([(])\s+", r"\1", s)
        return re.sub(r"\s+n't", "n't", s).replace(" 's", "'s")
    en_pairs = []
    for f in ("jfleg_validation.parquet", "jfleg_test.parquet"):
        for r in pd.read_parquet(RAW / f).itertuples():
            en_pairs.append((detok(r.sentence), detok(r.corrections[0])))
    for lang, pairs in (("ru", ru_pairs), ("en", en_pairs)):
        valid = set(flores_pools[lang])  # every word seen in a correct text counts as a real word
        for _, cor in pairs:
            valid.update(m.group(1).lower() for m in word_re(lang).finditer(cor))
        valid = {w.lower() for w in valid}
        sentences = [c for _, c in pairs]
        morph = pymorphy3.MorphAnalyzer() if lang == "ru" else None
        for src, cor in pairs:
            subs = []
            for wrong, (right, s0, s1) in align_words(src, cor, lang):
                if not (re.fullmatch(rf"[{LETTERS[lang]}]+", wrong) and re.fullmatch(rf"[{LETTERS[lang]}]+", right)):
                    continue
                if len(right) < MIN_LEN or wrong.lower() == right.lower() or wrong.lower() in valid:
                    continue  # keep only non-word errors (the erroneous form never occurs in correct text)
                if morph is not None and morph.word_is_known(wrong.lower()):
                    continue  # ... and is not in the OpenCorpora dictionary (real-word errors are excluded)
                if not 1 <= dl_distance(wrong.lower(), right.lower()) <= 2 or s0 == 0:
                    continue
                if len(cor[s1:].strip()) < 5:
                    continue
                subs.append((wrong, right, s0, s1))
            if not subs:
                continue
            sid = f"{lang}-nat-{len(items)}"
            prev, prev_alt = rng.sample([s for s in sentences if s != cor], 2)
            for wrong, right, s0, s1 in rng.sample(subs, min(2, len(subs))):  # at most two errors per sentence
                items.append(dict(dataset="natural", lang=lang, passage=sid, prev=prev, prev_alt=prev_alt,
                                  prefix=cor[:s0], word=right, cont=cut_cont(cor[s1:]), variants={"natural": wrong}))
    return items


def main():
    rng = random.Random(SEED)
    random.seed(SEED)  # MulTypo uses the global RNG
    fl, pools = build_flores(rng)
    nat = build_natural(rng, pools)
    items = fl + nat
    # random-word control: another target of the same language and dataset, same capitalisation, similar length
    by = defaultdict(list)
    for i, it in enumerate(items):
        by[(it["dataset"], it["lang"])].append(i)
    for i, it in enumerate(items):
        w = it["word"]
        pool = [items[j]["word"] for j in by[(it["dataset"], it["lang"])] if items[j]["word"][:4].lower() != w[:4].lower()]
        for dlen, same_case in ((2, True), (2, False), (4, False), (99, False)):  # relax only if nothing matches
            cands = [x for x in pool if abs(len(x) - len(w)) <= dlen and (not same_case or x[0].isupper() == w[0].isupper())]
            if cands:
                break
        it["ctrl_rand"] = rng.choice(cands)
        it["id"] = i
    with open(ROOT / "data" / OUT_NAME, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for lang in pools:
        if SEED == 13:
            (ROOT / "data" / f"pool_{lang}.json").write_text(json.dumps(sorted(pools[lang]), ensure_ascii=False), encoding="utf-8")
    df = pd.DataFrame([dict(dataset=it["dataset"], lang=it["lang"], n_var=len(it["variants"])) for it in items])
    print(df.groupby(["dataset", "lang"]).agg(items=("n_var", "size"), variants=("n_var", "sum")))
    for it in [x for x in items if x["dataset"] == "flores"][:2] + [x for x in items if x["dataset"] == "flores" and x["lang"] == "ru"][:2] \
              + [x for x in items if x["dataset"] == "natural" and x["lang"] == "ru"][:4] + [x for x in items if x["dataset"] == "natural" and x["lang"] == "en"][:4]:
        print(f"[{it['dataset']}/{it['lang']}] ...{it['prefix'][-40:]}[{it['word']}]{it['cont'][:30]}...  {it['variants']}  rand={it['ctrl_rand']}")


if __name__ == "__main__":
    main()

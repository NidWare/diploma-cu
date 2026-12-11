"""Word list for OUR vocabulary extension of Qwen: the most frequent Russian word forms of a Wikipedia sample that the
Qwen tokenizer splits into 2 or more tokens. Built from ruwiki only (no test text), so the choice of words cannot be
tuned to the test. A word form is counted as it is written (case-sensitive) and only when a space precedes it.
Usage: vocab_words.py [N=20000]  -> data/v3/vocab_words.json  ([[word, count], ...] by decreasing frequency)
"""
import sys, re, json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import ROOT, DATA, Tok

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
W = re.compile(r"(?<= )[А-Яа-яЁё]{3,}(?![А-Яа-яЁёA-Za-z0-9-])")
cnt = Counter(); f = pq.ParquetFile(ROOT / "data" / "corpus" / "ruwiki-00007.parquet"); rows = 0
for b in f.iter_batches(batch_size=2000, columns=["text"]):
    for t in b.column("text").to_pylist():
        cnt.update(W.findall(t)); rows += 1
tok = Tok("qwen"); out = []; seen = 0
for w, c in cnt.most_common():
    seen += 1
    if len(tok.enc(" " + w)) >= 2:
        out.append([w, c])
        if len(out) >= N: break
tot = sum(cnt.values()); multi_tot = sum(c for w, c in out)
(DATA / "vocab_words.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"articles {rows}, running words {tot}, unique {len(cnt)}; kept {len(out)} multi-token forms among the {seen} most frequent;"
      f" they cover {multi_tot / tot * 100:.1f}% of running words; first: {[w for w, _ in out[:12]]}; last count {out[-1][1]}")

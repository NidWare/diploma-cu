"""Downloads the models and data the experiments need into the folders the code expects.

  models/<owner>__<name>/             Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct, RuAdapt-Qwen2.5-1.5B-instruct
  data/raw/eng_Latn.jsonl, rus_Cyrl.jsonl         Belebele: FLORES-200 passages and questions
  data/raw/RUSpellRU_test.jsonl, RUSpellRU_train.jsonl   natural Russian spelling errors
  data/raw/jfleg_test.parquet, jfleg_validation.parquet  natural English errors (JFLEG)
  data/corpus/ruwiki-00007.parquet    one of the 21 parts of Russian Wikipedia (wikimedia/wikipedia, 20231101.ru)

Usage: download.py [--no-models]
"""
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "RefalMachine/RuadaptQwen2.5-1.5B-instruct"]
FILES = [  # (dataset, file in the dataset, local path)
    ("facebook/belebele", "data/eng_Latn.jsonl", "data/raw/eng_Latn.jsonl"),
    ("facebook/belebele", "data/rus_Cyrl.jsonl", "data/raw/rus_Cyrl.jsonl"),
    ("ai-forever/spellcheck_benchmark", "data/RUSpellRU/test.json", "data/raw/RUSpellRU_test.jsonl"),
    ("ai-forever/spellcheck_benchmark", "data/RUSpellRU/train.json", "data/raw/RUSpellRU_train.jsonl"),
    ("jhu-clsp/jfleg", "data/test-00000-of-00001.parquet", "data/raw/jfleg_test.parquet"),
    ("jhu-clsp/jfleg", "data/validation-00000-of-00001.parquet", "data/raw/jfleg_validation.parquet"),
    ("wikimedia/wikipedia", "20231101.ru/train-00007-of-00021.parquet", "data/corpus/ruwiki-00007.parquet"),
]

for repo, name, dst in FILES:
    dst = ROOT / dst
    if dst.exists():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(repo, name, repo_type="dataset"), dst)
    print("data ok", dst.relative_to(ROOT), flush=True)

if "--no-models" not in sys.argv:
    for repo in MODELS:
        dst = ROOT / "models" / repo.replace("/", "__")
        snapshot_download(repo, local_dir=dst, ignore_patterns=["*.gguf", "original/*", "*.pth"])
        print("model ok", dst.relative_to(ROOT), flush=True)

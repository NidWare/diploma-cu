"""Shared code for the experiments (v3): one model, interventions, results in percent.

State numbering: state l is the residual stream after block l (state 0 = token embeddings). States 0..NL-1 are what
`output_hidden_states` returns at index l; index NL is taken AFTER the final norm and is never patched here.
"""
import os, json, re, random, time
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch
from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hf_logging
hf_logging.disable_progress_bar()

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v3"; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "v3"; DATA.mkdir(parents=True, exist_ok=True)
MODELS = {"qwen": "models/Qwen__Qwen2.5-1.5B-Instruct", "ruadapt": "models/RefalMachine__RuadaptQwen2.5-1.5B-instruct",
          "qwen05": "models/Qwen__Qwen2.5-0.5B-Instruct"}
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
TYPOS = ["typo_replace", "typo_insert", "typo_delete", "typo_transpose"]
LETTERS = {"en": "A-Za-z", "ru": "А-Яа-яЁё"}

# Patchscopes identity prompts (few-shot "word -> word"); the variant used is fixed in data/v3/protocol.json by calibrate.py
PS_SHOTS = {
    "A": {"ru": ["кошка", "город", "зелёный"], "en": ["cat", "garden", "yellow"]},
    "B": {"ru": ["кошка", "быстро", "городами", "читает", "зелёного"], "en": ["cat", "quickly", "gardens", "reads", "yellow"]},
}
PS_SHOTS["C"], PS_SHOTS["D"] = PS_SHOTS["B"], PS_SHOTS["A"]
# variants C and D put a label before the word, so that the word (and the placeholder) is a token WITH a leading space,
# exactly like a word inside a sentence: "слово: кошка → кошка"
PS_LABEL = {"A": None, "B": None, "C": {"ru": "слово", "en": "word"}, "D": {"ru": "слово", "en": "word"}}
# word restoration by plain completion (works for instruct and base models alike)
RESTORE = {
    "ru": ("Исправь опечатку в слове. Если ошибки нет, повтори слово без изменений.\n\n"
           "Предложение: Мы пошли в магазн за хлебом.\nСлово: магазн\nПравильно: магазин\n\n"
           "Предложение: Вчера весь день шёл сильный дождь.\nСлово: дождь\nПравильно: дождь\n\n"
           "Предложение: Он купил новую кингу о космосе.\nСлово: кингу\nПравильно: книгу\n\n"
           "Предложение: Дети игарют во дворе после школы.\nСлово: игарют\nПравильно: играют\n\n"
           "Предложение: {sent}\nСлово: {w}\nПравильно:"),
    "en": ("Fix the typo in the word. If there is no mistake, repeat the word unchanged.\n\n"
           "Sentence: We went to the stroe to buy bread.\nWord: stroe\nCorrect: store\n\n"
           "Sentence: It rained heavily all day yesterday.\nWord: rained\nCorrect: rained\n\n"
           "Sentence: He bought a new boook about space.\nWord: boook\nCorrect: book\n\n"
           "Sentence: The children are plaiyng in the yard.\nWord: plaiyng\nCorrect: playing\n\n"
           "Sentence: {sent}\nWord: {w}\nCorrect:"),
}


def protocol():
    p = DATA / "protocol.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def norm(s):
    return s.casefold().replace("ё", "е").strip()


_FIRST = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def first_word(text):
    m = _FIRST.search(text)
    return m.group(0) if m else ""


def match(out, word):
    """primary criterion: the first word of the generated line equals the target (case and ё/е ignored)"""
    return norm(first_word(out)) == norm(word)


class Tok:
    """tokenizer-only part (no weights): encoding, single-token test, context ids"""
    def __init__(self, tag, path=None):
        p = Path(path) if path else ROOT / MODELS[tag]
        self.tag = tag; self.path = p
        self.tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self._enc = lru_cache(maxsize=1000000)(lambda s: tuple(self.tok(s, add_special_tokens=False)["input_ids"]))

    # tokens
    def enc(self, s):
        return list(self._enc(s))

    def single(self, piece, initial):
        """token id if the piece (with a leading space when it starts the word) is ONE vocabulary token, else None"""
        e = self._enc((" " if initial else "") + piece)
        return e[0] if len(e) == 1 else None

    def pieces(self, ids):
        return [self.tok.decode([i]) for i in ids]

    def context(self, it):
        """ids of the left context and of the continuation; None if the word is not preceded by a space
        or if piecewise encoding differs from encoding the whole text"""
        if not it["prefix"].endswith(" "):
            return None
        left = (it["prev"] + " " + it["prefix"])[:-1]
        pre, cont, w = self.enc(left), self.enc(it["cont"]), self.enc(" " + it["word"])
        if not cont or self.enc(left + " " + it["word"] + it["cont"]) != pre + w + cont:
            return None
        return pre, cont


class LM(Tok):
    def __init__(self, tag, dtype=torch.bfloat16, adapter=None, path=None, hooks=True):
        super().__init__(tag, path)
        if DEV == "cuda":   # shared machine: never take more than this share of the memory
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", "0.17")))
        self.model = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True, dtype=dtype).to(DEV).eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload().eval()
        self.NL = self.model.config.num_hidden_layers
        self.H = self.model.config.hidden_size
        self.PATCH = {}
        self.ps_variant = protocol().get("ps_variant", "A")
        if hooks:
            self.model.model.embed_tokens.register_forward_hook(self._hook(0))
            for l in range(1, self.NL):
                self.model.model.layers[l - 1].register_forward_hook(self._hook(l))

    # hooks
    def _hook(self, l):
        def hook(mod, inp, out):
            P = self.PATCH.get(l)
            if P is not None:
                rows, pos, vec = P
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > int(pos.max()):
                    h[rows, pos] = vec.to(h.dtype)
            return out
        return hook

    def set_patch(self, l, rows, pos, vec):
        assert 0 <= l < self.NL, "state NL is post-norm in hidden_states and must not be patched"
        self.PATCH[l] = (torch.as_tensor(rows, device=DEV), torch.as_tensor(pos, device=DEV), vec)

    # forward
    @torch.no_grad()
    def run(self, seqs, layers=(), bs=16, max_cont=12, patch_fn=None):
        """seqs: list of dict(ids, last). For every sequence returns dict:
        hs   [len(layers), H] states of the token at `last` (device tensor, model dtype)
        top  list of argmax predictions at positions last, last+1, ... (teacher forced, up to max_cont)
        nll  list of -log p(true token) for the same positions (empty if nothing follows `last`)
        patch_fn(batch_indices) may fill self.PATCH for the batch (rows = positions in the batch)."""
        res = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]))
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            T = max(len(seqs[i]["ids"]) for i in idx)
            inp = torch.full((len(idx), T), self.pad, dtype=torch.long); att = torch.zeros((len(idx), T), dtype=torch.long)
            for j, i in enumerate(idx):
                n = len(seqs[i]["ids"]); inp[j, :n] = torch.tensor(seqs[i]["ids"]); att[j, :n] = 1
            self.PATCH.clear()
            if patch_fn is not None:
                patch_fn(idx)
            o = self.model.model(input_ids=inp.to(DEV), attention_mask=att.to(DEV), output_hidden_states=bool(layers))
            self.PATCH.clear()
            for j, i in enumerate(idx):
                ids, last = seqs[i]["ids"], seqs[i]["last"]
                n = min(len(ids) - 1 - last, max_cont)
                r = {}
                if layers:
                    r["hs"] = torch.stack([o.hidden_states[l][j, last] for l in layers])
                if n > 0:
                    lp = torch.log_softmax(self.model.lm_head(o.last_hidden_state[j, last:last + n]).float(), -1)
                    tgt = torch.tensor(ids[last + 1:last + 1 + n], device=DEV)
                    r["top"] = lp.argmax(-1).tolist()
                    r["nll"] = (-lp.gather(1, tgt[:, None]).squeeze(1)).tolist()
                else:
                    r["top"] = [int(self.model.lm_head(o.last_hidden_state[j, last]).float().argmax())]; r["nll"] = []
                res[i] = r
        return res

    # Patchscopes
    def ps_prompt(self, lang, variant=None):
        v = variant or self.ps_variant; shots = PS_SHOTS[v][lang]; lab = PS_LABEL[v]
        if lab is None:
            return self.enc("".join(f"{w} → {w}\n" for w in shots)), self.enc("x")[:1], self.enc(" →")
        pre = self.enc("".join(f"{lab[lang]}: {w} → {w}\n" for w in shots) + f"{lab[lang]}:")
        return pre, self.enc(" x")[:1], self.enc(" →")

    @torch.no_grad()
    def decode(self, lang, vecs, layers, T, variant=None, cache=True):
        """Patchscopes: vecs [n, len(layers), H] are states of some token; each is written into the placeholder of the
        identity prompt at the same state index, and the model continues greedily for T tokens.
        Returns n lists (one string per layer): the generated line."""
        pre, ph, suf = self.ps_prompt(lang, variant)
        base = pre + ph + suf; p_t = len(pre); n, L = vecs.shape[0], len(layers)
        x = torch.tensor([base] * (n * L), device=DEV)
        self.PATCH.clear()
        for k, l in enumerate(layers):
            rows = torch.arange(n, device=DEV) * L + k
            self.set_patch(l, rows, torch.full((n,), p_t, device=DEV), vecs[:, k])
        gen = []
        if cache:
            o = self.model.model(input_ids=x, use_cache=True)
            for _ in range(T):
                nxt = self.model.lm_head(o.last_hidden_state[:, -1]).argmax(-1, keepdim=True); gen.append(nxt)
                o = self.model.model(input_ids=nxt, past_key_values=o.past_key_values, use_cache=True)
        else:
            for _ in range(T):
                nxt = self.model.lm_head(self.model.model(input_ids=x).last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                gen.append(nxt); x = torch.cat([x, nxt], 1)
        self.PATCH.clear()
        out = torch.cat(gen, 1).tolist()
        texts = [self.tok.decode(o_).split("\n")[0].strip() for o_ in out]
        return [[texts[i * L + k] for k in range(L)] for i in range(n)]

    @torch.no_grad()
    def copy_control(self, lang, words, T=16, variant=None):
        """control for decode(): the word's own tokens (as inside a sentence, with the leading space) are put into the
        placeholder slot as ordinary input; the model must write the word"""
        pre, _, suf = self.ps_prompt(lang, variant); out = []
        for w in words:
            x = torch.tensor([pre + self.enc(" " + w) + suf], device=DEV); o = self.model.model(input_ids=x, use_cache=True); gen = []
            for _ in range(T):
                nxt = self.model.lm_head(o.last_hidden_state[:, -1]).argmax(-1, keepdim=True); gen.append(int(nxt))
                o = self.model.model(input_ids=nxt, past_key_values=o.past_key_values, use_cache=True)
            out.append(self.tok.decode(gen).split("\n")[0].strip())
        return out

    # generation by text prompt
    @torch.no_grad()
    def generate(self, prompts, max_new=12, bs=16):
        self.tok.padding_side = "left"; out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            x = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            y = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, temperature=None,
                                    top_p=None, top_k=None, pad_token_id=self.pad)
            for j, i in enumerate(idx):
                out[i] = self.tok.decode(y[j, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


# segmentations
def splits(lm, word, k):
    """all ways to cut `word` into exactly k pieces, each ONE vocabulary token (the first with its leading space)"""
    n = len(word); res = []
    def rec(start, left, acc_p, acc_i):
        if left == 1:
            t = lm.single(word[start:], start == 0)
            if t is not None:
                res.append((acc_p + [word[start:]], acc_i + [t]))
            return
        for j in range(start + 1, n - left + 2):
            t = lm.single(word[start:j], start == 0)
            if t is not None:
                rec(j, left - 1, acc_p + [word[start:j]], acc_i + [t])
    rec(0, k, [], [])
    return res


def seg_search(lm, s, clean_ids, mode):
    """Dynamic programme over cuts of the string `s` (a typo of some word) into single vocabulary tokens.
    mode 'max': keep the clean word's last token if possible, then as many clean tokens as possible, then few pieces.
    mode 'min': no token shared with the clean word, few pieces. Returns token ids or None."""
    t = " " + s; n = len(t); cs = set(clean_ids); last_clean = clean_ids[-1]
    best = {n: (0, 0, 0, [])}
    for i in range(n - 1, -1, -1):
        cand = None
        for j in range(i + 1, n + 1):
            if j not in best or (i == 0 and j == 1):
                continue
            e = lm._enc(t[i:j])
            if len(e) != 1:
                continue
            tid = e[0]; ls, sh, npc, ids = best[j]
            if mode == "min":
                if tid in cs:
                    continue
                key = (0, 0, npc - 1)
            else:
                key = (int(ls or (j == n and tid == last_clean)), sh + (tid in cs), npc - 1)
            if cand is None or key > cand[:3]:
                cand = (*key, [tid] + ids)
        if cand is not None:
            best[i] = cand
    return best[0][3] if 0 in best else None


def extra_cut(lm, ids, clean_ids, where, rng):
    """canonical segmentation with ONE more cut. where='last': inside the last token (the new last piece must differ from
    the clean word's last token); where='other': inside a token that is not shared with the clean word and is not the last.
    Returns ids or None."""
    cs = set(clean_ids); strs = lm.pieces(ids)
    cand = [len(ids) - 1] if where == "last" else [k for k in range(len(ids) - 1) if ids[k] not in cs]
    rng.shuffle(cand)
    for k in cand:
        s = strs[k]; lead = s.startswith(" "); body = s[1:] if lead else s
        cuts = list(range(1, len(body))); rng.shuffle(cuts)
        for c in cuts:
            a = lm.single(body[:c], lead); b = lm.single(body[c:], False)
            if a is None or b is None:
                continue
            if where == "last" and b == clean_ids[-1]:
                continue
            if where == "other" and (a in cs or b in cs):
                continue
            return ids[:k] + [a, b] + ids[k + 1:]
    return None


def merge_last(lm, ids, clean_ids):
    """canonical segmentation with the last two tokens merged into one vocabulary token (changes the last token)"""
    if len(ids) < 2:
        return None
    strs = lm.pieces(ids); s = strs[-2] + strs[-1]; lead = s.startswith(" ")
    t = lm.single(s[1:] if lead else s, lead)
    if t is None or t == clean_ids[-1]:
        return None
    return ids[:-2] + [t]


# data
def load_items(name="items.jsonl", dataset="flores"):
    its = [json.loads(l) for l in open(ROOT / "data" / name, encoding="utf-8")]
    return [it for it in its if it["dataset"] == dataset]


def jsonl_write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def jsonl_read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


# statistics
class ClusterBoot:
    """Bootstrap over clusters (texts) for statistics of the form sum(num) / sum(den) and their differences."""
    def __init__(self, clusters, n_boot=2000, seed=0):
        self.keys, self.inv = np.unique(np.asarray(clusters), return_inverse=True)
        r = np.random.default_rng(seed)
        self.draws = r.integers(0, len(self.keys), size=(n_boot, len(self.keys)))
        self.counts = np.stack([np.bincount(d, minlength=len(self.keys)) for d in self.draws]).astype(float)   # [B, K]

    def _agg(self, v, mask):
        v = np.where(mask, np.nan_to_num(np.asarray(v, float)), 0.0)
        return np.bincount(self.inv, weights=v, minlength=len(self.keys))

    def ratio(self, num, den=None, mask=None):
        """returns (estimate, boot samples)"""
        num = np.asarray(num, float)
        mask = np.ones(len(num), bool) if mask is None else np.asarray(mask, bool)
        mask = mask & ~np.isnan(num)
        den = np.ones(len(num)) if den is None else np.asarray(den, float)
        a, b = self._agg(num, mask), self._agg(den, mask)
        est = a.sum() / b.sum() if b.sum() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = (self.counts @ a) / (self.counts @ b)
        return est, bs

    @staticmethod
    def ci(est, bs):
        return float(est), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

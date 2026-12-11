"""Analysis of the v3 experiments: tables (results/v3/tables/*.csv), figures (results/v3/figures/*.png) and report.md.
Dev words are excluded everywhere. Confidence intervals: bootstrap over texts (2000 resamples).
Usage: analyze3.py [model names ...]   (default: every model that has result files)
"""
import os, sys, json, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import OUT, DATA, TYPOS, ClusterBoot, Tok, jsonl_read, load_items

TAB = OUT / "tables"; FIG = OUT / "figures"; TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = {"en": "#2a78d6", "ru": "#e8663a"}; LANG = {"en": "английский", "ru": "русский"}
NAMES = {"qwen": "Qwen2.5-1.5B", "ruadapt": "RuAdapt-Qwen2.5-1.5B", "qwen05": "Qwen2.5-0.5B"}
LN2 = np.log(2)
FT_RE = re.compile(r"_(base|clean_s\d+|noise_s\d+)$")     # runs of experiment 3 are analysed by finetune(), not as separate models
models = sys.argv[1:] or sorted({p.stem.split("_", 2)[2] for p in OUT.glob("exp1_split_*.parquet") if not FT_RE.search(p.stem)},
                                key=lambda m: ["qwen", "ruadapt", "qwen05"].index(m) if m in ("qwen", "ruadapt", "qwen05") else 9)
DONE = OUT / "done"
REP = []


def fmt(e, lo, hi, pct=True, d=1):
    if e is None or np.isnan(e):
        return "—"
    k = 100 if pct else 1
    return f"{e * k:.{d}f} [{lo * k:.{d}f}; {hi * k:.{d}f}]"


def ci(df, col, mask=None, den=None):
    if len(df) == 0:
        return (np.nan, np.nan, np.nan)
    cb = ClusterBoot(df.passage.values)
    return ClusterBoot.ci(*cb.ratio(df[col].values, None if den is None else df[den].values, mask))


def diff_ci(df, col, mask_a, mask_b):
    cb = ClusterBoot(df.passage.values); a, ba = cb.ratio(df[col].values, mask=mask_a); b, bb = cb.ratio(df[col].values, mask=mask_b)
    return ClusterBoot.ci(a - b, ba - bb)


def paired_ci(df, col_a, col_b):
    d = df.assign(_d=df[col_a] - df[col_b]); return ci(d, "_d")


def table(rows, name, cols=None):
    t = pd.DataFrame(rows)
    if cols: t = t[cols]
    t.to_csv(TAB / f"{name}.csv", index=False)
    return t


def md(t):
    return t.to_markdown(index=False)


# experiment 1a: split
def split(model):
    p = OUT / f"exp1_split_{model}.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p); d = d[d.dev == 0].copy()
    L = sorted(int(c[6:]) for c in d.columns if c.startswith("read_L"))
    tok = Tok(model if model in ("qwen", "ruadapt", "qwen05") else "qwen")
    fam = "ruadapt" if model == "ruadapt" else "qwen"
    W = {w["id"]: w for w in jsonl_read(DATA / f"words_{fam}.jsonl")}
    # characters covered by the scored continuation tokens (for bits per character)
    def chars(r):
        ids = tok.enc(W[r.id]["cont"])[:int(r.n_cont)]
        return max(len(tok.tok.decode(ids)), 1)
    d["cchars"] = [chars(r) for r in d.itertuples()]
    d["nll"] = d.nll_first + d.nll_rest
    base = d[d.cond == "whole"].set_index("id")
    d["dbits"] = (d.nll - d.id.map(base.nll)) / LN2
    rows = []
    for lang in ("en", "ru"):
        for cond in ("whole", "split2", "split3", "morph", "rand"):
            g = d[(d.lang == lang) & (d.cond == cond)]
            if not len(g): continue
            r = dict(model=model, lang=lang, cond=cond, n=len(g), tokens=round(g.n_tok.mean(), 2), copy_control=round(g.copy_ok.mean(), 3))
            for l in L:
                r[f"read_L{l}"], r[f"read_L{l}_lo"], r[f"read_L{l}_hi"] = ci(g, f"read_L{l}")
            r["agree0"], r["agree0_lo"], r["agree0_hi"] = ci(g, "agree0")
            r["tf_agree"], r["tf_lo"], r["tf_hi"] = ci(g, "tf_agree")
            r["dbpc"], r["dbpc_lo"], r["dbpc_hi"] = ci(g, "dbits", den="cchars")
            rows.append(r)
    t = table(rows, f"split_{model}")
    # primary endpoint G1
    s2 = d[d.cond == "split2"]; en, ru = t[(t.lang == "en") & (t.cond == "split2")].iloc[0], t[(t.lang == "ru") & (t.cond == "split2")].iloc[0]
    dd = diff_ci(s2, "read_L4", (s2.lang == "en").values, (s2.lang == "ru").values)
    wh = d[d.cond.isin(["whole", "split2"])].pivot_table(index=["id", "lang", "passage"], columns="cond", values="read_L4").reset_index().dropna()
    wh["drop"] = wh.whole - wh.split2
    did = diff_ci(wh, "drop", (wh.lang == "ru").values, (wh.lang == "en").values)
    g1 = dict(model=model, en=en.read_L4, en_lo=en.read_L4_lo, en_hi=en.read_L4_hi, ru=ru.read_L4, ru_lo=ru.read_L4_lo, ru_hi=ru.read_L4_hi,
              diff=dd[0], diff_lo=dd[1], diff_hi=dd[2], did=did[0], did_lo=did[1], did_hi=did[2],
              holds=bool(en.read_L4 >= 0.90 and ru.read_L4 <= 0.80 and dd[1] > 0))
    (TAB / f"G1_{model}.json").write_text(json.dumps(g1, indent=1))
    REP.append(f"\n## Эксперимент 1а. Режем целое слово — {NAMES.get(model, model)}\n")
    show = []
    for r in rows:
        show.append({"язык": LANG[r["lang"]], "условие": r["cond"], "слов": r["n"], "токенов": r["tokens"],
                     "читается, сост. 2": fmt(r["read_L2"], r["read_L2_lo"], r["read_L2_hi"]), "сост. 4": fmt(r["read_L4"], r["read_L4_lo"], r["read_L4_hi"]),
                     "сост. 6": fmt(r["read_L6"], r["read_L6_lo"], r["read_L6_hi"]), "сост. 8": fmt(r["read_L8"], r["read_L8_lo"], r["read_L8_hi"]),
                     "тот же следующий токен": fmt(r["agree0"], r["agree0_lo"], r["agree0_hi"]),
                     "потеря, бит/символ": fmt(r["dbpc"], r["dbpc_lo"], r["dbpc_hi"], pct=False, d=3)})
    REP.append(md(pd.DataFrame(show)))
    REP.append(f"\n**Г1 (состояние 4, два куска).** Английский {fmt(g1['en'], g1['en_lo'], g1['en_hi'])}%, русский {fmt(g1['ru'], g1['ru_lo'], g1['ru_hi'])}%, "
               f"разность {fmt(g1['diff'], g1['diff_lo'], g1['diff_hi'])} п.п. Порог (английский ≥ 90, русский ≤ 80, разность значима): "
               f"**{'выполнен' if g1['holds'] else 'не выполнен'}**. Падение от разрезания у русского больше, чем у английского, на {fmt(g1['did'], g1['did_lo'], g1['did_hi'])} п.п.")
    # by word length
    rows_l = []
    for lang in ("en", "ru"):
        for lo, hi, lab in ((4, 5, "4–5"), (6, 7, "6–7"), (8, 99, "8+")):
            for cond in ("whole", "split2", "split3"):
                g = d[(d.lang == lang) & (d.cond == cond) & d.n_char.between(lo, hi)]
                if len(g) >= 20:
                    e = ci(g, "read_L4"); rows_l.append(dict(model=model, lang=lang, length=lab, cond=cond, n=len(g), read_L4=e[0], lo=e[1], hi=e[2]))
    tl = table(rows_l, f"split_bylength_{model}")
    REP.append("\nПо длине слова (читаемость в состоянии 4, %):\n")
    REP.append(md(tl.assign(v=[fmt(a, b, c) for a, b, c in zip(tl.read_L4, tl.lo, tl.hi)]).pivot_table(index=["lang", "length"], columns="cond", values="v", aggfunc="first").reset_index()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, lang in zip(axes, ("en", "ru")):
        for cond, ls, lab in (("whole", "-", "целое слово (1 токен)"), ("split2", "--", "2 куска"), ("split3", ":", "3 куска")):
            r = t[(t.lang == lang) & (t.cond == cond)]
            if not len(r): continue
            r = r.iloc[0]; y = [r[f"read_L{l}"] * 100 for l in L]
            ax.plot(L, y, ls, color=COL[lang], label=lab, marker="o", ms=3)
            ax.fill_between(L, [r[f"read_L{l}_lo"] * 100 for l in L], [r[f"read_L{l}_hi"] * 100 for l in L], color=COL[lang], alpha=0.12)
        ax.set_title(LANG[lang]); ax.set_xlabel("состояние (после какого слоя взят вектор)"); ax.set_ylim(0, 102); ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("слово читается из вектора, %"); fig.suptitle(f"{NAMES.get(model, model)}: целое слово и то же слово кусками", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"split_{model}.png"); plt.close(fig)


# experiment 1c + typo baseline
def typo(model):
    p = OUT / f"exp1_typo_{model}.parquet"
    partial = not (DONE / f"typo_{model}").exists()      # an unfinished run is shown only on request (V3_PARTIAL=qwen) and is labelled
    if not p.exists() or (partial and model not in os.environ.get("V3_PARTIAL", "").split(",")):
        return
    d = pd.read_parquet(p); n_words = d.id.nunique(); d = d[d.dev == 0].copy()
    note = f" — ПРЕДВАРИТЕЛЬНО, расчёт не закончен ({n_words} слов)" if partial else ""
    L = sorted(int(c[6:]) for c in d.columns if c.startswith("read_L"))
    d["grp"] = np.where(d.seg == "clean", "clean", np.where(d.ttype.isin(TYPOS), "typo", d.ttype))
    d["dbits"] = ((d.nll_first + d.nll_rest) - (d.clean_nll_first + d.clean_nll_rest)) / LN2
    d["tokc"] = d.n_cont.clip(lower=1)
    REP.append(f"\n## Опечатки и регистр, обычная нарезка — {NAMES.get(model, model)}{note}\n")
    rows = []
    for lang in ("en", "ru"):
        for kind in ("whole", "multi", "natural"):
            for grp in ("clean", "typo", "case_upper", "natural"):
                g = d[(d.lang == lang) & (d.kind == kind) & (d.grp == grp) & d.seg.isin(["clean", "canon"]) & ((d.real_word == 0) | (d.grp == "case_upper"))]
                if len(g) < 20: continue
                r = dict(model=model, lang=lang, kind=kind, grp=grp, n=len(g), tokens=round(g.n_tok.mean(), 2), last_same=round(g.last_same.mean(), 3))
                for l in L:
                    r[f"read_L{l}"], r[f"read_L{l}_lo"], r[f"read_L{l}_hi"] = ci(g, f"read_L{l}")
                r["agree0"], r["agree0_lo"], r["agree0_hi"] = ci(g, "agree0")
                r["tf_agree"], r["tf_lo"], r["tf_hi"] = ci(g, "tf_agree")
                r["dbit_tok"], r["dbit_lo"], r["dbit_hi"] = ci(g, "dbits", den="tokc")
                rows.append(r)
    t = table(rows, f"typo_{model}")
    KIND = {"whole": "целые", "multi": "составные", "natural": "естественные"}; GRP = {"clean": "без искажения", "typo": "опечатка", "case_upper": "КАПС", "natural": "естественная опечатка"}
    REP.append(md(pd.DataFrame([{"язык": LANG[r["lang"]], "слова": KIND[r["kind"]], "вход": GRP[r["grp"]], "примеров": r["n"], "токенов": r["tokens"],
                                 "исходное слово читается, сост. 4": fmt(r["read_L4"], r["read_L4_lo"], r["read_L4_hi"]),
                                 "сост. 6": fmt(r["read_L6"], r["read_L6_lo"], r["read_L6_hi"]), "сост. 8": fmt(r["read_L8"], r["read_L8_lo"], r["read_L8_hi"]),
                                 "тот же следующий токен": fmt(r["agree0"], r["agree0_lo"], r["agree0_hi"]),
                                 "потеря, бит/токен": fmt(r["dbit_tok"], r["dbit_lo"], r["dbit_hi"], pct=False, d=3)} for r in rows])))
    # controlled segmentations: paired within (id, ttype)
    key = ["id", "ttype", "lang", "kind", "passage"]
    piv = {m: d[d.seg.isin(["canon", "neutral", "break_last", "maxov", "minov"]) & (d.real_word == 0)].pivot_table(index=key, columns="seg", values=m) for m in ("read_L6", "read_L4", "agree0", "tf_agree", "dbits")}
    rows2 = []
    for a, b, lab in (("neutral", "canon", "контрольный лишний разрез − обычная"), ("break_last", "neutral", "разрушен последний общий токен − контрольный разрез"),
                      ("break_last", "canon", "разрушен последний общий токен − обычная"), ("minov", "canon", "без общих токенов − обычная"),
                      ("minov", "neutral", "без общих токенов − контрольный разрез"), ("maxov", "canon", "больше общих токенов − обычная")):
        for lang in ("en", "ru"):
            for kind in ("whole", "multi"):
                r = dict(model=model, lang=lang, kind=kind, contrast=lab, a=a, b=b)
                for m in piv:
                    x = piv[m].reset_index()
                    if a not in x or b not in x: continue
                    x = x[(x.lang == lang) & (x.kind == kind)].dropna(subset=[a, b])
                    r["n"] = len(x)
                    if len(x) < 30: continue
                    r[m], r[m + "_lo"], r[m + "_hi"] = paired_ci(x, a, b)
                    r[m + "_a"], r[m + "_b"] = x[a].mean(), x[b].mean()
                if r.get("n", 0) >= 30: rows2.append(r)
    t2 = table(rows2, f"typo_segmentations_{model}")
    if len(t2):
        REP.append(f"\n## Эксперимент 1в. Одна и та же опечатка в разных нарезках — {NAMES.get(model, model)}{note}\n")
        REP.append("Разности внутри пар (одна строка с опечаткой, две нарезки). Читаемость и совпадение — в п.п., потеря — в битах на продолжение.\n")
        REP.append(md(pd.DataFrame([{"язык": LANG[r["lang"]], "слова": KIND[r["kind"]], "сравнение": r["contrast"], "пар": r["n"],
                                     "читаемость исходного слова, сост. 6": fmt(r["read_L6"], r["read_L6_lo"], r["read_L6_hi"]) if "read_L6" in r else "—",
                                     "тот же следующий токен": fmt(r["agree0"], r["agree0_lo"], r["agree0_hi"]) if "agree0" in r else "—",
                                     "то же по 12 токенам": fmt(r["tf_agree"], r["tf_agree_lo"], r["tf_agree_hi"]) if "tf_agree" in r else "—",
                                     "потеря, бит": fmt(r["dbits"], r["dbits_lo"], r["dbits_hi"], pct=False, d=2) if "dbits" in r else "—"} for r in rows2])))


# experiment 2: patching
def patch(model):
    p = OUT / f"exp2_patch_{model}.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p); cfg = json.loads((OUT / f"exp2_patch_{model}.layers.json").read_text())
    PL, NLAY, DL, AL = cfg["PL"], cfg["NLAY"], cfg["DOSE_L"], cfg["ALPHAS"]
    d["grp"] = np.where(d.ttype.isin(TYPOS), "typo", d.ttype)
    d["gap_f"], d["gap_r"] = d.t_first - d.c_first, d.t_rest - d.c_rest; d["gap"] = d.gap_f + d.gap_r
    for k, l in enumerate(PL):
        d[f"df{l}"] = d.t_first - d.den_first.str[k]; d[f"dr{l}"] = d.t_rest - d.den_rest.str[k]; d[f"dt{l}"] = d[f"df{l}"] + d[f"dr{l}"]; d[f"da{l}"] = d.den_agree.str[k]
    for k, l in enumerate(NLAY):
        d[f"nt{l}"] = (d.noi_first.str[k] - d.c_first) + (d.noi_rest.str[k] - d.c_rest)
    rows = []
    def block(g, lab):
        if len(g) < 40: return
        cb = ClusterBoot(g.passage.values)
        for l in PL:
            r = dict(model=model, group=lab, state=l, n=len(g))
            for nm, num, den in (("total", f"dt{l}", "gap"), ("rest", f"dr{l}", "gap_r"), ("first", f"df{l}", "gap_f")):
                r[nm], r[nm + "_lo"], r[nm + "_hi"] = ClusterBoot.ci(*cb.ratio(g[num].values, g[den].values))
            r["agree"], r["agree_lo"], r["agree_hi"] = ClusterBoot.ci(*cb.ratio(g[f"da{l}"].values))
            if l in NLAY:
                r["noise_total"], r["noise_lo"], r["noise_hi"] = ClusterBoot.ci(*cb.ratio(g[f"nt{l}"].values, g["gap"].values))
            rows.append(r)
    for lang in ("en", "ru"):
        g = d[d.lang == lang]
        block(g[(g.grp == "typo") & (g.kind != "natural")], f"{lang}/typo")
        block(g[(g.grp == "typo") & (g.last_same == 1)], f"{lang}/typo, последний токен тот же")
        block(g[(g.grp == "typo") & (g.last_same == 0)], f"{lang}/typo, последний токен изменён")
        block(g[(g.grp == "typo") & (g.kind == "whole")], f"{lang}/typo, целые слова")
        block(g[(g.grp == "typo") & (g.kind == "multi")], f"{lang}/typo, составные слова")
        block(g[g.grp == "case_upper"], f"{lang}/КАПС")
        block(g[g.grp == "natural"], f"{lang}/естественные")
    t = table(rows, f"patch_{model}")
    REP.append(f"\n## Эксперимент 2. Подмена вектора слова — {NAMES.get(model, model)}\n")
    REP.append("Доля потери в предсказании продолжения, которая возвращается, когда вектор последнего токена слова заменён на вектор из прогона без искажения. "
               "«Всё» — все токены продолжения; «дальние» — все, кроме первого после слова.\n")
    showL = [l for l in (0, 2, 4, 6, 8, 12, 16, 20, 24) if l in PL]; show = []
    for grp in t.group.unique():
        for nm, lab in (("total", "всё"), ("rest", "дальние")):
            r = {"группа": grp.replace("en/", "английский, ").replace("ru/", "русский, ").replace("typo", "опечатки"), "что": lab, "пар": int(t[t.group == grp].n.iloc[0])}
            for l in showL:
                x = t[(t.group == grp) & (t.state == l)].iloc[0]; r[f"сост. {l}"] = f"{x[nm] * 100:.0f}"
            show.append(r)
    REP.append(md(pd.DataFrame(show)))
    g2 = {}
    for lang in ("en", "ru"):
        x = t[(t.group == f"{lang}/typo") & (t.state == 6)].iloc[0]; g2[lang] = (x.total, x.total_lo, x.total_hi)
    # damage of last-same vs last-changed typos (bits per continuation token)
    dm = {}
    for lang in ("en", "ru"):
        g = d[(d.lang == lang) & (d.grp == "typo")].assign(bits=lambda z: z.gap / LN2, tk=lambda z: z.n_cont.clip(lower=1))
        dm[lang] = {s: ci(g[g.last_same == s], "bits", den="tk") for s in (0, 1) if (g.last_same == s).sum() >= 40}
    holds = all(g2[l][0] >= 0.75 for l in g2)
    (TAB / f"G2_{model}.json").write_text(json.dumps(dict(model=model, restored_state6=g2, damage_bits_per_token=dm, holds=bool(holds)), indent=1))
    REP.append(f"\n**Г2 (состояние 6, опечатки MulTypo, все токены продолжения).** Английский {fmt(*g2['en'])}%, русский {fmt(*g2['ru'])}%. "
               f"Порог (не меньше 75% в обоих языках): **{'выполнен' if holds else 'не выполнен'}**.")
    for lang in ("en", "ru"):
        if 1 in dm[lang] and 0 in dm[lang]:
            REP.append(f"\nПотеря от опечатки, {LANG[lang]}, бит на токен продолжения: последний токен тот же — {fmt(*dm[lang][1], pct=False, d=3)}; изменён — {fmt(*dm[lang][0], pct=False, d=3)}.")
    # dose-response
    rows_d = []
    for lang in ("en", "ru"):
        g = d[(d.lang == lang) & (d.grp == "typo")]; cb = ClusterBoot(g.passage.values) if len(g) else None
        if cb is None: continue
        for i, l in enumerate(DL):
            base_cos = g.cos_ct.str[i].mean()
            rows_d.append(dict(model=model, lang=lang, state=l, alpha=0.0, cos=base_cos, restored=0.0, lo=0.0, hi=0.0))
            for j, a in enumerate(AL):
                k = i * len(AL) + j
                num = (g.t_first - g.dose_first.str[k]) + (g.t_rest - g.dose_rest.str[k])
                e = ClusterBoot.ci(*cb.ratio(num.values, g.gap.values))
                rows_d.append(dict(model=model, lang=lang, state=l, alpha=a, cos=g.dose_cos.str[k].mean(), restored=e[0], lo=e[1], hi=e[2]))
            if l in PL:
                x = t[(t.group == f"{lang}/typo") & (t.state == l)].iloc[0]
                rows_d.append(dict(model=model, lang=lang, state=l, alpha=1.0, cos=1.0, restored=x.total, lo=x.total_lo, hi=x.total_hi))
    td = table(rows_d, f"patch_dose_{model}")
    REP.append("\nЧастичная подмена: какая доля потери возвращается, если вектор сдвинут к «чистому» на часть пути (в скобках — косинус с «чистым» вектором):\n")
    REP.append(md(td.assign(v=[f"{r * 100:.0f}% (cos {c:.2f})" for r, c in zip(td.restored, td.cos)]).pivot_table(index=["lang", "state"], columns="alpha", values="v", aggfunc="first").reset_index()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, (nm, title) in zip(axes, (("rest", "дальние токены продолжения"), ("total", "все токены продолжения"))):
        for lang in ("en", "ru"):
            x = t[t.group == f"{lang}/typo"]
            ax.plot(x.state, x[nm] * 100, color=COL[lang], marker="o", ms=3, label=LANG[lang]); ax.fill_between(x.state, x[nm + "_lo"] * 100, x[nm + "_hi"] * 100, color=COL[lang], alpha=0.12)
        ax.axhline(0, color="k", lw=0.5); ax.set_title(title); ax.set_xlabel("состояние, в котором подменён вектор"); ax.legend(fontsize=7)
    axes[0].set_ylabel("возвращённая доля потери, %"); fig.suptitle(f"{NAMES.get(model, model)}: подмена вектора последнего токена слова на «чистый»", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"patch_{model}.png"); plt.close(fig)


# restoration
def restore(model):
    p = OUT / f"restore_{model}.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p); d["grp"] = np.where(d.cond.isin(TYPOS), "typo", d.cond); rows = []
    for lang in ("en", "ru"):
        for kind in ("whole", "multi", "natural"):
            for grp in ("clean", "typo", "case_upper", "natural"):
                g = d[(d.lang == lang) & (d.kind == kind) & (d.grp == grp)]
                if len(g) < 20: continue
                e = ci(g, "ok"); rows.append(dict(model=model, lang=lang, kind=kind, grp=grp, n=len(g), ok=e[0], lo=e[1], hi=e[2], echo=g.echo.mean()))
    t = table(rows, f"restore_{model}")
    KIND = {"whole": "целые", "multi": "составные", "natural": "естественные"}; GRP = {"clean": "без искажения (контроль)", "typo": "опечатка", "case_upper": "КАПС", "natural": "естественная опечатка"}
    REP.append(f"\n## Исправление слова — {NAMES.get(model, model)}\n")
    REP.append("Модель видит предложение с выделенным словом и пишет это слово. Доля случаев, когда написано исходное слово, %.\n")
    REP.append(md(pd.DataFrame([{"язык": LANG[r["lang"]], "слова": KIND[r["kind"]], "вход": GRP[r["grp"]], "примеров": r["n"], "исходное слово": fmt(r["ok"], r["lo"], r["hi"]),
                                 "вернула вход как есть": f"{r['echo'] * 100:.1f}"} for r in rows])))


# experiment 3: fine-tuning with and without noise
def _ft_table(kind, conds, key, val, filt):
    """one row per test example, one column per run, plus the mean over seeds for every condition"""
    out = None
    for names in conds.values():
        for n in names:
            d = filt(pd.read_parquet(OUT / f"{kind}_{n}.parquet"))[key + ["lang", "passage", val]].rename(columns={val: n})
            out = d if out is None else out.merge(d, on=key + ["lang", "passage"])
    for c, names in conds.items():
        out[c] = out[names].mean(axis=1)
    return out


def _ft_loss(conds, filt):
    """damage of a perturbation: extra loss on the true continuation relative to the same model's run with the clean word,
    bits per continuation token; one row per (word, perturbation), mean over seeds for every condition"""
    out = None
    for names in conds.values():
        for n in names:
            d = pd.read_parquet(OUT / f"exp1_typo_{n}.parquet")
            d = d.assign(grp=np.where(d.seg == "clean", "clean", np.where(d.ttype.isin(TYPOS), "typo", d.ttype)),
                         v=((d.nll_first + d.nll_rest) - (d.clean_nll_first + d.clean_nll_rest)) / LN2, c=(d.clean_nll_first + d.clean_nll_rest) / LN2, tok=d.n_cont.clip(lower=1))
            d = filt(d[d.dev == 0])[["id", "ttype", "lang", "passage", "tok", "v", "c"]].rename(columns={"v": n, "c": "c_" + n})
            out = d if out is None else out.merge(d.drop(columns=["tok"]), on=["id", "ttype", "lang", "passage"])
    for c, names in conds.items():
        out[c] = out[names].mean(axis=1); out["c_" + c] = out[["c_" + n for n in names]].mean(axis=1)
    return out


def _loss_row(g, col_a="noise", col_b="clean"):
    cb = ClusterBoot(g.passage.values); r = {}
    est = {c: cb.ratio(g[c].values, g.tok.values) for c in ("base", "clean", "noise")}
    for c in est:
        r[c], r[c + "_lo"], r[c + "_hi"] = ClusterBoot.ci(*est[c])
    (a, ba), (b, bb) = est[col_a], est[col_b]
    r["red"], r["red_lo"], r["red_hi"] = ClusterBoot.ci(1 - a / b, 1 - ba / bb)
    return r


def finetune(base):
    ok = lambda n: all((OUT / f"{k}_{n}.{e}").exists() for k, e in (("exp1_split", "parquet"), ("exp1_typo", "parquet"), ("restore", "parquet"), ("tasks", "parquet")))
    seeds = [s for s in range(4) if ok(f"{base}_clean_s{s}") and ok(f"{base}_noise_s{s}")]
    if not seeds or not ok(f"{base}_base"):
        return
    conds = {"base": [f"{base}_base"], "clean": [f"{base}_clean_s{s}" for s in seeds], "noise": [f"{base}_noise_s{s}" for s in seeds]}
    sp = lambda c: (lambda d: d[(d.dev == 0) & (d.cond == c)])
    ty = lambda d: d[(d.dev == 0) & (d.seg == "canon") & d.ttype.isin(TYPOS) & (d.real_word == 0)]
    nat = lambda d: d[(d.dev == 0) & (d.seg == "canon") & (d.ttype == "natural") & (d.real_word == 0)]
    M = [("split2", "слово из 2 кусков читается из вектора, состояние 4", "exp1_split", ["id"], "read_L4", sp("split2"), True),
         ("typo_fix", "опечатка исправлена в ответе модели", "restore", ["id", "cond"], "ok", lambda d: d[d.cond.isin(TYPOS) & d.kind.isin(["whole", "multi"])], True),
         ("whole", "целое слово читается из вектора, состояние 4", "exp1_split", ["id"], "read_L4", sp("whole"), False),
         ("split3", "слово из 3 кусков читается из вектора, состояние 4", "exp1_split", ["id"], "read_L4", sp("split3"), False),
         ("split2_L2", "слово из 2 кусков читается, состояние 2", "exp1_split", ["id"], "read_L2", sp("split2"), False),
         ("split2_L6", "слово из 2 кусков читается, состояние 6", "exp1_split", ["id"], "read_L6", sp("split2"), False),
         ("split2_agree", "после разрезания на 2 куска следующий токен тот же", "exp1_split", ["id"], "agree0", sp("split2"), False),
         ("clean_fix", "правильное слово возвращено без изменений (контроль)", "restore", ["id", "cond"], "ok", lambda d: d[(d.cond == "clean") & d.kind.isin(["whole", "multi"])], False),
         ("nat_fix", "естественная опечатка исправлена", "restore", ["id", "cond"], "ok", lambda d: d[(d.kind == "natural") & (d.cond == "natural")], False),
         ("typo_read", "исходное слово читается из вектора слова с опечаткой, состояние 6", "exp1_typo", ["id", "ttype"], "read_L6", ty, False),
         ("typo_agree", "после слова с опечаткой следующий токен тот же", "exp1_typo", ["id", "ttype"], "agree0", ty, False),
         ("nat_agree", "после слова с естественной опечаткой следующий токен тот же", "exp1_typo", ["id", "ttype"], "agree0", nat, False),
         ("bele0", "тест на понимание текста (Belebele), без опечаток", "tasks", ["q", "rate"], "correct", lambda d: d[d.rate == 0.0], False),
         ("bele30", "Belebele, опечатки в 30% слов", "tasks", ["q", "rate"], "correct", lambda d: d[d.rate == 0.3], False),
         ("bele50", "Belebele, опечатки в 50% слов", "tasks", ["q", "rate"], "correct", lambda d: d[d.rate == 0.5], False)]
    rows = []
    for key_, lab, kind, key, val, filt, primary in M:
        x = _ft_table(kind, conds, key, val, filt)
        for lang in ("en", "ru"):
            g = x[x.lang == lang]
            if len(g) < 30: continue
            r = dict(base=base, measure=key_, label=lab, lang=lang, n=len(g), primary=primary, seeds=len(seeds))
            for c in conds:
                r[c], r[c + "_lo"], r[c + "_hi"] = ci(g, c)
            r["diff"], r["diff_lo"], r["diff_hi"] = paired_ci(g, "noise", "clean")
            r["gain_clean"], r["gain_clean_lo"], r["gain_clean_hi"] = paired_ci(g, "clean", "base")
            r["gain_noise"], r["gain_noise_lo"], r["gain_noise_hi"] = paired_ci(g, "noise", "base")
            r["by_seed"] = "; ".join(f"{(g[f'{base}_noise_s{s}'].mean() - g[f'{base}_clean_s{s}'].mean()) * 100:+.1f}" for s in seeds)
            rows.append(r)
    t = table(rows, f"finetune_{base}")
    get = lambda m, lang: t[(t.measure == m) & (t.lang == lang)].iloc[0]
    g3 = {f"{lang}_{m}": [float(get(m, lang)["diff"]), float(get(m, lang)["diff_lo"]), float(get(m, lang)["diff_hi"])] for lang in ("ru", "en") for m in ("split2", "typo_fix")}
    holds = g3["ru_split2"][0] >= 0.10 and g3["ru_typo_fix"][0] >= 0.10 and g3["en_split2"][0] >= -0.02 and g3["en_typo_fix"][0] >= -0.02
    # clean-text quality and the training log
    tj = {c: [json.loads((OUT / f"tasks_{n}.json").read_text()) for n in names] for c, names in conds.items()}
    bpc = {c: {lang: float(np.mean([j["bpc"][lang] for j in tj[c]])) for lang in ("en", "ru")} for c in conds}
    logs = {}
    for c in ("clean", "noise"):
        for n in conds[c]:
            lp = OUT / "adapters" / n / "log.json"
            if lp.exists():
                v = json.loads(lp.read_text())["val"]; logs[n] = dict(start_clean=v[0]["clean"], start_noise=v[0]["noise"], end_clean=v[-1]["clean"], end_noise=v[-1]["noise"], steps=v[-1]["step"])
    # damage in bits per continuation token (addendum to the protocol, G3a / G3b)
    LG = [("typo", "опечатки MulTypo", lambda d: d[(d.grp == "typo") & (d.seg == "canon") & (d.real_word == 0)]),
          ("natural", "естественные опечатки", lambda d: d[(d.grp == "natural") & (d.seg == "canon") & (d.real_word == 0)]),
          ("caps", "заглавные буквы (в шуме не было)", lambda d: d[(d.grp == "case_upper") & (d.seg == "canon")])]
    lrows = []
    for key_, lab, filt in LG:
        x = _ft_loss(conds, filt)
        for lang in ("ru", "en"):
            g = x[x.lang == lang]
            if len(g) < 30: continue
            lrows.append(dict(model=base, group=key_, label=lab, lang=lang, n=len(g), **_loss_row(g)))
    x = _ft_loss(conds, lambda d: d[d.seg == "clean"]); crows = []
    for lang in ("ru", "en"):
        g = x[x.lang == lang]; cb = ClusterBoot(g.passage.values); r = dict(lang=lang, n=len(g))
        for c in conds:
            r[c] = float(cb.ratio(g["c_" + c].values, g.tok.values)[0])
        r["diff"], r["diff_lo"], r["diff_hi"] = ClusterBoot.ci(*cb.ratio((g.c_noise - g.c_clean).values, g.tok.values)); crows.append(r)
    tl = table(lrows, f"finetune_loss_{base}")
    gl = lambda grp, lang: tl[(tl.group == grp) & (tl.lang == lang)].iloc[0]
    g3a = [float(gl("typo", "ru")[k]) for k in ("red", "red_lo", "red_hi")]; g3b = [float(gl("natural", "ru")[k]) for k in ("red", "red_lo", "red_hi")]
    holds_a, holds_b = bool(g3a[0] >= 0.25 and g3a[1] > 0), bool(g3b[0] >= 0.10 and g3b[1] > 0)
    (TAB / f"G3_{base}.json").write_text(json.dumps(dict(base=base, seeds=seeds, diff_noise_minus_clean=g3, holds=bool(holds), g3a_reduction=g3a, g3a_holds=holds_a,
                                                          g3b_reduction=g3b, g3b_holds=holds_b, clean_loss=crows, bpc=bpc, train_logs=logs), indent=1))
    REP.append(f"\n# Эксперимент 3. Дообучение с шумом и без шума — {NAMES.get(base, base)}\n")
    REP.append(f"Одна и та же модель дообучена (LoRA) на одном и том же русском тексте дважды: «без шума» и «с шумом» (в 15% слов опечатка или случайная нарезка). "
               f"Зёрен на условие: {len(seeds)}. Сравниваются одни и те же слова; в таблице среднее по зёрнам, %. «Разность» — «с шумом» минус «без шума», п.п.\n")
    show = []
    for r in rows:
        show.append({"показатель": ("**" + r["label"] + "**") if r["primary"] else r["label"], "язык": LANG[r["lang"]], "примеров": r["n"],
                     "до дообучения": fmt(r["base"], r["base_lo"], r["base_hi"]), "без шума": fmt(r["clean"], r["clean_lo"], r["clean_hi"]),
                     "с шумом": fmt(r["noise"], r["noise_lo"], r["noise_hi"]), "разность": fmt(r["diff"], r["diff_lo"], r["diff_hi"]), "разность по зёрнам": r["by_seed"]})
    REP.append(md(pd.DataFrame(show)))
    f3 = lambda k: fmt(*g3[k])
    REP.append(f"\n**Г3.** Главные показатели выделены. Русский: читаемость слова из 2 кусков {f3('ru_split2')} п.п., исправление опечаток {f3('ru_typo_fix')} п.п. (порог: не меньше +10 по каждому). "
               f"Английский: {f3('en_split2')} и {f3('en_typo_fix')} п.п. (порог: не ниже −2). Порог **{'выполнен' if holds else 'не выполнен'}**.")
    REP.append("\n**Вред от искажения на выходе модели.** Насколько хуже модель предсказывает настоящее продолжение текста после искажённого слова, чем после того же слова без искажения; "
               "бит на токен продолжения, меньше — лучше. «Снижение» — на сколько процентов вред у дообучения с шумом меньше, чем у дообучения без шума.\n")
    REP.append(md(pd.DataFrame([{"искажение": r["label"], "язык": LANG[r["lang"]], "примеров": r["n"], "до дообучения": fmt(r["base"], r["base_lo"], r["base_hi"], pct=False, d=3),
                                 "без шума": fmt(r["clean"], r["clean_lo"], r["clean_hi"], pct=False, d=3), "с шумом": fmt(r["noise"], r["noise_lo"], r["noise_hi"], pct=False, d=3),
                                 "снижение, %": fmt(r["red"], r["red_lo"], r["red_hi"], d=0)} for r in lrows])))
    pre = "показатель записан в протокол после этих данных, здесь он описательный" if base == "qwen05" else "показатель записан в протокол до этих данных"
    REP.append(f"\n**Г3а и Г3б ({pre}).** Русский, опечатки MulTypo: снижение {fmt(*g3a, d=0)}% (порог 25%): **{'выполнен' if holds_a else 'не выполнен'}**. "
               f"Русский, естественные опечатки: снижение {fmt(*g3b, d=0)}% (порог 10%): **{'выполнен' if holds_b else 'не выполнен'}**.")
    REP.append("\nЦена: потеря на тексте без искажений, бит на токен продолжения. " + "; ".join(
        f"{LANG[r['lang']]} — до дообучения {r['base']:.3f}, без шума {r['clean']:.3f}, с шумом {r['noise']:.3f}, разность {fmt(r['diff'], r['diff_lo'], r['diff_hi'], pct=False, d=3)}" for r in crows) + ".")
    REP.append(f"\nКачество на чистом тексте, бит на символ (меньше — лучше): русский — до дообучения {bpc['base']['ru']:.3f}, без шума {bpc['clean']['ru']:.3f}, с шумом {bpc['noise']['ru']:.3f}; "
               f"английский — {bpc['base']['en']:.3f}, {bpc['clean']['en']:.3f}, {bpc['noise']['en']:.3f}.")
    if logs:
        REP.append("\nОшибка на отложенных абзацах в начале и в конце дообучения (натуральный логарифм, на один токен; меньше — лучше):\n")
        REP.append(md(pd.DataFrame([{"прогон": n, "шагов": v["steps"], "чистый вход: начало → конец": f"{v['start_clean']:.3f} → {v['end_clean']:.3f}",
                                     "вход с шумом: начало → конец": f"{v['start_noise']:.3f} → {v['end_noise']:.3f}"} for n, v in logs.items()])))


# numerical noise and the full-precision check of G3a / G3b
def precision():
    js = [json.loads(f.read_text()) for f in sorted(OUT.glob("batch_noise_*.json"))]
    names = {c: [f"qwen_{c}_s{s}_f32" for s in (0, 1)] for c in ("clean", "noise")}
    have = all((OUT / f"exp1_typo_{n}.parquet").exists() and (DONE / f"typo_{n}").exists() for ns in names.values() for n in ns)
    if not js and not have:
        return
    REP.append("\n# Проверка: числовой шум на второй машине\n")
    if js:
        REP.append("Одни и те же тексты посчитаны пачками по 4 и по 32. В пониженной точности (bfloat16) на видеокарте NVIDIA результат зависит от состава пачки; в полной точности (float32) не зависит.\n")
        REP.append(md(pd.DataFrame([{"модель": NAMES.get(j["model"], j["model"]), "точность": j["dtype"], "текстов": j["n"], "средняя потеря на продолжение, нат": f"{j['mean_total_nll']:.1f}",
                                     "расхождение: среднее": f"{j['mean_abs']:.4f}", "95-й процентиль": f"{j['p95']:.4f}", "наибольшее": f"{j['max']:.4f}",
                                     "тот же следующий токен, %": f"{j['same_next_token'] * 100:.1f}"} for j in js])))
        REP.append("\nШум не имеет направления и при усреднении по сотням примеров гасится, но для отдельного примера он заметен. Поэтому подмена векторов на этой машине считалась в полной точности.")
    if have:
        rows = []
        for key_, lab, filt in (("typo", "опечатки MulTypo", lambda d: d[(d.grp == "typo") & (d.seg == "canon") & (d.real_word == 0)]),
                                ("natural", "естественные опечатки", lambda d: d[(d.grp == "natural") & (d.seg == "canon") & (d.real_word == 0)])):
            for suffix, prec in (("", "bfloat16"), ("_f32", "float32")):
                conds = {c: [f"qwen_{c}_s{s}{suffix}" for s in (0, 1)] for c in ("clean", "noise")}
                x = _ft_loss(conds, filt); g = x[x.lang == "ru"]; cb = ClusterBoot(g.passage.values)
                (a, ba), (b, bb) = cb.ratio(g.noise.values, g.tok.values), cb.ratio(g.clean.values, g.tok.values); r = ClusterBoot.ci(1 - a / b, 1 - ba / bb)
                rows.append({"искажение, русский": lab, "точность расчёта": prec, "примеров": len(g), "без шума, бит/токен": f"{b:.3f}", "с шумом": f"{a:.3f}", "снижение, %": fmt(*r, d=0)})
        table(rows, "G3_qwen_precision")
        REP.append("\nГлавный результат эксперимента 3 (вред от опечатки после дообучения с шумом и без) пересчитан в полной точности:\n"); REP.append(md(pd.DataFrame(rows)))


# the same measurement on two machines
def xdevice():
    a, b = OUT / "exp1_split_qwen.parquet", OUT / "exp1_split_qwen_base.parquet"
    if not (a.exists() and b.exists() and (DONE / "split_qwen_base").exists()):
        return
    m = pd.read_parquet(a).merge(pd.read_parquet(b), on=["id", "cond"], suffixes=("_a", "_b")); m = m[(m.dev_a == 0) & (m.pieces_a == m.pieces_b)]
    if len(m) < 100:
        return
    rows = [{"показатель": lab, "примеров": len(m), "Mac, %": f"{m[c + '_a'].mean() * 100:.1f}", "Spark, %": f"{m[c + '_b'].mean() * 100:.1f}",
             "совпало по отдельным словам, %": f"{(m[c + '_a'] == m[c + '_b']).mean() * 100:.1f}"}
            for c, lab in (("read_L4", "слово читается из вектора, состояние 4"), ("agree0", "тот же следующий токен"), ("copy_ok", "контроль копирования"))]
    table(rows, "xdevice_qwen")
    REP.append("\n# Проверка: одно и то же измерение на двух машинах\n")
    REP.append("Эксперимент 1а для основной модели посчитан на Mac (видеочип Apple) и повторно на части слов на Spark (видеокарта NVIDIA). Те же слова, те же куски.\n")
    REP.append(md(pd.DataFrame(rows)))


# experiment 1b: a multi-token word glued into one new token
def merge(model):
    p = OUT / f"exp1_merge_{model}.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p); d = d[d.dev == 0].copy(); d["dbits"] = (d.nll - d.canon_nll) / LN2; d["tk"] = d.n_cont.clip(lower=1); rows = []
    for lang in ("en", "ru"):
        for cond in ("canon", "merged"):
            g = d[(d.lang == lang) & (d.cond == cond)]
            if len(g) < 30: continue
            r = dict(model=model, lang=lang, cond=cond, n=len(g), tokens=round(g.n_tok.mean(), 2))
            for l in (4, 6, 8):
                r[f"read_L{l}"], r[f"read_L{l}_lo"], r[f"read_L{l}_hi"] = ci(g, f"read_L{l}")
            r["agree0"], r["agree0_lo"], r["agree0_hi"] = ci(g, "agree0"); r["dbit"], r["dbit_lo"], r["dbit_hi"] = ci(g, "dbits", den="tk"); rows.append(r)
    table(rows, f"merge_{model}")
    REP.append(f"\n## Эксперимент 1б. Составное слово одним новым токеном, без обучения — {NAMES.get(model, model)}\n")
    REP.append(f"Слово из нескольких токенов заменено одним новым токеном, вектор которого получен из состояния 10 (точность отображения на отложенных словах: косинус {d.heldout_cos.iloc[0]:.2f}). "
               "Сравнение с обычной нарезкой того же слова в том же тексте.\n")
    REP.append(md(pd.DataFrame([{"язык": LANG[r["lang"]], "что подано": {"canon": "обычные куски", "merged": "один новый токен"}[r["cond"]], "слов": r["n"], "токенов": r["tokens"],
                                 "слово читается, сост. 4": fmt(r["read_L4"], r["read_L4_lo"], r["read_L4_hi"]), "сост. 8": fmt(r["read_L8"], r["read_L8_lo"], r["read_L8_hi"]),
                                 "тот же следующий токен": fmt(r["agree0"], r["agree0_lo"], r["agree0_hi"]), "потеря, бит/токен": fmt(r["dbit"], r["dbit_lo"], r["dbit_hi"], pct=False, d=3)} for r in rows])))


# Belebele for every variant of the main model
def vocab():
    b = OUT / "tasks_qwen_base.parquet"
    if not b.exists():
        return
    key = ["q", "lang", "rate", "passage"]; base = pd.read_parquet(b)[key + ["correct"]].rename(columns={"correct": "b"}); rows = []
    variants = [("qwen_base", "Qwen2.5-1.5B, исходный словарь")] + [(f"qwen_vocab{n}", f"+ наш словарь без обучения, {n} слов") for n in (1000, 5000, 20000)] + \
               [("ruadapt", "RuAdapt-Qwen2.5-1.5B (готовый русский словарь, новые токены дообучены)"), ("qwen_clean", "Qwen + дообучение без шума (среднее двух прогонов)"),
                ("qwen_noise", "Qwen + дообучение с шумом (среднее двух прогонов)")]
    for name, lab in variants:
        files = [OUT / f"tasks_{name}_s{s}.parquet" for s in (0, 1)] if name in ("qwen_clean", "qwen_noise") else [OUT / f"tasks_{name}.parquet"]
        if not all(f.exists() for f in files): continue
        d = None
        for k, f in enumerate(files):
            x = pd.read_parquet(f)[key + ["correct"]].rename(columns={"correct": f"c{k}"}); d = x if d is None else d.merge(x, on=key)
        d["x"] = d[[c for c in d.columns if c.startswith("c") and c[1:].isdigit()]].mean(axis=1); m = base.merge(d[key + ["x"]], on=key)
        jp = OUT / f"tasks_{name}.json"; j = json.loads(jp.read_text()) if jp.exists() else {}
        for lang in ("ru", "en"):
            for r in (0.0, 0.3, 0.5):
                g = m[(m.lang == lang) & (m.rate == r)]; cb = ClusterBoot(g.passage.values)
                a = ClusterBoot.ci(*cb.ratio(g.x.values)); dd = ClusterBoot.ci(*cb.ratio((g.x - g.b).values))
                rows.append(dict(variant=name, label=lab, lang=lang, rate=r, n=len(g), acc=a[0], lo=a[1], hi=a[2], diff=dd[0], diff_lo=dd[1], diff_hi=dd[2],
                                 tokens_per_ru_word=j.get("tokens_per_ru_word", {}).get(str(r)), share_replaced=j.get("share_ru_words_replaced", {}).get(str(r))))
    t = table(rows, "belebele_variants")
    REP.append("\n# Тест на понимание текста (Belebele): исходная модель, наш словарь, RuAdapt, дообучение\n")
    REP.append("450 вопросов с четырьмя вариантами ответа на язык; случайный ответ даёт 25%. В скобках — разность с исходной моделью на тех же вопросах, п.п., и её 95% интервал. "
               "«Наш словарь»: самые частые русские словоформы Википедии, которые Qwen режет на куски, добавлены целыми токенами; вектор нового токена получен из состояния 10 без обучения.\n")
    for lang in ("ru", "en"):
        show = []
        for name, lab in variants:
            g = t[(t.variant == name) & (t.lang == lang)]
            if not len(g): continue
            r = {"вариант": lab}
            for rate, col in ((0.0, "без опечаток"), (0.3, "опечатки в 30% слов"), (0.5, "опечатки в 50% слов")):
                x = g[g.rate == rate].iloc[0]
                r[col] = f"{x.acc * 100:.1f}" if name == "qwen_base" else f"{x.acc * 100:.1f} ({x['diff'] * 100:+.1f} [{x.diff_lo * 100:.1f}; {x.diff_hi * 100:.1f}])"
            x0 = g[g.rate == 0.0].iloc[0]
            if lang == "ru": r["токенов на русское слово"] = "" if pd.isna(x0.tokens_per_ru_word) else f"{x0.tokens_per_ru_word:.2f}"
            show.append(r)
        REP.append(f"\n{LANG[lang].capitalize()} текст, точность, %:\n"); REP.append(md(pd.DataFrame(show)))
    REP.append("\nАнглийские тексты при добавлении русских слов в словарь не меняются; разброс в 0,2–0,4 п.п. в этих строках — шум расчёта (другой состав пачек при вычислениях в bfloat16).")


for m in models:
    REP.append(f"\n# {NAMES.get(m, m)}")
    split(m); merge(m); typo(m); patch(m); restore(m)
for b in ("qwen05", "qwen"):
    finetune(b)
vocab()
xdevice()
precision()
notes = OUT / "deviations.md"
if notes.exists():
    REP.append("\n" + notes.read_text(encoding="utf-8").strip())
(OUT / "report.md").write_text("# Результаты экспериментов (v3)\n\nСлова из отложенной части исключены. В квадратных скобках 95% доверительные интервалы (бутстрэп по текстам).\n"
                                + "\n".join(REP) + "\n", encoding="utf-8")
print("\n".join(REP))

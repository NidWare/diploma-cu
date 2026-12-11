"""Figures for the НИР report (docx): results/v3/figures/report_*.png, Times New Roman, the same two colors as the slides."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; TAB = ROOT / "results" / "v3" / "tables"; FIG = ROOT / "results" / "v3" / "figures"
EN, RU, GRID = "#2A5FA0", "#D9642B", "#DDD7CC"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6B7280", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220})
comma = lambda x, d=0: f"{x:.{d}f}".replace(".", ",")
pctfmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")

# 1. readability by layer: whole word and two tokens
sp = pd.read_csv(TAB / "split_qwen.csv"); L = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16]
fig, ax = plt.subplots(figsize=(6.3, 3.7))
for lang, col, name in (("en", EN, "английский"), ("ru", RU, "русский")):
    for cond, ls, lab in (("whole", "-", "целое слово"), ("split2", "--", "два токена")):
        r = sp[(sp.lang == lang) & (sp.cond == cond)].iloc[0]
        ax.plot(L, [r[f"read_L{l}"] * 100 for l in L], ls, color=col, lw=1.8, marker="o", ms=3.5, label=f"{name}, {lab}")
ax.set_xlabel("после слоя l"); ax.set_ylabel("читаемость R"); ax.set_ylim(0, 102); ax.yaxis.set_major_formatter(pctfmt); ax.set_xticks(L)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "report_split.png"); plt.close(fig)

# 2. restored share by layer
pt = pd.read_csv(TAB / "patch_qwen.csv")
fig, ax = plt.subplots(figsize=(6.3, 3.7))
for grp, col, name in (("en/typo", EN, "английский"), ("ru/typo", RU, "русский")):
    g = pt[pt.group == grp].sort_values("state")
    ax.plot(g.state, g.total * 100, "-", color=col, lw=1.8, marker="o", ms=3.5, label=f"{name}, всё продолжение")
    ax.plot(g.state, g.rest * 100, "--", color=col, lw=1.5, marker="o", ms=3, label=f"{name}, дальние токены")
ax.axvline(6, color="#6B7280", lw=1, ls=":"); ax.text(6.3, 4, "слой 6", color="#6B7280", fontsize=10)
ax.set_xlabel("после слоя l"); ax.set_ylabel("возвращённая доля вреда ρ"); ax.set_ylim(0, 102); ax.yaxis.set_major_formatter(pctfmt)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "report_patch.png"); plt.close(fig)

# 3. damage from typos before / after fine-tuning
fl = pd.read_csv(TAB / "finetune_loss_qwen.csv"); fl = fl[fl.group == "typo"]
conds = [("base", "исходная модель"), ("clean", "дообучение без шума"), ("noise", "дообучение с шумом")]
fig, ax = plt.subplots(figsize=(6.3, 3.1)); w = 0.36
for k, (lang, col, name) in enumerate((("en", EN, "английский"), ("ru", RU, "русский"))):
    r = fl[fl.lang == lang].iloc[0]
    xs = [i + (k - 0.5) * w for i in range(3)]; vals = [r[c] for c, _ in conds]
    err = [[r[c] - r[f"{c}_lo"] for c, _ in conds], [r[f"{c}_hi"] - r[c] for c, _ in conds]]
    ax.bar(xs, vals, w * 0.96, color=col, label=name, yerr=err, capsize=3, error_kw=dict(ecolor="#4A5361", lw=0.8))
    for x, (c_, _), v in zip(xs, conds, vals):
        ax.text(x, r[f"{c_}_hi"] + 0.012, comma(v, 3), ha="center", fontsize=9.5)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in conds]); ax.set_ylabel("вред Δ, бит на токен"); ax.set_ylim(0, 0.48)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(v, 1))); ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "report_train.png"); plt.close(fig)

# 4. cosine vs CKA vs readability
ck = pd.read_csv(TAB / "cka_cos_curves_qwen.csv"); cj = json.loads((ROOT / "results" / "v3" / "cka_vs_cos_qwen.json").read_text())
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.6), sharex=True)
for lang, col, name in (("en", EN, "английский"), ("ru", RU, "русский")):
    rd = cj["outcome"][lang]["split2"]["read"]; ls_ = sorted(int(s) for s in rd)
    axs[0].plot(ls_, [rd[str(s)] * 100 for s in ls_], color=col, lw=1.6, marker="o", ms=2.5, label=name)
    g = ck[(ck.lang == lang) & (ck.cond == "split2")].sort_values("state")
    axs[1].plot(g.state, g.cos_c, color=col, lw=1.6); axs[1].fill_between(g.state, g.cos_c_lo, g.cos_c_hi, color=col, alpha=0.2, lw=0)
    axs[2].plot(g.state, g.cka, color=col, lw=1.6); axs[2].fill_between(g.state, g.cka_lo, g.cka_hi, color=col, alpha=0.2, lw=0)
axs[0].set_title("а) читаемость R", fontsize=11); axs[1].set_title("б) косинус", fontsize=11); axs[2].set_title("в) CKA", fontsize=11)
axs[0].set_ylim(0, 102); axs[0].yaxis.set_major_formatter(pctfmt)
for a in axs[1:]:
    a.set_ylim(0, 1.02); a.set_yticks([0, 0.25, 0.5, 0.75, 1]); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(v, 2)))
for a in axs:
    a.set_xlabel("после слоя l"); a.set_xticks([0, 8, 16, 24])
axs[0].legend(loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "report_cka.png"); plt.close(fig)
print("ok")

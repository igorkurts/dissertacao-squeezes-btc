# -*- coding: utf-8 -*-
"""A regra de identificação na prática (cap. 4).
Mensagem: localmente, as duas corridas parecem parecidas; só o acúmulo revela qual vira cascata.
Dois casos lado a lado (treino, escolhidos por critério):
  A. 16/04/2025 17:20, comprados saindo: vira cascata (Q 2,70 %, M 2,43 %; passa nos dois limiares na 5.ª barra);
  B. 17/02/2025 15:00, comprados saindo: para em Q 0,92 % e M 0,94 %.
Cada caso: (1) velas de 5 min; (2) contratos que saem em cada barra, −Δlog OI^d (%); (3) Q e M acumulados desde o fechamento anterior à
corrida, com o limiar de 1 %, a linha da decisão (fim da corrida, b) e o selo final. Respiro: coluna cinza nas linhas 1 e 2. Duas barras antes e
quatro depois da corrida, em opacidade menor."""
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, saida  # noqa: E402
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter

OUT = saida("regra"); OUT.mkdir(parents=True, exist_ok=True)
COR = {"alta": "#2e7d32", "baixa": "#c62828", "oi": "#34495e", "Q": "#34495e", "M": "#c62828", "ok": "#2e7d32", "nao": "#b71c1c", "respiro": "#9e9e9e"}
from estilo_tese import aplicar, PALETA; aplicar()          # estilo da tese (comum/estilo_tese.py)
CASOS = [("2025-04-16 17:20", "long", "A. Vira cascata"), ("2025-02-17 15:00", "long", "B. Parece igual, mas não vira")]
ANTES, DEPOIS, APAGADO = 2, 4, 0.30

def base():
    d = pd.concat([pd.read_csv(f"{DADOS_BTC}/dataset_tese_btc_5m_{s}.csv", usecols=["date", "open", "high", "low", "close", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; d["r"] = np.log(d.close).diff(); d["dlo"] = np.log(d.oid).diff(); return d

def corrida(d, ini, tipo):
    s = -1 if tipo == "long" else 1; casc = ((d.dlo < 0) & (s*d.r > 0)).values; a = d.index.get_loc(pd.Timestamp(ini)); assert casc[a]; b = a
    while True:
        if b + 1 < len(casc) and casc[b + 1]: b += 1
        elif b + 2 < len(casc) and casc[b + 2]: b += 2
        else: break
    return s, a, b, casc

def velas(ax, x, o, h, l, c, alphas, w=0.62):
    for xi, oi, hi, li, ci, al in zip(x, o, h, l, c, alphas):
        cor = COR["alta"] if ci >= oi else COR["baixa"]
        ax.plot([xi, xi], [li, hi], color=cor, lw=1.0, alpha=al, zorder=3)
        ax.add_patch(Rectangle((xi - w/2, min(oi, ci)), w, max(abs(ci - oi), 1e-6*ci), facecolor="white" if ci >= oi else cor, edgecolor=cor, lw=0.9, alpha=al, zorder=4))          # alta vazada (P&B)
    ax.set_ylim(min(l)*0.9995, max(h)*1.0005)

if __name__ == "__main__":
    d = base()
    fig, axs = plt.subplots(3, 2, figsize=(12.5, 7.6), sharex="col", gridspec_kw={"height_ratios": [1.15, 0.75, 1.1], "hspace": 0.10, "wspace": 0.16})
    for j, (ini, tipo, titulo) in enumerate(CASOS):
        s, a, b, casc = corrida(d, ini, tipo); n = b - a + 1
        idx = np.arange(a - ANTES, b + DEPOIS + 1); x = idx - a + 1                                      # barra 1 = a
        dentro = (idx >= a) & (idx <= b); al = np.where(dentro, 1.0, APAGADO)
        respiro = [xi for xi, ii, m in zip(x, idx, dentro) if m and not casc[ii]]
        ax = axs[0, j]
        velas(ax, x, d.open.iloc[idx].values, d.high.iloc[idx].values, d.low.iloc[idx].values, d.close.iloc[idx].values, al)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v/1e3:.1f}k".replace(".", ",")))
        ax.set_title(f"{titulo}\n{pd.Timestamp(ini):%d/%m/%Y %H:%M}, comprados saindo", loc="left", fontsize=10.5, pad=14)
        if j == 0: ax.set_ylabel("preço (US$)")
        ax = axs[1, j]; sai = 100*(-d.dlo.iloc[idx].values)
        for xi, yi, ai in zip(x, sai, al): ax.bar(xi, yi, width=0.62, color=COR["respiro"] if xi in respiro else COR["oi"], alpha=ai, zorder=3)
        ax.axhline(0, color="#555", lw=0.7)
        if j == 0: ax.set_ylabel("contratos que\nsaem na vela (%)")
        for r_ in respiro:
            for ax_ in axs[:2, j]: ax_.axvspan(r_ - 0.5, r_ + 0.5, color=COR["respiro"], alpha=0.16, lw=0, zorder=1)
            axs[0, j].text(r_, 1.0, "respiro", transform=axs[0, j].get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=COR["respiro"])
        ax = axs[2, j]; kk = np.arange(0, n + DEPOIS + 1); ii = a - 1 + kk; P0, O0 = d.close.iloc[a - 1], d.oid.iloc[a - 1]
        Qk = 100*(1 - d.oid.iloc[ii].values/O0); Mk = 100*s*(d.close.iloc[ii].values/P0 - 1); dentro_k = kk <= n
        for serie, cor, rot in ((Qk, COR["Q"], "Q: contratos que saíram"), (Mk, COR["M"], "M: queda do preço")):
            ax.plot(kk[dentro_k], serie[dentro_k], "-o" if rot.startswith("Q") else "-s", color=cor, lw=2.6, ms=4.5, label=rot, zorder=3)
            ax.plot(kk[n:], serie[n:], "--o" if rot.startswith("Q") else "--s", color=cor, lw=1.6, ms=3.5, alpha=APAGADO + 0.15, zorder=2)
        ax.axhline(1.0, color="#777", ls="--", lw=1.1); ax.axhline(0, color="#555", lw=0.7)
        ax.axvline(n, color="#222", lw=1.3); ax.text(n, 1.0, "decisão", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#222")
        ok = Qk[n] >= 1 and Mk[n] >= 1
        # selo: o símbolo em DejaVu Sans (a serifa não tem ✓/✗), a palavra na fonte da tese
        cor_selo = COR["ok"] if ok else COR["nao"]
        ax.text(0.03, 0.93, "\u2713" if ok else "\u2717", transform=ax.transAxes, va="top", fontsize=14, fontweight="bold", color=cor_selo, fontfamily="DejaVu Sans")
        ax.text(0.03, 0.93, "cascata" if ok else "não cascata", transform=mtransforms.offset_copy(ax.transAxes, fig=fig, x=17, y=0, units="points"),
                va="top", fontsize=14, fontweight="bold", color=cor_selo)
        ax.set_xlabel("velas de 5 min (1 = início da corrida)"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if j == 0: ax.set_ylabel("acumulado desde\no início (%)")
    lim = (min(axs[2, 0].get_ylim()[0], axs[2, 1].get_ylim()[0]), max(axs[2, 0].get_ylim()[1], axs[2, 1].get_ylim()[1]))
    for ax in axs[2]: ax.set_ylim(lim)
    from matplotlib.lines import Line2D                                                                                   # legenda fora dos painéis
    h = [Line2D([0], [0], color=COR["Q"], lw=2.6, marker="o", ms=4.5), Line2D([0], [0], color=COR["M"], lw=2.6, marker="s", ms=4.5),
         Line2D([0], [0], color="#777", lw=1.1, ls="--"), Line2D([0], [0], color="#222", lw=1.3)]
    fig.legend(h, ["Q: contratos que saíram desde o início", "M: queda do preço desde o início", "limiar de 1 %", "decisão (fim da corrida)"],
               loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=4, frameon=False, fontsize=9)
    fig.savefig(OUT/"regra_na_pratica.pdf", bbox_inches="tight"); fig.savefig(OUT/"regra_na_pratica.png", bbox_inches="tight", dpi=180); plt.close(fig)
    print("ok")

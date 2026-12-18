# -*- coding: utf-8 -*-
"""Anatomia de um squeeze e contraexemplos (cap. 4).
(a) o squeeze completo: 05/08/2024, 00h55 (cascata do catálogo; 6 barras).
(b)–(e) contraexemplos do treino, cada um com um ingrediente faltando (candidatos achados por critério):
  (b) contratos saem e o preço não escorrega: 14/10/2024, 12h25, corrida de 4 barras (o preço varia 0,43 % em ±40 min);
  (c) contratos e preço se movem, sem volume: 07/04/2025, 23h30, corrida de 6 velas (contratos −1,67 %, preço −0,85 %, volume 0,75 × o normal;
      a regra também não a aceita, porque o preço fica abaixo de 1 %);
  (d) o preço escorrega sem saída de contratos: os 30 min até 20/01/2025, 06h50;
  (e) saída com o preço, sem reação em cadeia: 05/12/2024, 22h25, uma barra.
Linhas: velas de 5 min; contratos que saem em cada barra, −Δlog OI deflacionado (%); volume da barra relativo à mediana das 24 h anteriores.
As três linhas têm a mesma escala em todas as colunas (o preço, a mesma escala relativa: 11 % de altura). Faixa: o intervalo destacado. Números em `saidas/anatomia/anatomia.json`."""
from pathlib import Path
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, saida  # noqa: E402
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = saida("anatomia"); OUT.mkdir(parents=True, exist_ok=True)
COR = {"alta": "#2e7d32", "baixa": "#c62828", "oi": "#34495e", "vol": "#7f8c8d", "faixa": "#f2c94c", "faixa_cinza": "#9e9e9e"}
from estilo_tese import aplicar, PALETA; aplicar()          # estilo da tese (comum/estilo_tese.py)
# (título, início do intervalo, fim do intervalo [exclusivo], antes, depois, é squeeze?)
CASOS = [("(a) Squeeze: 05/08/2024, 00h55", "2024-08-05 00:55", "2024-08-05 01:25", 8, 12, True),
         ("(b) Contratos saem; o preço\nnão escorrega (14/10/2024)", "2024-10-14 12:25", "2024-10-14 12:45", 8, 10, False),
         ("(c) Contratos e preço se movem,\nsem volume (07/04/2025)", "2025-04-07 23:30", "2025-04-08 00:00", 8, 10, False),
         ("(d) O preço escorrega sem saída\nde contratos (20/01/2025)", "2025-01-20 06:25", "2025-01-20 06:55", 8, 10, False),
         ("(e) Saída com o preço, sem reação\nem cadeia (05/12/2024)", "2024-12-05 22:25", "2024-12-05 22:30", 8, 12, False)]

def base():
    d = pd.concat([pd.read_csv(f"{DADOS_BTC}/dataset_tese_btc_5m_{s}.csv", usecols=["date", "open", "high", "low", "close", "volume", "sum_open_interest_value"], parse_dates=["date"]) for s in ("TRAIN", "TEST")])
    d = d.sort_values("date").drop_duplicates("date").set_index("date"); d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="5min"))
    d["oid"] = d.sum_open_interest_value.where(d.sum_open_interest_value > 0)/d.close; d["sai"] = -100*np.log(d.oid).diff()
    d["vrel"] = d.volume/d.volume.rolling(288, min_periods=100).median().shift(1); return d

def velas(ax, x, o, h, l, c, w=0.62):
    for xi, oi, hi, li, ci in zip(x, o, h, l, c):
        cor = COR["alta"] if ci >= oi else COR["baixa"]
        ax.plot([xi, xi], [li, hi], color=cor, lw=0.9, zorder=3)
        ax.add_patch(Rectangle((xi - w/2, min(oi, ci)), w, max(abs(ci - oi), 1e-6*ci), facecolor="white" if ci >= oi else cor, edgecolor=cor, lw=0.9, zorder=4))          # alta vazada (P&B)
    meio = (min(l) + max(h))/2; ax.set_ylim(meio*(1 - 0.056), meio*(1 + 0.056))          # mesma escala relativa em todas as colunas (11 % de altura)

if __name__ == "__main__":
    d = base(); res = {}
    fig, axs = plt.subplots(3, 5, figsize=(19, 7.6), gridspec_kw={"width_ratios": [1.35, 1, 1, 1, 1], "height_ratios": [1.3, 0.9, 0.9], "hspace": 0.12, "wspace": 0.22})
    for j, (titulo, ini, fim, antes, depois, squeeze) in enumerate(CASOS):
        i0, i1 = d.index.get_loc(pd.Timestamp(ini)), d.index.get_loc(pd.Timestamp(fim)) - 1; idx = np.arange(i0 - antes, i1 + depois + 1); x = idx - i0
        w = d.iloc[idx]; faixa = COR["faixa"] if squeeze else COR["faixa_cinza"]
        velas(axs[0, j], x, w.open.values, w.high.values, w.low.values, w.close.values)
        axs[1, j].bar(x, w.sai.values, width=0.62, color=COR["oi"], zorder=3); axs[1, j].axhline(0, color="#555", lw=0.7)
        axs[2, j].bar(x, w.vrel.values, width=0.62, color=COR["vol"], zorder=3); axs[2, j].axhline(1, color="#333", ls="--", lw=0.9)
        for ax in axs[:, j]: ax.axvspan(-0.5, i1 - i0 + 0.5, color=faixa, alpha=0.28, lw=0, zorder=0)
        axs[0, j].set_title(titulo, loc="left", fontsize=9.5)
        axs[0, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v/1e3:.1f}k".replace(".", ",")))
        axs[2, j].set_xlabel("Velas de 5 minutos (0 = início)")
        for ax in axs[:, j]: ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
        for ax in axs[:2, j]: ax.tick_params(labelbottom=False)
        P0, O0 = d.close.iloc[i0 - 1], d.oid.iloc[i0 - 1]
        res[titulo.split(")")[0] + ")"] = dict(inicio=ini, barras=int(i1 - i0 + 1), contratos_pct=float(100*(d.oid.iloc[i1]/O0 - 1)), preco_pct=float(100*(d.close.iloc[i1]/P0 - 1)),
                                                volume_relativo_medio=float(d.vrel.iloc[i0:i1 + 1].mean()), preco_hora_seguinte_pct=float(100*(d.close.iloc[min(i1 + 12, len(d) - 1)]/d.close.iloc[i1] - 1)))
    ymax_sai = max(a.get_ylim()[1] for a in axs[1]); ymin_sai = min(a.get_ylim()[0] for a in axs[1]); ymax_v = max(a.get_ylim()[1] for a in axs[2])
    for j in range(5):
        axs[1, j].set_ylim(ymin_sai, ymax_sai); axs[2, j].set_ylim(0, ymax_v)
        if j: axs[1, j].tick_params(labelleft=False); axs[2, j].tick_params(labelleft=False)
    axs[0, 0].set_ylabel("Preço (US$)"); axs[1, 0].set_ylabel("Contratos que saem\nna vela (%)"); axs[2, 0].set_ylabel("Volume relativo\n(24 h anteriores = 1)")
    for ax in axs[1:, 0]: ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",").replace("-", "−")))
    H = [Patch(facecolor="white", edgecolor=COR["alta"]), Patch(facecolor=COR["baixa"]), Patch(facecolor=COR["oi"]), Patch(facecolor=COR["vol"]), Line2D([0], [0], color="#333", ls="--", lw=0.9),
         Patch(facecolor=COR["faixa"], alpha=0.5), Patch(facecolor=COR["faixa_cinza"], alpha=0.5)]
    L = ["Vela de alta", "Vela de baixa", "Contratos que saem", "Volume relativo", "Volume normal", "Cascata (squeeze)", "Intervalo do contraexemplo"]
    fig.legend(H, L, loc="lower center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT/"anatomia_squeeze.pdf", bbox_inches="tight"); fig.savefig(OUT/"anatomia_squeeze.png", bbox_inches="tight", dpi=180); plt.close(fig)
    json.dump(res, open(OUT/"anatomia.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))

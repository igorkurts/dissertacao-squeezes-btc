# -*- coding: utf-8 -*-
"""Figura da deflação do OI (cap. 4, "Do valor à quantidade").
Mesmo desenho de `q4_regressao_espuria_delta_oi.py` (funções `_plot_barras_eventos` e `_plot_scatter`, mesma tabela de
eventos, mesmos eixos), com títulos e rótulos em registro formal e a legenda fora dos painéis.
(a) decomposição por squeeze; (b) parte do preço na variação do OI em dólares × retorno de 3 h, com a reta 1:1; (c) variação dos contratos × retorno."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RES_EXPERIMENTOS, saida  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4_regressao_espuria_delta_oi as Q4
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = saida("deflacao"); OUT.mkdir(parents=True, exist_ok=True)
EVENTOS = RES_EXPERIMENTOS / "q4_regressao_espuria_delta_oi_eventos.csv"
pct = FuncFormatter(lambda v, _p: f"{v:.0f} %".replace("-", "−"))

if __name__ == "__main__":
    ev = pd.read_csv(EVENTOS)
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.4), gridspec_kw={"width_ratios": [1.35, 1.05, 1.05]}, constrained_layout=True)
    Q4._plot_barras_eventos(axes[0], ev); axes[0].get_legend().remove()
    y = ev["retorno_evento_pct"].to_numpy(); pad = 0.08*(np.nanmax(y) - np.nanmin(y)); ylim = (float(np.nanmin(y) - pad), float(np.nanmax(y) + pad))
    Q4._plot_scatter(axes[1], ev, x_col="contrib_preco_pct", titulo="x", xlabel="x", diagonal=True, mostrar_legenda=False, mostrar_ylabel=True, ylim=ylim)
    Q4._plot_scatter(axes[2], ev, x_col="contrib_contratos_pct", titulo="x", xlabel="x", diagonal=False, mostrar_legenda=False, mostrar_ylabel=False, ylim=ylim)
    r_b, r_c = ev.contrib_preco_pct.corr(ev.retorno_evento_pct), ev.contrib_contratos_pct.corr(ev.retorno_evento_pct)
    axes[0].set_title("(a) Decomposição da variação do OI em dólares por squeeze", loc="left", fontsize=10); axes[0].set_xlabel("Componentes da variação na hora do squeeze (%)")
    axes[1].set_title(f"(b) Parte do preço no OI em dólares (r = {r_b:.2f})".replace(".", ","), loc="left", fontsize=10); axes[1].set_xlabel("Parte do preço na variação do OI em dólares (%)")
    axes[2].set_title(f"(c) Contratos (r = {r_c:.2f})".replace(".", ","), loc="left", fontsize=10); axes[2].set_xlabel("Variação dos contratos (OI deflacionado) (%)")
    axes[1].set_ylabel("Retorno em 3 horas (%)")
    for ax in axes: ax.xaxis.set_major_formatter(pct)
    for ax in axes[1:]: ax.yaxis.set_major_formatter(pct)
    n = ev.tipo.value_counts()
    H = [Patch(facecolor=Q4.COR_LONG), Patch(facecolor=Q4.COR_SHORT, hatch="////", edgecolor="white"), Patch(facecolor=Q4.COR_PRECO),
         Line2D([0], [0], marker="o", color="w", markerfacecolor=Q4.COR_TOTAL, markersize=6),
         Line2D([0], [0], marker="o", color="w", markerfacecolor=Q4.COR_LONG, markersize=8), Line2D([0], [0], marker="s", color="w", markerfacecolor=Q4.COR_SHORT, markersize=8),
         Line2D([0], [0], color=Q4.COR_REF, lw=1.1, ls=(0, (4, 3)))]
    L = ["Contratos (long squeeze)", "Contratos (short squeeze)", "Preço", "Variação do OI em dólares",
         f"Long squeeze (n = {n.get('long', 0)})", f"Short squeeze (n = {n.get('short', 0)})", "Reta 1:1"]
    fig.legend(H, L, loc="outside lower center", ncol=7, frameon=False, fontsize=9)
    fig.savefig(OUT/"deflacao_oi.pdf", bbox_inches="tight"); fig.savefig(OUT/"deflacao_oi.png", bbox_inches="tight", dpi=150); plt.close(fig)
    json.dump({"n": int(len(ev)), "r_parte_preco_ret3h": float(r_b), "r_contratos_ret3h": float(r_c), "r_oi_dolares_inteiro_ret3h": float(ev.delta_oi_valor_pct.corr(ev.retorno_evento_pct))},
              open(OUT/"deflacao.json", "w"), indent=1)
    print("ok", round(r_b, 3), round(r_c, 3))

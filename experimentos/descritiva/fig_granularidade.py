# -*- coding: utf-8 -*-
"""Granularidade (cap. 4, fig:granularidade): a cascata de 10/10/2025 vista com o OI deflacionado e a intensidade
em 5 min e em 1 h.
Saída: `saidas/escala/granularidade.{pdf,png}`."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import sys; sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RAIZ, RES_EXPERIMENTOS, saida  # noqa: E402
MF = RAIZ; OUT = saida("escala"); OUT.mkdir(parents=True, exist_ok=True)
COR_5M, COR_SIG, COR_T0, COR_C = "#9aa0a6", "#1F77B4", "#2f2f2f", "#C62828"
GRID, SPINE = "#d9d9d9", "#b8b8b8"
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
                     "ytick.labelsize": 8.8, "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 240, "savefig.facecolor": "white",
                     "axes.facecolor": "white", "grid.color": GRID, "grid.linewidth": 0.62, "grid.alpha": 0.68})
def econ(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_color(SPINE); ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(length=0); ax.grid(True, axis="y", color=GRID, lw=0.62, alpha=0.68); ax.grid(True, axis="x", color=GRID, lw=0.5, alpha=0.40)
def carrega(suf):
    d = pd.concat([pd.read_csv(MF/f"dados/btc/dataset_tese_btc{suf}_{s}.csv", parse_dates=["date"]) for s in ("TRAIN", "TEST")]).sort_values("date").drop_duplicates("date").set_index("date")
    oi = d["sum_open_interest_value"].where(d["sum_open_interest_value"] > 0)/d["close"]; d["oi_defl"] = oi
    q = np.clip(-np.log(oi).diff(), 0, None); x = q*d["volume"]
    d["D"] = (x > 0).astype(float).where(x.notna()); d["iota"] = np.log(x.where(x > 0)); return d

if __name__ == "__main__":
    d5, d1 = carrega("_5m"), carrega(""); t0 = pd.Timestamp("2025-10-10 21:20:00"); A_, B_ = pd.Timestamp("2025-10-10 19:00"), pd.Timestamp("2025-10-10 23:55")
    w5 = d5.loc[A_: B_].copy(); w5["min"] = (w5.index - t0).total_seconds()/60
    w1 = d1.loc[A_ - pd.Timedelta(hours=1): B_].copy(); w1["fim"] = (w1.index + pd.Timedelta(minutes=55) - t0).total_seconds()/60
    w1 = w1[(w1["fim"] >= w5["min"].min()) & (w1["fim"] <= w5["min"].max() + 5)]
    base = float(w5["oi_defl"].iloc[0]); w5["n"] = 100*w5["oi_defl"]/base; w1["n"] = 100*w1["oi_defl"]/base
    # velas da cascata pelo catálogo (`fim` é exclusivo: vela seguinte à última)
    CAT = pd.read_csv(RES_EXPERIMENTOS/"catalogo_cascatas.csv", parse_dates=["inicio", "fim"]); ec = CAT[CAT.inicio == t0].iloc[0]
    casc = (w5.index >= ec.inicio) & (w5.index < ec.fim) & (w5["D"] == 1).values; dur = (ec.fim - ec.inicio).total_seconds()/60
    print("cascata do catálogo:", ec.inicio, ec.fim, "velas", int(ec.barras), "Q", round(ec.Q, 2), "| velas pintadas:", int(casc.sum()))
    if int(casc.sum()) != int(ec.barras): raise SystemExit("VELAS DA CASCATA NÃO BATEM COM O CATÁLOGO — PARAR")
    fig, axs = plt.subplots(2, 1, figsize=(10.4, 7.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}, layout="constrained")
    a = axs[0]
    a.plot(w5["min"] + 5, w5["n"], color=COR_5M, lw=1.2, zorder=2, marker="o", ms=2.2)
    a.plot(w1["fim"], w1["n"], color=COR_SIG, lw=2.4, zorder=4, marker="o", ms=6, mfc="white", mec=COR_SIG, mew=1.6)
    a.axvspan(0, dur, color=COR_C, alpha=0.07, lw=0, zorder=0)
    a.set_ylabel("Índice (19h00 = 100)"); a.set_title("(a) Open interest deflacionado", loc="left", color="#2f2f2f", pad=8); econ(a)
    a = axs[1]
    for _, r in w1.iterrows():
        if r["D"] == 1: a.hlines(r["iota"], r["fim"] - 60 + 5, r["fim"] + 5, color=COR_SIG, lw=3.0, zorder=4)
    m = (w5["D"] == 1).values
    a.vlines(w5.loc[m & ~casc, "min"] + 2.5, -8, w5.loc[m & ~casc, "iota"], color=COR_5M, lw=1.0, zorder=2); a.plot(w5.loc[m & ~casc, "min"] + 2.5, w5.loc[m & ~casc, "iota"], "o", color=COR_5M, ms=3.5, zorder=3)
    a.vlines(w5.loc[casc, "min"] + 2.5, -8, w5.loc[casc, "iota"], color=COR_C, lw=1.6, zorder=3); a.plot(w5.loc[casc, "min"] + 2.5, w5.loc[casc, "iota"], "o", color=COR_C, ms=5, zorder=5)
    a.axvspan(0, dur, color=COR_C, alpha=0.07, lw=0, zorder=0); a.set_ylim(-8, 12.5)
    a.set_ylabel(r"Intensidade $\iota_t$"); a.set_title("(b) Intensidade da desalavancagem", loc="left", color="#2f2f2f", pad=8); econ(a)
    from matplotlib.ticker import FuncFormatter
    for a in axs: a.axvline(0, color=COR_T0, lw=0.9, ls=(0, (2, 2)), alpha=0.7, zorder=1); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",").replace("-", "−")))
    axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace("-", "−")))
    axs[1].set_xlabel("Minutos desde o início da cascata (10/10/2025, 21h20 UTC)"); axs[1].set_xlim(w5["min"].min(), w5["min"].max() + 5); axs[1].set_xticks(np.arange(-120, 181, 30))
    H = [Line2D([], [], color=COR_5M, marker="o", ms=4, lw=1.2), Line2D([], [], color=COR_SIG, marker="o", ms=6, mfc="white", mec=COR_SIG, lw=2.4),
         Line2D([], [], color=COR_C, marker="o", ms=5, lw=1.6), Line2D([], [], color=COR_SIG, lw=3.0), Patch(color=COR_C, alpha=0.15), Line2D([], [], color=COR_T0, ls=(0, (2, 2)), lw=0.9)]
    fig.legend(H, ["Velas de 5 minutos", "Velas de 1 hora (fechamento da hora)", "Velas de 5 minutos da cascata", "Intensidade horária (horas com queda)",
                   f"Duração da cascata (21h20–{ec.fim:%H}h{ec.fim:%M})", "Início da cascata"], loc="outside lower center", ncol=3, frameon=False, fontsize=9.2)
    fig.savefig(OUT/"granularidade.pdf", bbox_inches="tight"); fig.savefig(OUT/"granularidade.png", bbox_inches="tight", dpi=180); plt.close(fig); print("ok")

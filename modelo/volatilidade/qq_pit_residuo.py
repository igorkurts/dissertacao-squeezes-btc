# -*- coding: utf-8 -*-
"""Residuo padronizado do nivel-local gaussiano: QQ + PIT. Minimalista.

Sem texto sobre os dados: titulo formal, legenda nomeada, numeros
(nu, dp) ficam no caption do LaTeX. Duas ideias proximas: (a) QQ e (b) PIT do mesmo z.
"""
from __future__ import annotations
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-qq")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import probplot

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RES_MODELO, SAIDAS
RES = RES_MODELO
OUT = SAIDAS / "figuras-png" / "modelo"
OUT_PDF = SAIDAS / "figuras" / "modelo"               # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)
d = np.load(RES / "passo2_residuo.npz"); z = d["z"]; pit = d["pit"]

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.62,
    "axes.spines.top": False, "axes.spines.right": False})
INK, VOL = "#2c3e50", "#EF8A17"     # laranja = volatilidade / residuo gaussiano; tinta = referencia

fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.5))

# (a) QQ
(osm, osr), _ = probplot(z, dist="norm")
ax[0].scatter(osm, osr, s=9, alpha=0.35, color=VOL, edgecolors="none", zorder=3)
lim = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
ax[0].plot(lim, lim, color=INK, ls="--", lw=1.2, zorder=2)
ax[0].set_xlabel("quantis teóricos  N(0,1)"); ax[0].set_ylabel("quantis amostrais de $\\tilde{z}_t$")
ax[0].set_title("Painel A — QQ do resíduo", loc="left")
ax[0].legend(handles=[Line2D([0], [0], marker="o", ls="none", color=VOL, ms=6, alpha=0.8,
                             label="resíduo $\\tilde{z}_t$"),
                      Line2D([0], [0], color=INK, ls="--", lw=1.2, label="reta N(0,1)")],
             loc="upper left", frameon=True, fontsize=8.8, framealpha=1.0)

# (b) PIT
ax[1].hist(pit, bins=np.linspace(0, 1, 21), color=VOL, alpha=0.55, edgecolor=INK,
           linewidth=0.5, density=True, zorder=2)
ax[1].axhline(1.0, color=INK, ls="--", lw=1.3, zorder=3)
ax[1].set_xlabel("$\\mathrm{PIT} = \\Phi(\\tilde{z}_t)$"); ax[1].set_ylabel("densidade")
ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1.5)
ax[1].set_title("Painel B — PIT do resíduo", loc="left")
ax[1].legend(handles=[Patch(fc=VOL, alpha=0.55, ec=INK, label="PIT $=\\Phi(\\tilde{z}_t)$"),
                      Line2D([0], [0], color=INK, ls="--", lw=1.3, label="uniforme")],
             loc="upper right", frameon=True, fontsize=8.8, framealpha=1.0)

# Sem título geral (ABNT): o título fica no \caption.
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "qq_pit_residuo.png", bbox_inches="tight")
fig.savefig(OUT_PDF / "qq_pit_residuo.pdf", bbox_inches="tight")
plt.close(fig)
print("salvo:", OUT / "qq_pit_residuo.png", "+ PDF")

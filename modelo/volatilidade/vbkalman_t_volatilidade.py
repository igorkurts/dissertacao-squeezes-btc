# -*- coding: utf-8 -*-
"""Residuo de observacao log r^2: Kalman gaussiano vs VB-Kalman-t, lado a lado.

Minimalista (sem texto sobre os dados). Duas figuras quase iguais
lado a lado: o gaussiano foge na cauda esquerda; o VB-Kalman-t endireita. Numeros
(nu_obs=5,42; curtose +1,8 -> -0,05; LB z^2=0,003) ficam no caption do LaTeX.
"""
from __future__ import annotations
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-b5")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import probplot

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import RES_MODELO, SAIDAS
RES = RES_MODELO
OUT = SAIDAS / "figuras-png" / "modelo"
OUT_PDF = SAIDAS / "figuras" / "modelo"               # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)
d = np.load(RES / "passo2C_vbkalman.npz"); zg = d["zobs_g"]; zc = d["zc"]

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.62,
    "axes.spines.top": False, "axes.spines.right": False})
INK = "#2c3e50"; VOL_G = "#EF8A17"; VOL_T = "#C0392B"   # laranja = Kalman gaussiano; vermelho = VB-Kalman-t

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.7), sharex=True, sharey=True)
for a, zz, col, mk, tit in [(ax[0], zg, VOL_G, "o", "Painel A — Kalman gaussiano"),
                            (ax[1], zc, VOL_T, "^", "Painel B — VB-Kalman-$t$")]:
    (osm, osr), _ = probplot(zz, dist="norm")
    a.plot([-4.4, 4.4], [-4.4, 4.4], color=INK, ls="--", lw=1.1, zorder=2)
    a.scatter(osm, osr, s=12, alpha=0.32, color=col, marker=mk, edgecolors="none", zorder=3)
    a.set_xlim(-4.4, 4.4); a.set_ylim(-8.5, 6.0)
    a.set_xlabel("quantis teóricos  N(0,1)")
    a.set_title(tit, loc="left")
ax[0].set_ylabel("quantis do resíduo de observação $\\log r_t^2$")

# Sem título geral (ABNT): o título fica no \caption.
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "vbkalman_t_volatilidade.png", bbox_inches="tight")
fig.savefig(OUT_PDF / "vbkalman_t_volatilidade.pdf", bbox_inches="tight")
plt.close(fig)
print("salvo:", OUT / "vbkalman_t_volatilidade.png", "+ PDF")

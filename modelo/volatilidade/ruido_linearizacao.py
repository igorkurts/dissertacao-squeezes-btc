# -*- coding: utf-8 -*-
"""Ruido da linearizacao (log chi^2): forma e escala, em formato de DISTRIBUICAO.

Minimalista (sem texto sobre os dados). Mostra por que o real e' diferente do
teorico: o ruido real (inovacao de log r^2 no BTC) segue a forma
log chi^2 (assimetrico a esquerda), so um pouco mais largo (convolucao com o estado).
  (a) FORMA: densidade do ruido real (hist) vs log chi^2 (teorico) vs Normal/QML.
  (b) ESCALA: densidade do ruido de observacao (largo) vs inovacao do estado sigma_v (agulha).
Numeros (Var 4,93; sigma_v^2 0,028; SNR 174x) ficam no caption do LaTeX. KSC no rodape.
"""
from __future__ import annotations
import os, math
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-b2")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import norm

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, SAIDAS
OUT = SAIDAS / "figuras-png" / "modelo"
OUT_PDF = SAIDAS / "figuras" / "modelo"               # PDF
OUT.mkdir(parents=True, exist_ok=True); OUT_PDF.mkdir(parents=True, exist_ok=True)
H = math.pi ** 2 / 2.0; C = -1.2704; QRW = 0.02843; svRW = math.sqrt(QRW)

# ---- ruido de observacao REAL: inovacao log r^2 - h_pred (Kalman RW) ----
fr = []
for s in ["TRAIN", "TEST"]:
    a = pd.read_csv(DADOS_BTC / f"dataset_tese_btc_{s}.csv", parse_dates=["date"]); a["split"] = s; fr.append(a)
df = pd.concat(fr, ignore_index=True).sort_values("date").reset_index(drop=True)
tr = (df["split"] == "TRAIN").values; close = df["close"].to_numpy(float)
y = np.concatenate([[np.nan], np.diff(np.log(close))]); y = y - np.nanmean(y[tr]); fin = np.isfinite(y)
x = np.log(np.clip(y ** 2, 1e-10, None)) - C; xrun = np.where(fin, x, np.nanmean(x[tr & fin]))
mu = float(np.mean(x[tr & fin])); ap = np.empty(len(x)); P = 1e4; a = mu
for t in range(len(x)):
    ap[t] = a; S = P + H; v = xrun[t] - a; K = P / S; a = a + K * v; P = (1 - K) * P + QRW
vreal = (xrun - ap)[fin]; vreal = vreal - vreal.mean()        # ruido realizado, centrado

# ---- teorico ----
e = np.random.default_rng(0).standard_normal(2_000_000); lc = np.log(e ** 2); lc = lc - lc.mean()
u = np.linspace(-11, 6, 900)
f_lc = np.exp(0.5 * (u - 1.2704) - 0.5 * np.exp(u - 1.2704)) / np.sqrt(2 * np.pi)   # log chi^2 centrado
f_no = norm.pdf(u, 0.0, math.sqrt(H))

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d9d9d9", "grid.linewidth": 0.62, "grid.alpha": 0.62,
    "axes.spines.top": False, "axes.spines.right": False})
# espectro de volatilidade: ouro=real, laranja=ruido logchi2, vermelho=estado; tinta=referencia (Normal)
INK, VOL_OURO, VOL, VOL_VERM = "#2c3e50", "#F4B942", "#EF8A17", "#C0392B"

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6))

# (a) FORMA: real (hist) vs log chi^2 vs Normal
ax[0].hist(vreal, bins=np.linspace(-11, 6, 46), density=True, color=VOL_OURO, alpha=0.45,
           zorder=1, label="ruído real (BTC)")
ax[0].plot(u, f_lc, color=VOL, lw=2.3, zorder=3, label="$\\log\\chi^2_1$ (teórico)")
ax[0].plot(u, f_no, color=INK, lw=1.8, ls=(0, (6, 3)), zorder=3, label="Normal / QML")
ax[0].set_xlim(-11, 6); ax[0].set_ylim(0, 0.255)
ax[0].set_xlabel("ruído de observação (log-variância, centrado)"); ax[0].set_ylabel("densidade")
ax[0].set_title("Painel A — Forma do ruído", loc="left")
ax[0].legend(loc="upper left", frameon=True, fontsize=8.6, framealpha=1.0)

# (b) ESCALA: ruido (largo) vs inovacao do estado (agulha)
ax[1].fill_between(u, 0, f_lc, color=VOL, alpha=0.45, zorder=1, label="ruído de observação ($\\log\\chi^2$)")
us = np.linspace(-1.2, 1.2, 400)
ax[1].plot(us, norm.pdf(us, 0, svRW), color=VOL_VERM, lw=2.4, zorder=3,
           label="inovação do estado $\\sigma_\\eta$ (RW)")
ax[1].fill_between(us, 0, norm.pdf(us, 0, svRW), color=VOL_VERM, alpha=0.20, zorder=2)
ax[1].set_xlim(-11, 6); ax[1].set_ylim(0, 2.45)
ax[1].set_xlabel("log-variância (centrado)"); ax[1].set_ylabel("densidade")
ax[1].set_title("Painel B — Ruído da medida vs inovação do estado", loc="left")
ax[1].legend(loc="upper left", frameon=True, fontsize=8.6, framealpha=1.0)

# Sem título geral (ABNT): o título fica no \caption.
fig.text(0.012, -0.03, "Painel A adaptado de Kim, Shephard e Chib (1998).",
         ha="left", va="top", fontsize=8, color="#9aa0a6", style="italic")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "ruido_linearizacao.png", bbox_inches="tight")
fig.savefig(OUT_PDF / "ruido_linearizacao.pdf", bbox_inches="tight")
plt.close(fig)
print("salvo:", OUT / "ruido_linearizacao.png", "+ PDF")
print(f"   Var(real)={np.var(vreal):.2f} skew={float(pd.Series(vreal).skew()):+.2f} | svRW={svRW:.3f}")

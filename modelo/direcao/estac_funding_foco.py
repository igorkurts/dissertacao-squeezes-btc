# -*- coding: utf-8 -*-
"""Figura final do experimento (corpo): 3 painéis focados — bruto destravado (a),
z padronizado (b) e soma parcial / CUSUM do funding (c). Virada marcada, pré/pós
sombreados em (a)/(b); no painel (c) a soma parcial Sₜ=Σ(f−f̄) faz vértice no degrau,
com banda nula (controle AR(1), blocos 8h) — escolhido sobre o p-deslizante porque
o controle mostrou que o p sozinho não discrimina sinal de ruído. Eixo-x compartilhado,
legenda única no rodapé. 4-painéis e diagnósticos no apêndice. canonico.py."""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-foco")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import SAIDAS
import canonico
from estilo_figuras import aplicar_estilo, clean_axis, salvar, PALETA

SPLIT = pd.Timestamp("2025-07-10"); INI = pd.Timestamp("2025-03-01")
df = canonico.carrega_dados_1h(); df["date"] = pd.to_datetime(df["date"]); df = df.set_index("date")
fr = pd.to_numeric(df["fundingRate"], errors="coerce"); idx = fr.index
fp = fr.shift(1); mu = fp.rolling(720).mean(); sd = fp.rolling(720).std(); z = (fr - mu) / sd  # z_t com fr_t; mu, sd nas 720 h até t-1
m = idx >= INI; FIM = idx[-1]
# blocos 8h (00/08/16 UTC) p/ o controle da banda nula
blk = (idx.as_unit('ns').view('int64') // (8*3600*1_000_000_000)); blk = pd.Series(blk, index=idx)  # as_unit('ns'): no pandas 3 as datas vêm em µs; sem isto cada "bloco de 8 h" vira 8000 h
ublk = blk.unique(); nb = len(ublk); posb = {b: i for i, b in enumerate(ublk)}; bid = blk.map(posb).values

aplicar_estilo(); PNG = SAIDAS / "figuras-png/descritiva"; PNG.mkdir(parents=True, exist_ok=True)
AZ = PALETA["retorno"]; PICO = PALETA["squeeze_pico"]; GOLD = PALETA["squeeze_viz"]
GRY = PALETA["neutro"]; INK = PALETA["tinta"]
LEG = dict(framealpha=1.0, facecolor="white", edgecolor="#cccccc", fontsize=8)

fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(8.6, 8.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.25, 1.0, 1.0]))
def regimes(ax):
    ax.axvspan(INI, SPLIT, color=GRY, alpha=0.06, lw=0)
    ax.axvspan(SPLIT, FIM, color=GOLD, alpha=0.20, lw=0)
    ax.axvline(SPLIT, color=PICO, lw=1.8, ls="--", zorder=4)

# ---- (a) bruto destravado + base de juros ----
yv = fr.values[m]; fmin, fmax = float(np.nanmin(yv)), float(np.nanmax(yv)); pad = 0.12*(fmax-fmin)
regimes(a0)
a0.axhline(1e-4, color=GRY, lw=1.2, ls=":", zorder=3); a0.axhline(0, color="0.75", lw=0.6, zorder=1)
a0.plot(idx[m], yv, color=AZ, lw=1.0, solid_capstyle="round", zorder=2)
a0.set_ylim(fmin-pad, fmax+pad*1.6); a0.set_ylabel(r"$\mathrm{fr}_t$  (funding bruto, fração/8h)", fontsize=9)
clean_axis(a0)
a0.set_title("Funding em torno da virada de fase (10/07/2025)",
             loc="left", fontweight="bold", fontsize=11)

# ---- (b) z padronizado ----
regimes(a1); a1.axhline(0, color="0.75", lw=0.6, zorder=1)
a1.plot(z.index[m], z.values[m], color=AZ, lw=1.0, solid_capstyle="round", zorder=2)
a1.set_ylabel(r"$z_t$  (funding padronizado)", fontsize=9); clean_axis(a1)

# ---- (c) soma parcial / CUSUM do funding com banda nula (controle AR(1), blocos 8h) ----
rec = m; frec = fr.values[rec]; mk = np.isfinite(frec); dts = idx[rec][mk]
Sf = np.cumsum(frec[mk] - frec[mk].mean())
s8 = fr[np.isin(idx.hour, [0, 8, 16])].dropna()
var_pre = float(s8[(s8.index >= INI) & (s8.index < SPLIT)].var())   # variância do regime PRÉ-turn
def null_band(phi, N, seed):
    rng = np.random.default_rng(seed); sig = np.sqrt(var_pre*(1-phi**2)); out = []
    for _ in range(N):
        e = rng.normal(0, sig, nb); x = np.empty(nb); x[0] = rng.normal(0, np.sqrt(var_pre))
        for k in range(1, nb): x[k] = phi*x[k-1] + e[k]
        hv = x[bid][rec][mk]; out.append(np.cumsum(hv - hv.mean()))
    A = np.array(out); return np.percentile(A, 5, 0), np.percentile(A, 95, 0)
lo_e, hi_e = null_band(0.832, 400, 3); lo_i, hi_i = null_band(0.95, 400, 5)
a2.fill_between(dts, lo_i, hi_i, color=GRY, alpha=0.16, lw=0, zorder=1)
a2.fill_between(dts, lo_e, hi_e, color=GRY, alpha=0.30, lw=0, zorder=2)
a2.axhline(0, color="0.75", lw=0.6, zorder=1)
a2.axvline(SPLIT, color=PICO, lw=1.8, ls="--", zorder=4)
a2.plot(dts, Sf, color=AZ, lw=1.7, zorder=5)
kv = int(np.argmin(Sf))
a2.set_ylabel(r"$S_t=\sum(\mathrm{fr}_t-\overline{\mathrm{fr}})$", fontsize=9); clean_axis(a2)

# ---- legenda única no rodapé ----
handles = [Line2D([0],[0], color=PICO, lw=1.8, ls="--"),
           Line2D([0],[0], color=GRY, lw=1.2, ls=":"),
           Patch(facecolor=GRY, alpha=0.06), Patch(facecolor=GOLD, alpha=0.20),
           Line2D([0],[0], color=AZ, lw=1.7),
           Patch(facecolor=GRY, alpha=0.30)]
labs = ["virada de fase (10/07/2025)", "base de juros 0,01%/8h", "pré-virada", "pós-virada",
        r"$S_t$ soma parcial do funding", "banda nula 5–95% (controle)"]
fig.legend(handles, labs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), **LEG)
fig.subplots_adjust(bottom=0.12, hspace=0.12)
# datas do eixo X no formato MM/AAAA (eixo compartilhado -> formata o de baixo)
import matplotlib.dates as mdates
a2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
a2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
for lbl in a2.get_xticklabels():
    lbl.set_rotation(30); lbl.set_ha("right")
# ---- conferência: rótulos dos eixos e somas das séries ----
print("[RÓTULOS depois] (a)", repr(a0.get_ylabel()), "| (b)", repr(a1.get_ylabel()), "| (c)", repr(a2.get_ylabel()))
print(f"[SÉRIES] a:nansum(fr)={np.nansum(yv):.6e} | b:nansum(z)={np.nansum(z.values[m]):.6e} | "
      f"c:sum(Sf)={np.sum(Sf):.6e} vértice={dts[kv].date()}")
salvar(fig, PNG, "estac_funding_foco")
Image.open(PNG/"estac_funding_foco.png").convert("L").save(Path("/tmp")/"_bw_estac_funding_foco.png")
print(f"OK -> figuras-png/descritiva/estac_funding_foco (painel c = CUSUM, vértice em {dts[kv].date()})")

# -*- coding: utf-8 -*-
"""Diagnósticos no RESÍDUO do modelo de direção (parte do funding).

Modelo: r_t = β_t · funding_t + ε_t, com β_t em PASSEIO ALEATÓRIO (RW). O objeto
de TODOS os diagnósticos é o resíduo padronizado ε_t (inovação 1 passo do filtro),
NÃO o retorno bruto. (β≈0 -> ε_t≈retorno, mas conceitualmente é o erro do modelo.)

  1. ACF de ε_t (48 lags), UMA banda ±1,96/√n  -> resíduo branco = fair game.
  2. PIT de ε_t, Normal vs t lado a lado        -> Normal desvia / t cola no uniforme.
  3. QQ de ε_t, Normal vs t, squeezes na cauda  -> extremos fogem da Normal, retos na t.

NÃO entra: retorno bruto; dupla banda da ACF (Normal=t no nível); z² (é Teste B).
Reusa _comum (funding causal 30d = fz24). Estilo cap.3, títulos afirmativos.
"""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-res")
import numpy as np, pandas as pd
from scipy.stats import norm, t as student, kstest, probplot
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import SAIDAS
from _comum import load_real, load_events, fit_rw_hyper, SPLIT
from estilo_figuras import aplicar_estilo, clean_axis, titulo_formal, salvar, acf_formal, PALETA

# ---- dados: r_t e funding_t (fz24 causal 30d) ----
df = load_real()
m = np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
y = df["ret"].values[m]; x = df["fz24"].values[m]
tr = df["tr"].values[m]; dts = pd.DatetimeIndex(df.index[m])
n = len(y)

# ---- resíduo padronizado ε_t do filtro RW-β (inovação 1 passo, causal) ----
se, sn, _ = fit_rw_hyper(y[tr], x[tr])               # hiperparâmetros do RW no TRAIN
def kalman_rw_z(y, x, se, sn, b0=0.0):
    b = b0; P = sn ** 2; z = np.empty(len(y))
    for t in range(len(y)):
        bp = b; Pp = P + sn ** 2; F = x[t] ** 2 * Pp + se ** 2
        e = y[t] - bp * x[t]; z[t] = e / np.sqrt(F)
        K = Pp * x[t] / F; b = bp + K * e; P = Pp * (1 - K * x[t])
    return z
z = kalman_rw_z(y, x, se, sn)
fin = np.isfinite(z); z, tr, dts = z[fin], tr[fin], dts[fin]; nz = len(z)

# ---- números: ν e KS (Normal vs t), por split ----
nu, _, sc = student.fit(z[tr], floc=0.0)
print("[FONTE] resíduo = inovação padronizada 1-passo do filtro RW-β GAUSSIANO do modelo "
      "direcional r_t=β_t·funding_t+ε_t (NÃO retorno bruto, NÃO Teste B). Mesma fonte de P4/P5/P7.")
print(f"n={nz} | se={se:.4f} sn={sn:.2e} | ν(resíduo, TRAIN)={nu:.2f}")
for nome, msk in [("TRAIN", tr), ("TEST", ~tr)]:
    ks_n = kstest(norm.cdf(z[msk]), "uniform"); ks_t = kstest(student.cdf(z[msk] / sc, nu), "uniform")
    print(f"   KS PIT {nome}: Normal p={ks_n.pvalue:.1e} | t-Student p={ks_t.pvalue:.3f}")

# ---- picos de squeeze no resíduo (±12h dos 15 eventos), p/ marcar a cauda ----
ev = load_events(); W = np.timedelta64(12, "h"); dnp = dts.to_numpy(); peak = np.zeros(nz, bool)
for e in pd.to_datetime(ev["evento"]).to_numpy():
    w = np.where((dnp >= e - W) & (dnp <= e + W))[0]
    if len(w): peak[w[int(np.argmax(np.abs(z[w])))]] = True

# ================= figuras (estilo cap.3, títulos afirmativos) ================= #
aplicar_estilo()
PNG = SAIDAS / "figuras-png/modelo"; PNG.mkdir(parents=True, exist_ok=True)
AZUL = PALETA["retorno"]; GRY = PALETA["neutro"]; TINTA = PALETA["tinta"]; VERDE = PALETA["vb_kalman"]
LEG = dict(framealpha=1.0, facecolor="white", edgecolor="#cccccc")

# 1) ACF do resíduo — uma banda (TRAIN)
LAGS = 48; ztr = z[tr]; ntr = len(ztr); ar = acf(ztr, nlags=LAGS, fft=True)
xb = np.arange(1, LAGS + 1); ic = 1.96 / np.sqrt(ntr)
dentro = int(np.sum(np.abs(ar[1:]) <= ic))
marg = int(np.argmax(np.abs(ar[1:]))) + 1; marg_v = float(ar[marg])   # lag marginal (maior |ACF|)
print(f"   ACF ε_t (TRAIN): {dentro}/{LAGS} dentro da banda; lag marginal k={marg} ({marg_v:+.3f})")
fig, ax = plt.subplots(figsize=(7.3, 4.6))
ax.axhspan(-ic, ic, color=AZUL, alpha=0.16, lw=0, zorder=0, label="banda 95% (ruído branco)")
ax.axhline(0, color="black", lw=0.9, alpha=0.6, zorder=1)
ax.vlines(xb, 0, ar[1:], color=AZUL, lw=1.3, alpha=0.6, zorder=2)
ax.scatter(xb, ar[1:], s=18, color=AZUL, zorder=3, label=r"FAC do resíduo $\varepsilon_t$")
ax.scatter([marg], [marg_v], s=48, facecolors="none", edgecolors=TINTA, linewidths=1.1, zorder=4,
           label=f"lag marginal (k={marg})")
# Sem título (ABNT): o título fica no \caption.
clean_axis(ax); ax.set_xlabel("defasagem (horas)"); ax.set_ylabel("autocorrelação")
ax.set_xlim(0.5, LAGS + 0.5); ax.set_ylim(-0.06, 0.06); ax.legend(loc="upper right", **LEG)
salvar(fig, PNG, "acf_residuo_direcao")   # lag marginal fica no marcador circulado + legenda (sem nota cinza)

# 2) PIT do resíduo — Normal vs t lado a lado
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
for a, u, ttl in [(ax[0], norm.cdf(z), "Sob a Normal o PIT desvia do uniforme"),
                  (ax[1], student.cdf(z / sc, nu), "Sob a t-Student o PIT cola no uniforme")]:
    a.hist(u, bins=20, range=(0, 1), density=True, color=AZUL, alpha=0.55, edgecolor="white", lw=0.4, label="PIT (empírico)")
    a.axhline(1, color="black", lw=1.2, ls="--", zorder=3, label="uniforme (ideal)")
    titulo_formal(a, ttl); clean_axis(a); a.set_xlabel(r"PIT = CDF assumida($\varepsilon_t$)")
    a.set_ylim(0, 3.2); a.legend(loc="upper center", **LEG)
ax[0].set_ylabel("densidade")
salvar(fig, PNG, "pit_residuo_normal_vs_t")

# 3) QQ do resíduo — Normal vs t, squeezes na cauda
fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.0))
def qq_panel(a, dist, sparams, titulo, xlab):
    (th, da), _ = probplot(z if dist == "norm" else z / sc, dist=dist, sparams=sparams)
    pk = peak[np.argsort(z)]
    lim = [min(th.min(), da.min()), max(th.max(), da.max())]
    a.plot(lim, lim, "--", color="black", lw=1.0, alpha=0.7, zorder=1, label="referência (diagonal)")
    a.scatter(th[~pk], da[~pk], s=8, color=AZUL, alpha=0.45, lw=0, zorder=2, label=r"resíduo $\varepsilon_t$")
    a.scatter(th[pk], da[pk], s=46, facecolors="none", edgecolors=TINTA, linewidths=1.1, zorder=5,
              label="evento de squeeze (cauda)")
    titulo_formal(a, titulo); clean_axis(a); a.set_xlabel(xlab); a.set_ylabel("quantis do resíduo")
    a.legend(loc="upper left", fontsize=8.0, **LEG)
qq_panel(ax[0], "norm", (), r"Painel A — ajuste à Normal", "quantis teóricos  N(0,1)")
qq_panel(ax[1], "t", (nu,), r"Painel B — ajuste à t-Student  ($\nu\approx$" + f"{nu:.1f})", r"quantis teóricos  $t_\nu$")
# Sem título geral (ABNT): o título fica no \caption.
fig.subplots_adjust(top=0.88)
salvar(fig, PNG, "qq_residuo_normal_vs_t")

# 4) painel duplo ACF(ε_t) | ACF(ε_t²): "média limpa, variância suja" (TRAIN)
z2tr = ztr ** 2
lb = acorr_ljungbox(z2tr, lags=[10], return_df=True)
Q_lb = float(lb["lb_stat"].iloc[0]); p_lb = float(lb["lb_pvalue"].iloc[0])
p_txt = r"p < 10$^{-300}$" if p_lb < 1e-300 else f"p = {p_lb:.1e}"
print(f"   Ljung-Box ε² (TRAIN, lag10): Q={Q_lb:.1f} | {p_txt}")
LARANJA = PALETA["volatilidade"]
fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.7))
acf_formal(ax[0], ztr, ntr, AZUL, r"FAC de $\varepsilon_t$", lags=LAGS)
acf_formal(ax[1], z2tr, ntr, LARANJA, r"FAC de $\varepsilon_t^2$", lags=LAGS)
titulo_formal(ax[0], r"Painel A — FAC de $\varepsilon_t$")
titulo_formal(ax[1], r"Painel B — FAC de $\varepsilon_t^2$")
clean_axis(ax[0]); ax[0].legend(loc="lower right", fontsize=8.0, **LEG)   # canto vazio (lag>40, y<0)
clean_axis(ax[1])   # p-valor Ljung-Box no título da legenda (sem nota cinza)
legb = ax[1].legend(loc="upper right", fontsize=8.0, title=f"Ljung-Box (lag 10): Q={Q_lb:.0f}, {p_txt}", **LEG)
legb.get_title().set_fontsize(7.6)
# Sem título geral (ABNT): o título fica no \caption.
fig.subplots_adjust(top=0.86, wspace=0.18)
salvar(fig, PNG, "acf_residuo_quadrado")

print(f"OK | ACF dentro da banda {dentro}/{LAGS} | figuras: acf_residuo_direcao, pit_residuo_normal_vs_t, qq_residuo_normal_vs_t, acf_residuo_quadrado")

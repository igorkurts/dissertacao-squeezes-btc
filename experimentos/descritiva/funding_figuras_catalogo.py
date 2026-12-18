# -*- coding: utf-8 -*-
"""Figuras da seção do funding — ESTILO UNIFICADO do cap. 3 (J1 / introducao_mld), para outra lista de eventos.

Variante de funding_figuras.py: lê os eventos de EVENTOS_DIR e grava em SAIDA_DIR (ver o uso abaixo dos
imports); as legendas trazem o n de cada split e a tabela da funding_janela é impressa e gravada em CSV.

4 figuras (beats da seção):
  Beat 1  funding_padronizacao          — a variável (z móvel 30 d, defasado/causal)
  Beat 4  funding_ruido_branco          — derrota contemporânea (β≈0, cruzada plana)
  Beat 5  funding_janela                — inversão TRAIN/TEST por janela de acúmulo
  Beat 5  funding_rolling_corr_acumulado— a inversão some no contínuo (dentro do ruído)

Variável da inversão = funding ACUMULADO 24 h (a _zscore fica fora da seção).
Paleta semântica:
  cinza claro = bruto/ruído | preto = tendência | vermelho = exaustão de longs |
  verde = exaustão de shorts | azul-aço = padronizado/referência.

Default: PNG (preview) em figuras-png/descritiva/. Com --pdf: também PDF em figuras/descritiva/.
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-fund")
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import acf, ccf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import COMUM  # noqa: E402
sys.path.insert(0, str(COMUM))
import canonico                                          # fonte única das definições

from caminhos import DADOS_SQUEEZES, SAIDAS            # noqa: E402
DADOS_SQUEEZES = Path(os.environ["EVENTOS_DIR"])   # eventos lidos de EVENTOS_DIR
SAIDAS = Path(os.environ["SAIDA_DIR"])              # saídas gravadas em SAIDA_DIR
# Uso, da raiz do repositório (figura do catálogo, funding_janela):
#   EVENTOS_DIR=dados/entradas_funding/catalogo SAIDA_DIR=saidas/funding_catalogo python experimentos/descritiva/funding_figuras_catalogo.py --pdf

PASTA = SAIDAS  # saidas/
FIG_PDF = PASTA / "figuras" / "descritiva"
FIG_PNG = PASTA / "figuras-png" / "descritiva"
FIG_PNG.mkdir(parents=True, exist_ok=True)

# paleta semântica (cap. 3: J1_estacionaridade_funding / figura_introducao_mld)
BLACK = "#222222"; MID = "#666666"; LIGHT = "#d8d8d8"
STEEL = "#2f6f8f"; BROWN = "#8a4f2a"; GREEN = "#2f7d4f"; RED = "#8f2f2f"
WINS = [8, 16, 24, 48, 72, 96, 168]; ZWIN = 720; ROLL_DAYS = [30, 60, 90]
DASH = (0, (5, 3)); DOT = (0, (1, 2.5))

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "mathtext.fontset": "dejavuserif", "figure.dpi": 150, "savefig.dpi": 260,
    "savefig.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#d5d5d5", "grid.linewidth": 0.55, "grid.alpha": 0.62,
})


def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b8b8b8"); ax.spines["bottom"].set_color("#b8b8b8")
    ax.tick_params(color="#777777", labelcolor="#333333", length=0)


def fisher_ci(r, n):
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999, 0.999)); se = 1 / np.sqrt(n - 3)
    return (np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se))


def noise_band(x, y, W):
    a = acf(pd.Series(x).dropna().values, nlags=72, fft=True)
    b = acf(pd.Series(y).dropna().values, nlags=72, fft=True)
    infl = 1 + 2 * np.sum(a[1:73] * b[1:73]); Neff = W / max(infl, 0.2)
    return 1.96 / np.sqrt(max(Neff - 3, 1))


# ---------------- dados (canônico) ----------------
df = canonico.carrega_dados_1h().set_index("date")
fund = pd.to_numeric(df["fundingRate"], errors="coerce")
ret = pd.to_numeric(df["target_return"], errors="coerce"); df["ret"] = ret
fz30 = pd.to_numeric(df["funding_zscore"], errors="coerce"); df["fz30"] = fz30
fa24 = fund.rolling(24, min_periods=24).sum(); df["fa24"] = fa24
f_prev = pd.to_numeric(df["funding_prev"], errors="coerce")
f_mean = pd.to_numeric(df["funding_mean"], errors="coerce")
f_std = pd.to_numeric(df["funding_std"], errors="coerce")
tr = (df["split"] == "TRAIN").values


def fz30_acc(w):
    fa = fund.rolling(w, min_periods=w).sum()
    return (fa - fa.rolling(ZWIN, min_periods=ZWIN // 3).mean()) / fa.rolling(ZWIN, min_periods=ZWIN // 3).std()


ev = pd.read_csv(DADOS_SQUEEZES / "metadados" / "eventos_squeezes.csv", parse_dates=["evento"]).sort_values("evento")
ev["dir"] = np.where(ev.tipo == "short", 1, -1)
rows = []
for w in WINS:
    z = fz30_acc(w); e = ev.copy(); e["z"] = [z.get(t, np.nan) for t in e.evento]; e = e.dropna(subset=["z"])
    rec = {"w": w}
    for grp, key in [("TRAIN", "tr"), ("TEST", "te")]:
        s = e[e.split == grp]; r = np.corrcoef(s.dir, s.z)[0, 1] if len(s) > 2 else np.nan
        lo, hi = fisher_ci(r, len(s)); rec[key] = r; rec[key + "_lo"] = lo; rec[key + "_hi"] = hi
    rows.append(rec)
sw = pd.DataFrame(rows).set_index("w")
mm = np.isfinite(fz30.values) & np.isfinite(ret.values)
ma = np.isfinite(fa24.values) & np.isfinite(ret.values)
rho_a = float(np.corrcoef(fa24.values[ma], ret.values[ma])[0, 1])
rho_z = float(np.corrcoef(fz30.values[mm], ret.values[mm])[0, 1])
# por evento (janela 24 h, acumulado padronizado) para a figura da inversão (arma)
_z24 = fz30_acc(24); ev["z24"] = [_z24.get(t, np.nan) for t in ev.evento]
_evi = ev.dropna(subset=["z24"])
EV_TR = _evi[_evi.split == "TRAIN"]; EV_TE = _evi[_evi.split == "TEST"]

SAVE_PDF = False


def save(fig, name):
    fig.savefig(FIG_PNG / f"{name}.png", bbox_inches="tight")
    if SAVE_PDF:
        FIG_PDF.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_PDF / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ===== Beat 1 — funding_padronizacao =====
def fig_padronizacao():
    z = fz30
    zv = z.values
    hi = np.isfinite(zv) & (zv >= 2)        # exaustão de longs
    lo = np.isfinite(zv) & (zv <= -2)       # exaustão de shorts
    pct = 100 * fund.values  # fr_t, a mesma taxa do z
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True, constrained_layout=True)

    # --- topo: a MESMA exaustão em % (níveis variáveis conforme o regime) ---
    a = ax[0]
    a.fill_between(df.index, 100 * (f_mean - 2 * f_std).values, 100 * (f_mean + 2 * f_std).values,
                   color=STEEL, alpha=0.14, lw=0, zorder=0, label="banda ±2 desvios móveis (30 d)")
    a.plot(df.index, pct, color=LIGHT, lw=0.6, alpha=0.95, zorder=1)
    a.plot(df.index, 100 * f_mean.values, color=BLACK, lw=1.4, zorder=2, label="média móvel 30 d")
    a.scatter(df.index[hi], pct[hi], s=14, marker="^", color=RED, alpha=0.88, linewidths=0, zorder=3, label="exaustão de longs (z ≥ 2)")
    a.scatter(df.index[lo], pct[lo], s=14, marker="v", color=GREEN, alpha=0.88, linewidths=0, zorder=3, label="exaustão de shorts (z ≤ −2)")
    a.set_ylabel("Taxa de funding (% por 8 h)"); a.set_ylim(-0.10, 0.16)
    clean(a)                                          # sem legenda no topo (mais respiro)

    # --- base: a MESMA exaustão em z (limiar fixo ±2) ---
    b = ax[1]
    b.plot(z.index, zv, color=LIGHT, lw=0.7, zorder=1)
    b.scatter(z.index[hi], zv[hi], s=14, marker="^", color=RED, alpha=0.88, linewidths=0, zorder=3, label="exaustão de longs (z ≥ 2)")
    b.scatter(z.index[lo], zv[lo], s=14, marker="v", color=GREEN, alpha=0.88, linewidths=0, zorder=3, label="exaustão de shorts (z ≤ −2)")
    b.axhline(0, color="#888", lw=0.8)
    b.axhline(2, color=MID, lw=0.9, ls=DOT); b.axhline(-2, color=MID, lw=0.9, ls=DOT)
    b.set_ylabel("Funding padronizado $z_t$ (desvios)"); b.set_xlabel("Data")
    b.xaxis.set_major_locator(mdates.MonthLocator(interval=4)); b.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    b.legend(frameon=False, loc="upper right", ncol=2, fontsize=8); clean(b)
    # Sem título geral nem frases de painel (ABNT): o título fica no \caption.
    save(fig, "funding_padronizacao")


# ===== Beat 4 — funding_ruido_branco (painel único: floresta de ρ) =====
def fig_ruido_branco():
    fig, ax = plt.subplots(figsize=(8.8, 4.4), constrained_layout=True)

    def cor_band(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[m], y[m])[0, 1]), 1.96 / np.sqrt(m.sum())
    z24 = fz30_acc(24)                                # acúmulo 24h padronizado (var. da inversão)
    specs = [
        ("$z$ contemporâneo", *cor_band(fz30.values, ret.values)),
        ("acúmulo 24 h ($z$)", *cor_band(z24.values, ret.values)),
        ("$z$ defasado 24 h", *cor_band(fz30.shift(24).values, ret.values)),
        ("$z^2$ (magnitude)", *cor_band((fz30 ** 2).values, ret.values)),
        ("taxa crua (%)", *cor_band(fund.values, ret.values)),  # fr_t, a mesma taxa do z
    ]
    ys = np.arange(len(specs))[::-1]
    bmax = max(bd for _, _, bd in specs)
    ax.axvspan(-bmax, bmax, color=LIGHT, alpha=0.75, zorder=0, label="banda de ruído 95%")
    ax.axvline(0, color=BLACK, lw=1.0, zorder=1)
    for y, (nm, r, bd) in zip(ys, specs):
        ax.errorbar(r, y, xerr=bd, fmt="o", color=STEEL, ecolor=MID, elinewidth=1.3, capsize=3.5, ms=7, zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in specs]); ax.set_ylim(-0.6, len(specs) - 0.4)
    ax.set_xlim(-0.06, 0.06); ax.set_xlabel("Correlação com o retorno em 1 h")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5); clean(ax)
    # Sem título (ABNT): o título/legenda da figura fica a cargo do \caption no LaTeX.
    save(fig, "funding_ruido_branco")


# ===== Beat 5 — funding_janela =====
def fig_janela():
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    wx = np.array(WINS, float)
    ax.axhspan(0, 1.0, color=GREEN, alpha=0.025, lw=0, zorder=0)         # campo positivo (bem sutil)
    ax.axhspan(-1.0, 0, color=RED, alpha=0.025, lw=0, zorder=0)          # campo negativo (bem sutil)
    ax.axvline(24, color=MID, lw=1.0, ls=DOT, alpha=0.85, zorder=1)
    ax.text(24, 0.92, "janela de 24 h\n(escolhida)", ha="center", va="top", fontsize=8, color=MID)
    ax.plot(wx, sw.tr.values, marker="o", ls="-", color=STEEL, lw=2.0, ms=7, zorder=3, label=f"TREINO (n = {len(EV_TR)})")
    ax.plot(wx, sw.te.values, marker="s", ls="--", color=RED, lw=2.0, ms=7, zorder=3, label=f"TESTE (n = {len(EV_TE)})")
    ax.axhline(0, color="#555", lw=1.0)
    ax.set_xscale("log"); ax.set_xticks(WINS); ax.set_xticklabels(WINS); ax.set_xlim(7, 190)
    ax.set_ylim(-1.0, 1.0)
    yt = np.arange(-1.0, 1.01, 0.25)
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:.2f}".replace(".", ",") for v in yt])
    ax.set_xlabel("Janela de acúmulo do funding (h)"); ax.set_ylabel("Correlação funding–direção do squeeze")
    ax.legend(frameon=False, loc="lower left")
    # Sem título (ABNT): o título/legenda da figura fica a cargo do \caption no LaTeX.
    clean(ax)
    save(fig, "funding_janela")


# ===== Beat 5 — funding_rolling_corr (funding ACUMULADO 24 h × retorno) =====
def fig_rolling_corr():
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9), constrained_layout=True, sharey=True)
    paineis = ["A", "B", "C"]
    for k, D in enumerate(ROLL_DAYS):
        W = 24 * D; a = ax[k]
        rc = fa24.rolling(W, min_periods=W).corr(ret); bnd = noise_band(fa24.values, ret.values, W)
        inside = np.abs(rc.values) <= bnd
        a.axhspan(-bnd, bnd, color=LIGHT, alpha=0.8)
        a.plot(rc.index, rc.values, color=MID, lw=0.9)
        a.plot(rc.index, np.where(inside, np.nan, rc.values), color=RED, lw=1.8)
        a.axhline(0, color="#999", lw=0.7)
        a.set_ylim(-0.22, 0.22)
        a.set_title(f"Painel {paineis[k]} — janela de {D} dias", loc="left")
        a.xaxis.set_major_locator(mdates.MonthLocator(interval=6)); a.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
        clean(a)
    ax[0].set_ylabel("Correlação móvel\n(funding acum. 24 h × retorno)")
    ax[2].legend(handles=[Line2D([0], [0], color=MID, lw=1.2, label="correlação móvel"),
                          Line2D([0], [0], color=RED, lw=1.8, label="fora da banda"),
                          Patch(facecolor=LIGHT, alpha=0.8, label="banda de ruído 95%")],
                 frameon=False, fontsize=8.5, loc="upper right")
    # Sem título geral (ABNT): o título fica no \caption.
    save(fig, "funding_rolling_corr")


if __name__ == "__main__":
    SAVE_PDF = "--pdf" in sys.argv
    fig_padronizacao(); fig_ruido_branco(); fig_janela(); fig_rolling_corr()
    print("OK — 4 figuras do funding (estilo unificado). PDF:", SAVE_PDF)
    print(f"janela 24h: TRAIN r={sw.loc[24,'tr']:+.2f} | TEST r={sw.loc[24,'te']:+.2f} | rho_a(acum)={rho_a:+.4f}")
    pd.set_option("display.width", 200); print(sw.round(3).to_string()); sw.to_csv(Path(os.environ["SAIDA_DIR"])/"funding_janela_correlacoes.csv")

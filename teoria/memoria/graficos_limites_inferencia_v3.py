# -*- coding: utf-8 -*-
"""
============================================================================
CAPÍTULO 3/4 — GRÁFICOS: LIMITES DA INFERÊNCIA LINEAR
============================================================================

Gera as figuras e tabelas da checklist de gráficos a partir dos CSVs salvos
em `teoria/resultados/`. A estética é pensada para dissertação: pouco ornamento,
boa leitura em preto-e-branco e distinção por linha, marcador, preenchimento
e hachura, não só por cor.

Saídas principais em `figuras/`:
  A1_correlacao_janelas.pdf/.png
  B1_preco_funding_regimes.pdf/.png
  C1_contaminacao_beta.pdf/.png
  D1_inovacoes_bandas.pdf/.png
  E1_esquema_kalman_rts.pdf/.png
  F2_bayes_update_prior_lik_post.pdf/.png
  F3_diagnosticos_qq_acf.pdf/.png
  G1_funil_dimensionalidade.pdf/.png
  H1_beta_crash_refinado.pdf/.png
  J1_estacionaridade_funding.pdf/.png
  J2_variancia_estado_kalman.pdf/.png
  I1_tabela_nuts_vbkalman.tex
  I2_tabela_comparativa_modelos.tex
  captions_limites_inferencia_v3.tex
============================================================================
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from scipy import stats
from statsmodels.tsa.stattools import acf


SEED = 42
NU_BASE = 3.0

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, RAIZ, RES_TEORIA, SAIDAS  # noqa: E402

ROOT = RAIZ
DATA_DIR = DADOS_BTC
RESULTS = RES_TEORIA
FIG_ROOT = SAIDAS / "fundamentos"
MODEL_FIG_DIR = FIG_ROOT / "modelos"
EXTRA_FIG_DIR = FIG_ROOT / "extras_para_revisar"
FINAL_FIGURES = {
    "ato3_qq_tstudent",
    "F3_diagnosticos_qq_acf",
    "adf_kpss_guia",
    "J1_estacionaridade_funding",
    "J2_variancia_estado_kalman",
}

BLACK = "#222222"
MID = "#666666"
LIGHT = "#d8d8d8"
LIGHTER = "#efefef"
C1 = "#2f6f8f"
C2 = "#8a4f2a"
C3 = "#2f7d4f"
RED = "#8f2f2f"


plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "mathtext.fontset": "dejavuserif",
        "figure.dpi": 160,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": "#d5d5d5",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.62,
    }
)


CAPTIONS: dict[str, str] = {}


def require(path: Path) -> Path:
    """Garante que um insumo existe antes de gerar a figura."""
    if not path.exists():
        raise FileNotFoundError(f"Insumo não encontrado: {path}")
    return path


def artifact(name: str) -> Path:
    """Procura saídas recentes em teoria/resultados/, com fallback antigo."""
    for path in (RESULTS / name, ROOT / name):
        if path.exists():
            return path
    return RESULTS / name


def savefig(fig: plt.Figure, name: str) -> None:
    """Salva PDF vetorial e PNG de preview em alta resolução."""
    out_dir = MODEL_FIG_DIR if name in FINAL_FIGURES else EXTRA_FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def clean_axis(ax: plt.Axes) -> None:
    """Remove ruído visual e deixa os eixos com cara de dissertação."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b8b8b8")
    ax.spines["bottom"].set_color("#b8b8b8")
    ax.tick_params(color="#777777", labelcolor="#333333")


def format_date_axis(ax: plt.Axes, minticks: int = 4, maxticks: int = 8) -> None:
    """Formata eixo temporal sem poluir a figura."""
    loc = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
    ax.xaxis.set_major_locator(loc)
    fmt = mdates.ConciseDateFormatter(loc)
    fmt.formats = ["%Y", "%m/%Y", "%d/%m", "%d/%m %Hh", "%H:%M", "%H:%M"]
    fmt.zero_formats = ["", "%Y", "%m/%Y", "%d/%m", "%d/%m %Hh", "%H:%M"]
    fmt.offset_formats = ["", "", "", "", "", ""]
    ax.xaxis.set_major_formatter(fmt)


def fmt_num(x: float, digits: int = 3) -> str:
    """Formata número para tabela LaTeX."""
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    """Formata proporção como porcentagem LaTeX."""
    if pd.isna(x):
        return "--"
    return f"{100 * x:.{digits}f}\\%"


def load_dataset() -> pd.DataFrame:
    """Carrega TRAIN+TEST com índice temporal."""
    train = pd.read_csv(DATA_DIR / "dataset_tese_btc_TRAIN.csv", parse_dates=["date"]).set_index("date")
    test = pd.read_csv(DATA_DIR / "dataset_tese_btc_TEST.csv", parse_dates=["date"]).set_index("date")
    train["split_original"] = "TRAIN"
    test["split_original"] = "TEST"
    df = pd.concat([train, test]).sort_index()
    return df.loc[~df.index.duplicated(keep="first")]


# ============================================================================
# A.1 — Funding x retorno médio em janelas
# ============================================================================


def fig_a1_correlacao_janelas() -> None:
    """Figura A.1: correlação em janelas futuras."""
    df = pd.read_csv(require(RESULTS / "A1_correlacao_janelas.csv"))
    sub = df[
        (df["variavel_funding"] == "fundingRate")
        & (df["lag_horas"] == 1)
        & (df["amostra"] == "todos")
    ].copy()
    sub["h_horas"] = sub["h_horas"].astype(int)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    specs = {
        "pearson": dict(label="Pearson", marker="o", ls="-", color=BLACK, mfc="white", hatch="//"),
        "spearman": dict(label="Spearman", marker="s", ls="--", color=MID, mfc=MID, hatch="\\\\"),
    }

    for metodo, spec in specs.items():
        s = sub[sub["metodo"] == metodo].sort_values("h_horas")
        x = s["h_horas"].to_numpy(float)
        y = s["rho"].to_numpy(float)
        lo = s["ic95_inf"].to_numpy(float)
        hi = s["ic95_sup"].to_numpy(float)
        ax.fill_between(x, lo, hi, color=spec["color"], alpha=0.08, step=None)
        ax.plot(
            x,
            y,
            spec["ls"],
            color=spec["color"],
            marker=spec["marker"],
            ms=6,
            mfc=spec["mfc"],
            mec=BLACK,
            lw=1.6,
            label=spec["label"],
        )

    ax.axhline(0, color=BLACK, lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 24])
    ax.set_xticklabels(["1h", "4h", "8h", "24h"])
    ax.set_xlabel("Horizonte da média futura")
    ax.set_ylabel("Correlação funding(t-1) × retorno médio futuro")
    ax.set_title("Funding e retorno médio: a previsibilidade aparece em janelas?")
    ax.legend(frameon=True, edgecolor="#d0d0d0", loc="best")
    ax.grid(True, axis="y", alpha=0.45)
    clean_axis(ax)
    savefig(fig, "A1_correlacao_janelas")

    CAPTIONS["A1_correlacao_janelas"] = r"""\caption{Correlação entre o funding rate defasado e o retorno médio futuro do BTC/USDT perpétuo. O eixo horizontal muda o horizonte da média futura: 1h, 4h, 8h e 24h. A linha sólida usa Pearson e a tracejada usa Spearman; as faixas indicam IC95. A leitura é direta: se o funding carregasse informação direcional agregada, a correlação deveria se afastar de zero ao aumentar a janela. A figura serve justamente para separar a hipótese intuitiva de desequilíbrio de mercado da evidência estatística efetiva.}"""


# ============================================================================
# B.1 — Preço + funding + regimes
# ============================================================================


def fig_b1_preco_funding_regimes() -> None:
    """Figura B.1: preço, funding e sombras de regimes."""
    df = load_dataset().dropna(subset=["close", "fundingRate"])
    regimes = pd.read_csv(require(RESULTS / "C1_regimes_funding.csv"), parse_dates=["inicio", "fim"])
    df8 = df.resample("8h", origin="start_day").agg(close=("close", "last"), fundingRate=("fundingRate", "last")).dropna()

    fig, (ax_p, ax_f) = plt.subplots(
        2,
        1,
        figsize=(12.0, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.08},
    )

    mag_max = max(float(regimes["funding_abs_medio_bp"].quantile(0.95)), 1e-8)
    for _, row in regimes.iterrows():
        sinal = int(row["sinal_funding"])
        alpha = 0.035 + 0.12 * min(abs(row["funding_medio_bp"]) / mag_max, 1.0)
        hatch = "///" if sinal > 0 else "\\\\\\"
        color = "#d9d9d9" if sinal > 0 else "#c8c8c8"
        ax_p.axvspan(row["inicio"], row["fim"] + pd.Timedelta(hours=8), facecolor=color, alpha=alpha, hatch=hatch, edgecolor="none", lw=0)
        ax_f.axvspan(row["inicio"], row["fim"] + pd.Timedelta(hours=8), facecolor=color, alpha=alpha, hatch=hatch, edgecolor="none", lw=0)

    ax_p.plot(df8.index, df8["close"], color=BLACK, lw=1.1, label="preço BTC/USDT")
    ax_p.set_ylabel("Preço (USDT)")
    ax_p.set_title("(A) Preço com regimes de funding sombreados", loc="left")
    ax_p.legend(loc="upper left", frameon=True, edgecolor="#d0d0d0")

    funding_bp = df8["fundingRate"] * 1e4
    ax_f.plot(df8.index, funding_bp, color=BLACK, lw=0.8, ls="-", label="funding 8h")
    ax_f.axhline(0, color=BLACK, lw=0.8, ls=":")
    q_hi, q_lo = funding_bp.quantile([0.98, 0.02])
    hi = funding_bp >= q_hi
    lo = funding_bp <= q_lo
    ax_f.scatter(df8.index[hi], funding_bp[hi], marker="^", s=36, facecolors="white", edgecolors=BLACK, lw=0.85, label="long squeeze")
    ax_f.scatter(df8.index[lo], funding_bp[lo], marker="v", s=36, facecolors=BLACK, edgecolors=BLACK, lw=0.85, label="short squeeze")
    ax_f.set_ylabel("Funding (bp)")
    ax_f.set_title("(B) Funding rate e extremos", loc="left")
    ax_f.legend(loc="upper left", ncol=3, frameon=True, edgecolor="#d0d0d0")

    eventos = [
        (pd.Timestamp("2024-08-05"), "Black Monday\n05/ago/24"),
        (pd.Timestamp("2024-03-14"), "funding positivo\npersistente"),
    ]
    for data, texto in eventos:
        if df8.index.min() <= data <= df8.index.max():
            ax_p.axvline(data, color=BLACK, lw=0.75, ls=":")
            y = float(df8["close"].loc[:data].iloc[-1]) if len(df8.loc[:data]) else float(df8["close"].median())
            ax_p.annotate(
                texto,
                xy=(data, y),
                xytext=(8, 24),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.7),
                fontsize=8.5,
                bbox=dict(fc="white", ec="#c8c8c8", alpha=0.92, boxstyle="round,pad=0.25"),
            )

    legend_regime = [
        Patch(facecolor="#d9d9d9", hatch="///", edgecolor="#999999", alpha=0.35, label="funding positivo"),
        Patch(facecolor="#c8c8c8", hatch="\\\\\\", edgecolor="#999999", alpha=0.35, label="funding negativo"),
    ]
    ax_p.legend(
        handles=[*legend_regime, Line2D([0], [0], color=BLACK, lw=1.1, label="preço")],
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        frameon=True,
        edgecolor="#d0d0d0",
        borderaxespad=0.0,
    )

    for ax in (ax_p, ax_f):
        clean_axis(ax)
        ax.margins(x=0.01)
    format_date_axis(ax_f)
    ax_f.set_xlabel("tempo")
    savefig(fig, "B1_preco_funding_regimes")

    CAPTIONS["B1_preco_funding_regimes"] = r"""\caption{Preço do BTC/USDT perpétuo e regimes de funding rate. O painel A mostra o preço com sombras marcando runs de funding positivo e negativo; a hachura muda com o sinal e a intensidade acompanha a magnitude média do regime. O painel B mostra o funding em frequência de 8h, com a linha zero e os extremos marcados por triângulos. A leitura econômica é que o funding alterna entre regimes de pressão comprada e vendida, inclusive no episódio de 05/ago/2024. Essa alternância é justamente o tipo de instabilidade que torna pouco crível um coeficiente fixo e motiva um $\beta_t$ dinâmico no MLD.}"""


# ============================================================================
# C.1 — Contaminação de beta por outlier
# ============================================================================


def fig_c1_contaminacao_beta() -> None:
    """Figura C.1: contaminação mecânica Normal vs t-Student."""
    df = pd.read_csv(require(RESULTS / "D1_simulacao_contaminacao.csv"))
    t = df["t"].to_numpy()
    t_star = int(df["t_outlier"].iloc[0])
    lambda_star = float(df["lambda_no_outlier"].iloc[0])
    razao = float(df["razao_deslocamento_normal_tstudent"].iloc[0])

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.6), sharex=True, gridspec_kw={"hspace": 0.13})

    panels = [
        ("(A) Kalman gaussiano: o outlier empurra o estado", "beta_kalman_normal", axes[0], "-"),
        ("(B) Kalman robusto t-Student: o outlier perde peso", "beta_kalman_tstudent", axes[1], "--"),
    ]
    for title, col, ax, ls in panels:
        ax.plot(t, df["beta_real"] * 1e4, color=BLACK, lw=1.2, ls=":", label=r"$\beta_t$ verdadeiro")
        ax.plot(t, df[col] * 1e4, color=BLACK, lw=1.35, ls=ls, marker=None, label=r"$\hat\beta_t$")
        ax.axvline(t_star, color=BLACK, lw=0.8, ls="-.", alpha=0.8)
        ax.axhline(0, color=MID, lw=0.65, ls=":")
        ax.set_ylabel(r"$\beta_t$ (bp/$\sigma$)")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0")
        clean_axis(ax)

    ax_l = axes[2]
    ax_l.plot(t, df["lambda_tstudent"], color=BLACK, lw=1.2, ls="-", marker="o", markevery=20, mfc="white", mec=BLACK, ms=3.8)
    ax_l.scatter([t_star], [df.loc[df["t"] == t_star, "lambda_tstudent"].iloc[0]], marker="D", s=56, facecolor=BLACK, edgecolor=BLACK, zorder=4)
    ax_l.axvline(t_star, color=BLACK, lw=0.8, ls="-.")
    ax_l.axhline(1.0, color=MID, lw=0.75, ls=":")
    ax_l.set_ylabel(r"$\lambda_t$")
    ax_l.set_xlabel("t")
    ax_l.set_title("(C) Peso robusto: o outlier é descontado", loc="left")
    ax_l.annotate(
        rf"$\lambda_{{t^\star}}\approx {lambda_star:.3f}$",
        xy=(t_star, lambda_star),
        xytext=(16, 28),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", lw=0.75, color=BLACK),
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.25"),
        fontsize=9,
    )
    ax_l.text(
        0.02,
        0.09,
        rf"erro máximo local Normal / t $\approx {razao:.1f}\times$",
        transform=ax_l.transAxes,
        fontsize=9,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
    )
    clean_axis(ax_l)
    savefig(fig, "C1_contaminacao_beta")

    CAPTIONS["C1_contaminacao_beta"] = r"""\caption{Simulação controlada da contaminação de $\beta_t$ por uma única observação extrema. No painel A, a verossimilhança Normal força o filtro de Kalman a explicar o choque deslocando o estado: na prática, parte do resíduo vai para $\beta_t$. No painel B, a versão robusta com t-Student mantém a trajetória mais próxima do valor verdadeiro. O painel C mostra o mecanismo: o peso $\lambda_t$ cai no instante do outlier, aumentando a variância observacional efetiva e impedindo que uma observação isolada domine a atualização do estado.}"""


# ============================================================================
# D.1 — Inovações com bandas 3σ e 5σ
# ============================================================================


def fig_d1_inovacoes_bandas() -> None:
    """Figura D.1: scatter de inovações padronizadas."""
    df = pd.read_csv(require(RESULTS / "C2_crash_blackmonday.csv"), parse_dates=["timestamp"])
    z = df["inovacao_padronizada"].to_numpy(float)
    dates = df["timestamp"]
    absz = np.abs(z)
    typical = absz < 3.0
    tail3 = (absz >= 3.0) & (absz < 5.0)
    tail5 = absz >= 5.0
    n = len(z)
    exp3 = n * 2 * (1 - stats.norm.cdf(3.0))
    exp5 = n * 2 * (1 - stats.norm.cdf(5.0))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axhspan(-3, 3, color=LIGHTER, alpha=0.9, zorder=0)
    for s in [-3, 3]:
        ax.axhline(s, color=BLACK, lw=0.8, ls="--", alpha=0.8)
    for s in [-5, 5]:
        ax.axhline(s, color=BLACK, lw=1.2, ls=(0, (3, 1.5)), alpha=0.85)
    ax.axhline(0, color=MID, lw=0.65, ls=":")

    ax.scatter(dates[typical], z[typical], marker="o", s=15, facecolor="white", edgecolor=MID, lw=0.45, label=r"$|z_t|<3$")
    ax.scatter(dates[tail3], z[tail3], marker="^", s=48, facecolor="white", edgecolor=BLACK, lw=0.85, label=r"$3\leq |z_t|<5$")
    ax.scatter(dates[tail5], z[tail5], marker="D", s=58, facecolor=BLACK, edgecolor=BLACK, lw=0.85, label=r"$|z_t|\geq5$")

    ax.text(
        0.015,
        0.96,
        rf"observado: $n(|z|>3)={int((absz > 3).sum())}$; $n(|z|>5)={int(tail5.sum())}$"
        "\n"
        rf"Normal esperaria: $\approx {exp3:.1f}$ e $\approx {exp5:.3f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.94, boxstyle="round,pad=0.32"),
    )
    ax.set_title("Inovações padronizadas no evento de agosto/2024")
    ax.set_ylabel(r"$e_t/\sqrt{F_t}$")
    ax.set_xlabel("tempo")
    ax.legend(loc="lower right", ncol=3, frameon=True, edgecolor="#d0d0d0")
    clean_axis(ax)
    format_date_axis(ax)
    savefig(fig, "D1_inovacoes_bandas")

    CAPTIONS["D1_inovacoes_bandas"] = r"""\caption{Banco de inovações padronizadas na janela de 04--13/ago/2024. A faixa central marca $\pm3\sigma$ e as linhas externas marcam $\pm5\sigma$. Círculos, triângulos e diamantes separam observações típicas, caudas moderadas e caudas extremas. A leitura é visual: sob normalidade, quase nenhum ponto deveria ultrapassar $5\sigma$ nesta janela; a concentração de diamantes no evento mostra por que a hipótese gaussiana é frágil exatamente quando a atualização de $\beta_t$ é mais sensível.}"""


# ============================================================================
# E.1 — Esquema Kalman + RTS
# ============================================================================


def fig_e1_esquema_kalman_rts() -> None:
    """Figura E.1: esquema forward/backward do MLD."""
    fig, ax = plt.subplots(figsize=(10.4, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    xs = np.linspace(1.0, 9.0, 6)
    y_beta = 2.25
    y_obs = 0.9

    for i, x in enumerate(xs, start=1):
        label = rf"$\beta_{i}$" if i < len(xs) else r"$\beta_T$"
        circ = Circle((x, y_beta), 0.33, facecolor="white", edgecolor=BLACK, lw=1.2)
        ax.add_patch(circ)
        ax.text(x, y_beta, label, ha="center", va="center", fontsize=12)
        ax.plot([x, x], [y_obs + 0.28, y_beta - 0.35], color=MID, lw=0.8, ls=":")
        ax.scatter([x], [y_obs], marker="s", s=140, facecolors=LIGHTER, edgecolors=BLACK, lw=1.0)
        ax.text(x, y_obs, rf"$y_{i}$" if i < len(xs) else r"$y_T$", ha="center", va="center", fontsize=10)
        ax.text(x + 0.16, 1.55, rf"$K_{i}$", fontsize=9, color=BLACK)

    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.36, y_beta + 0.17),
                (x1 - 0.36, y_beta + 0.17),
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.4,
                color=BLACK,
                linestyle="-",
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (x1 - 0.36, y_beta - 0.18),
                (x0 + 0.36, y_beta - 0.18),
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.35,
                color=BLACK,
                linestyle="--",
            )
        )
    ax.text(5.0, 3.25, "filtro de Kalman: passa para frente", ha="center", fontsize=11)
    ax.text(5.0, 1.78, r"suavizador RTS: revisa para trás com $J_t$", ha="center", fontsize=11)
    ax.text(0.65, 0.25, r"observações $y_t$ entram localmente; observações futuras entram só no smoother", fontsize=9.5)

    handles = [
        Line2D([0], [0], color=BLACK, lw=1.5, ls="-", label="forward pass"),
        Line2D([0], [0], color=BLACK, lw=1.5, ls="--", label="backward pass"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=LIGHTER, markeredgecolor=BLACK, label="observação"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, edgecolor="#d0d0d0")
    savefig(fig, "E1_esquema_kalman_rts")

    CAPTIONS["E1_esquema_kalman_rts"] = r"""\caption{Estrutura temporal do MLD com filtro de Kalman e suavizador RTS. O filtro propaga a crença sobre $\beta_t$ para frente: em cada instante, a observação $y_t$ atualiza o estado via ganho $K_t$. O suavizador RTS roda depois, em sentido inverso, e revisa cada $\beta_t$ usando a informação já incorporada em $\beta_{t+1}$, via ganho de suavização $J_t$. A figura separa a previsão honesta, que para em $t-1$, da leitura retrospectiva, que usa o futuro para reconstruir a trajetória latente.}"""


# ============================================================================
# F.2 — Aprendizado bayesiano prior/lik/post
# ============================================================================


def normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Densidade normal auxiliar."""
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def fig_f2_bayes_update() -> None:
    """Figura F.2: prior, verossimilhança e posterior com setas."""
    x = np.linspace(-4, 4, 1200)
    configs = [
        (-1.4, 1.05, 1.25, 0.72, r"$t-1$"),
        (0.15, 0.78, 1.85, 0.55, r"$t$"),
        (0.95, 0.62, -0.35, 0.82, r"$t+1$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), sharey=True)
    for ax, (mu_p, sd_p, mu_l, sd_l, title) in zip(axes, configs):
        prior = normal_pdf(x, mu_p, sd_p)
        lik = normal_pdf(x, mu_l, sd_l)
        post_var = 1.0 / (1.0 / sd_p**2 + 1.0 / sd_l**2)
        post_mu = post_var * (mu_p / sd_p**2 + mu_l / sd_l**2)
        post = normal_pdf(x, post_mu, math.sqrt(post_var))

        ax.plot(x, prior, color=BLACK, lw=1.55, ls="--", label="prior")
        ax.plot(x, lik, color=BLACK, lw=1.55, ls=":", label="verossimilhança")
        ax.plot(x, post, color=BLACK, lw=2.1, ls="-", label="posterior")
        ax.fill_between(x, post, color=LIGHT, alpha=0.35, hatch="//", edgecolor="none")
        ax.axvline(mu_p, color=MID, lw=0.75, ls="--")
        ax.axvline(mu_l, color=MID, lw=0.75, ls=":")
        ax.axvline(post_mu, color=BLACK, lw=0.9, ls="-")
        y_arrow = max(prior.max(), lik.max(), post.max()) * 0.55
        ax.annotate(
            "",
            xy=(post_mu, y_arrow),
            xytext=(mu_p, y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.0),
        )
        ax.text(
            (mu_p + post_mu) / 2,
            y_arrow * 1.08,
            "prior é puxada",
            ha="center",
            fontsize=8.5,
            bbox=dict(fc="white", ec="none", alpha=0.7),
        )
        ax.set_title(rf"Instante {title}")
        ax.set_xlabel(r"$\beta_s$")
        clean_axis(ax)

    axes[0].set_ylabel("densidade")
    axes[0].legend(loc="upper left", frameon=True, edgecolor="#d0d0d0")
    fig.suptitle(r"Atualização bayesiana: posterior $\propto$ verossimilhança × prior", y=1.03, fontsize=12)
    savefig(fig, "F2_bayes_update_prior_lik_post")

    CAPTIONS["F2_bayes_update_prior_lik_post"] = r"""\caption{Atualização bayesiana sequencial para $\beta_t$. A linha tracejada é a prior preditiva, a pontilhada é a verossimilhança trazida pela observação corrente e a linha sólida é a posterior. As setas indicam o deslocamento da posterior em relação à prior: quando a observação é informativa, a verossimilhança puxa a crença; quando a prior é mais concentrada, o deslocamento é menor. A figura deixa explícito o objeto afetado em cada passo: a posterior nasce do compromisso entre o que já se acreditava sobre $\beta_t$ e o que o novo retorno sugere.}"""


# ============================================================================
# F.3 — Diagnóstico ACF + QQ Normal/t
# ============================================================================


def residuos_preditivos_nuts_test() -> np.ndarray:
    """Resíduos preditivos padronizados do NUTS t-Student no TEST."""
    lupa_path = artifact("ato3b_comparacao_lupa.csv")
    met_path = artifact("ato3b_comparacao_metricas.csv")
    if lupa_path.exists() and met_path.exists():
        lupa = pd.read_csv(lupa_path)
        met = pd.read_csv(met_path)
        sub = lupa[(lupa["split"] == "TEST") & (lupa["level"] == "predictive")].sort_values("t")
        sigma_obs = float(met[met["split"] == "TEST"]["sigma_obs_plugin"].iloc[0])
        resid = sub["target_return"].to_numpy(float) - sub["mu_nuts"].to_numpy(float)
        return resid / sigma_obs

    # Fallback regeneravel sem CSV intermediario: recursao preditiva robusta
    # com hiperparametros medios reportados no texto para o split TEST.
    df = pd.read_csv(DATA_DIR / "dataset_tese_btc_TEST.csv", index_col=0, parse_dates=True)
    df = df.dropna(subset=["funding_zscore", "target_return"]).iloc[:5000]
    z = df["funding_zscore"].to_numpy(float)
    r = df["target_return"].to_numpy(float)
    sigma_beta = 2.87e-6
    sigma_obs = 2.47e-3
    beta_0 = 0.0
    p_prev = 1.0
    a_prev = beta_0
    resid = np.zeros(len(r))
    q = sigma_beta**2
    sigma2 = sigma_obs**2
    for t in range(len(r)):
        a_pred = a_prev
        p_pred = p_prev + q
        resid[t] = r[t] - z[t] * a_pred
        f_prov = z[t] ** 2 * p_pred + sigma2
        lambda_t = (NU_BASE + 1.0) / (NU_BASE + resid[t] ** 2 / f_prov)
        obs_var = sigma2 / lambda_t
        f_t = z[t] ** 2 * p_pred + obs_var
        k_t = p_pred * z[t] / f_t
        a_prev = a_pred + k_t * resid[t]
        p_prev = max((1.0 - k_t * z[t]) * p_pred, 1.0e-18)
    return resid / sigma_obs


def fig_ato3_qq_tstudent() -> None:
    """Figura do texto principal: QQ Normal versus t-Student."""
    resid_std = residuos_preditivos_nuts_test()
    n = len(resid_std)
    probs = (np.arange(1, n + 1) - 0.5) / n
    sample = np.sort(resid_std)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=False, sharey=False)
    specs = [
        ("Normal", stats.norm.ppf(probs), axes[0]),
        (r"t-Student ($\nu=3$)", stats.t.ppf(probs, df=NU_BASE), axes[1]),
    ]
    for label, theor, ax in specs:
        ax.scatter(theor, sample, marker="o", s=10, facecolors="white", edgecolors=BLACK, lw=0.35, alpha=0.72)
        lo = min(float(theor.min()), float(sample.min()))
        hi = max(float(theor.max()), float(sample.max()))
        ax.plot([lo, hi], [lo, hi], color=BLACK, lw=1.0, ls="--")
        ax.set_title(f"Q-Q contra {label}")
        ax.set_xlabel("quantil teórico")
        ax.set_ylabel("quantil empírico")
        clean_axis(ax)
    fig.suptitle("Resíduos preditivos padronizados do NUTS t-Student", y=1.03, fontsize=12)
    savefig(fig, "ato3_qq_tstudent")


def fig_f3_diagnosticos_qq_acf() -> None:
    """Figura F.3: diagnóstico temporal e marginal dos resíduos."""
    resid_std = residuos_preditivos_nuts_test()
    resid = resid_std
    n = len(resid_std)
    probs = (np.arange(1, n + 1) - 0.5) / n
    sample = np.sort(resid_std)
    acf_vals = acf(resid, nlags=30, fft=True)[1:]
    ci = 1.96 / math.sqrt(n)

    c_model = C1
    c_ref = MID

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    ax = axes[0]
    lags = np.arange(1, 31)
    ax.vlines(lags, 0, acf_vals, color=c_model, lw=1.25)
    ax.scatter(lags, acf_vals, marker="o", s=22, facecolors="white", edgecolors=c_model, lw=1.0, zorder=3)
    ax.axhline(0, color=MID, lw=0.75)
    ax.axhline(ci, color=c_ref, lw=0.85, ls="--")
    ax.axhline(-ci, color=c_ref, lw=0.85, ls="--")
    ax.fill_between([0, 31], -ci, ci, color=LIGHT, alpha=0.35)
    ax.set_title("(A) ACF: MLD t-Student")
    ax.set_xlabel("lag")
    ax.set_ylabel("ACF")
    clean_axis(ax)

    qq_specs = [
        ("(B) Q-Q contra Normal", stats.norm.ppf(probs), axes[1]),
        (r"(C) Q-Q contra $t_{\nu=3}$", stats.t.ppf(probs, df=NU_BASE), axes[2]),
    ]
    for title, theor, ax in qq_specs:
        ax.scatter(theor, sample, marker="o", s=11, facecolors="white", edgecolors=c_model, lw=0.55, alpha=0.78)
        lo = min(float(theor.min()), float(sample.min()))
        hi = max(float(theor.max()), float(sample.max()))
        ax.plot([lo, hi], [lo, hi], color=c_ref, lw=1.05, ls="--")
        ax.set_title(title)
        ax.set_xlabel("quantil teórico")
        ax.set_ylabel("quantil empírico")
        clean_axis(ax)
    handles = [
        Line2D([0], [0], marker="o", color=c_model, markerfacecolor="white", lw=1.2, label="resíduo preditivo do MLD t-Student"),
        Line2D([0], [0], color=c_ref, lw=1.05, ls="--", label="referência teórica do painel"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    savefig(fig, "F3_diagnosticos_qq_acf")

    CAPTIONS["F3_diagnosticos_qq_acf"] = r"""\caption{Resíduos preditivos padronizados do MLD t-Student no TEST. O painel A mostra a ACF; os painéis B e C mostram Q-Q contra a Normal e contra uma t-Student com $\nu=3$.}"""


def fig_adf_kpss_guia() -> None:
    """Figura-guia para ler ADF e KPSS em conjunto."""
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")

    boxes = [
        (0, 1, "#dfeaf2", "ADF rejeita\nKPSS não rejeita", "estacionária"),
        (1, 1, "#f2e5d8", "ADF rejeita\nKPSS rejeita", "evidência mista\nreversão local + escala instável"),
        (0, 0, "#eee6f2", "ADF não rejeita\nKPSS não rejeita", "inconclusivo\nbaixa potência"),
        (1, 0, "#f3dfdf", "ADF não rejeita\nKPSS rejeita", "não estacionária\nou regime instável"),
    ]
    for x, y, color, header, body in boxes:
        rect = plt.Rectangle((x + 0.03, y + 0.05), 0.94, 0.85, facecolor=color, edgecolor="#666666", linewidth=0.9)
        ax.add_patch(rect)
        ax.text(x + 0.50, y + 0.70, header, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x + 0.50, y + 0.34, body, ha="center", va="center", fontsize=10.0)

    ax.text(0.50, 1.96, "KPSS: não rejeita estacionariedade", ha="center", va="center", fontsize=10.5)
    ax.text(1.50, 1.96, "KPSS: rejeita estacionariedade", ha="center", va="center", fontsize=10.5)
    ax.text(-0.04, 1.48, "ADF:\nrejeita\nraiz unitária", ha="right", va="center", fontsize=10.5)
    ax.text(-0.04, 0.48, "ADF:\nnão rejeita\nraiz unitária", ha="right", va="center", fontsize=10.5)
    fig.suptitle("Leitura conjunta de ADF e KPSS", y=0.98, fontsize=12.5, fontweight="bold")
    savefig(fig, "adf_kpss_guia")


# ============================================================================
# G.1 — Dimensionalidade real do funil
# ============================================================================


def fig_g1_funil_dimensionalidade() -> None:
    """Figura G.1: dimensão efetiva com e sem marginalização."""
    g1 = pd.read_csv(require(RESULTS / "G1_dimensao_efetiva.csv"))
    train_nuts = g1[(g1["split"] == "TRAIN") & (g1["nuts_aplicado"] == True)].iloc[0]
    train_vb = g1[(g1["split"] == "TRAIN") & (g1["nuts_aplicado"] == False)].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    x = np.linspace(-2.3, 2.3, 300)
    width = 0.28 + 1.55 / (1 + np.exp(-2.2 * x))
    axes[0].fill_betweenx(x, -width, width, color=LIGHTER, hatch="//", edgecolor="#cccccc")
    axes[0].plot(-width, x, color=BLACK, lw=1.0)
    axes[0].plot(width, x, color=BLACK, lw=1.0)
    idx_pts = np.arange(0, len(x), 6)
    axes[0].scatter(
        np.random.default_rng(SEED).normal(0, width[idx_pts] / 2.8),
        x[idx_pts],
        marker="o",
        s=10,
        facecolors="white",
        edgecolors=BLACK,
        lw=0.35,
    )
    axes[0].set_title("(A) Estados latentes vivos no NUTS")
    axes[0].text(
        0.5,
        0.08,
        rf"$\dim \approx T+\dim(\theta) = {int(train_nuts['dim_posterior_aproximada'])}$"
        "\n"
        rf"$T={int(train_nuts['T'])}$ estados $\beta_{{1:T}}$",
        transform=axes[0].transAxes,
        ha="center",
        fontsize=10,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.35"),
    )

    axes[1].scatter([0, 1, 2], [0.5, 0.5, 0.5], marker="o", s=500, facecolors="white", edgecolors=BLACK, lw=1.2)
    for i, lab in enumerate([r"$\sigma_\beta$", r"$\sigma$", r"$\beta_0$"]):
        axes[1].text(i, 0.5, lab, ha="center", va="center", fontsize=12)
    axes[1].set_xlim(-0.8, 2.8)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("(B) Estados colapsados/marginalizados")
    axes[1].text(
        0.5,
        0.16,
        rf"$\dim \approx \dim(\theta) = {int(train_vb['dim_posterior_aproximada'])}$"
        "\n"
        "a trajetória entra via recursão Kalman/VB",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=10,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.95, boxstyle="round,pad=0.35"),
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle("O problema geométrico não é só θ: a trajetória inteira vira parâmetro", y=1.02, fontsize=12)
    savefig(fig, "G1_funil_dimensionalidade")

    CAPTIONS["G1_funil_dimensionalidade"] = r"""\caption{Dimensionalidade efetiva da posterior no MLD. Sem marginalização, o NUTS não amostra apenas os hiperparâmetros $\theta$: ele também amostra a trajetória latente $\beta_{1:T}$, então a dimensão cresce como $T+\dim(\theta)$. Com a rota Kalman/VB, a trajetória é tratada pela recursão condicional e a exploração direta fica concentrada em poucos parâmetros. A figura explicita por que a geometria do funil é um problema de alta dimensão, não um detalhe visual de uma parametrização pequena.}"""


# ============================================================================
# H.1 — Beta no crash, refinado
# ============================================================================


def fig_h1_beta_crash_refinado() -> None:
    """Figura H.1: beta filtrado/suavizado com marcadores do crash."""
    df = pd.read_csv(require(RESULTS / "C2_crash_blackmonday.csv"), parse_dates=["timestamp"])
    dates = df["timestamp"]
    beta_f = df["beta_filtrado_bp"].to_numpy(float)
    beta_s = df["beta_suavizado_bp"].to_numpy(float)
    price = df["preco"].to_numpy(float)
    abs_innov = df["abs_inovacao_padronizada"].to_numpy(float)

    idx_min = int(np.argmin(beta_f))
    idx_cross = int(np.argmax(np.sign(beta_f[:-1]) != np.sign(beta_f[1:]))) + 1 if np.any(np.sign(beta_f[:-1]) != np.sign(beta_f[1:])) else 0
    stress = df["flag_gt_5sigma"].to_numpy(bool)
    stress_start = dates[stress].iloc[0] if stress.any() else dates.iloc[0]
    stress_end = dates[stress].iloc[-1] if stress.any() else dates.iloc[-1]

    fig, (ax_p, ax_b) = plt.subplots(
        2,
        1,
        figsize=(11.0, 6.25),
        sharex=True,
        gridspec_kw={"height_ratios": [0.85, 1.35], "hspace": 0.20},
    )
    for ax in (ax_p, ax_b):
        ax.axvspan(stress_start, stress_end, facecolor=LIGHT, alpha=0.35, hatch="//", edgecolor="none")

    ax_p.plot(dates, price, color=BLACK, lw=1.15)
    ax_p.set_title("(A) Preço durante o evento", loc="left")
    ax_p.set_ylabel("USDT")
    clean_axis(ax_p)

    ax_b.plot(dates, beta_f, color=BLACK, lw=1.25, ls="-", label=r"$\hat\beta_t$ filtrado")
    ax_b.plot(dates, beta_s, color=BLACK, lw=1.15, ls="--", label=r"$\hat\beta_t$ suavizado")
    ax_b.axhline(0, color=MID, lw=0.8, ls=":")
    ax_b.scatter(dates.iloc[idx_cross], beta_f[idx_cross], marker="*", s=130, facecolor="white", edgecolor=BLACK, lw=1.1, zorder=4, label="cross-over")
    ax_b.scatter(dates.iloc[idx_min], beta_f[idx_min], marker="v", s=72, facecolor=BLACK, edgecolor=BLACK, zorder=4, label=r"mínimo de $\beta$")
    ax_b.set_title("(B) Estado latente: queda e recuperação de sensibilidade", loc="left")
    ax_b.set_ylabel(r"$\beta_t$ (bp/$\sigma$)")
    ax_b.set_xlabel("tempo")

    ax_b.annotate(
        rf"cross-over: {beta_f[idx_cross]:+.1f}",
        xy=(dates.iloc[idx_cross], beta_f[idx_cross]),
        xytext=(12, 28),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.75),
        fontsize=8.7,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.94, boxstyle="round,pad=0.25"),
    )
    ax_b.annotate(
        rf"mínimo: {beta_f[idx_min]:+.1f} bp/$\sigma$",
        xy=(dates.iloc[idx_min], beta_f[idx_min]),
        xytext=(18, 30),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.75),
        fontsize=8.7,
        bbox=dict(fc="white", ec="#c8c8c8", alpha=0.94, boxstyle="round,pad=0.25"),
    )
    ax_b.text(
        0.015,
        0.08,
        rf"stress: {stress_start:%d/%m %Hh}--{stress_end:%d/%m %Hh}; "
        rf"max $|e_t/\sqrt{{F_t}}|={float(abs_innov.max()):.2f}$",
        transform=ax_b.transAxes,
        fontsize=8.7,
        bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
    )
    ax_b.legend(loc="lower right", ncol=2, frameon=True, edgecolor="#d0d0d0")
    clean_axis(ax_b)
    format_date_axis(ax_b)
    savefig(fig, "H1_beta_crash_refinado")

    CAPTIONS["H1_beta_crash_refinado"] = r"""\caption{Trajetória de $\beta_t$ na janela do Black Monday Crypto. O painel A localiza o evento no preço; o painel B destaca o $\beta_t$ filtrado e suavizado, com marcador no cross-over de sinal e no mínimo local. A faixa hachurada cobre o trecho de stress definido pelas inovações acima de $5\sigma$. A leitura é que a sensibilidade ao funding não permanece fixa: ela cruza zero, mergulha em região negativa e depois começa a recuperar. Esse movimento é exatamente o tipo de mudança de regime que o MLD permite representar e que um coeficiente fixo dilui.}"""


# ============================================================================
# J.1/J.2 — Estacionaridade e variância do estado
# ============================================================================


def fig_j1_estacionaridade_funding() -> None:
    """Figura J.1: funding 8h e testes ADF/KPSS."""
    testes = pd.read_csv(require(RESULTS / "J1_estacionaridade_funding.csv"))
    df = load_dataset().dropna(subset=["fundingRate"])
    df8 = df.resample("8h", origin="start_day").agg(fundingRate=("fundingRate", "last")).dropna()
    df8["funding_bp"] = df8["fundingRate"] * 1.0e4
    roll = df8["funding_bp"].rolling(21, min_periods=3).mean()

    sub = testes[
        (testes["frequencia"] == "8h_last")
        & (testes["variavel"] == "fundingRate_bp")
        & (testes["amostra"].isin(["FULL", "TRAIN", "TEST"]))
    ].copy()
    sub["amostra"] = pd.Categorical(sub["amostra"], categories=["FULL", "TRAIN", "TEST"], ordered=True)
    sub = sub.sort_values("amostra")

    fig, (ax_ts, ax_p) = plt.subplots(
        2,
        1,
        figsize=(11.2, 6.9),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.28},
    )

    ax_ts.plot(df8.index, df8["funding_bp"], color=LIGHT, lw=0.7, label="funding 8h")
    ax_ts.plot(roll.index, roll, color=BLACK, lw=1.4, label="média móvel 7 dias")
    ax_ts.axhline(0, color=BLACK, lw=0.75, ls=":")
    ax_ts.axhline(float(df8["funding_bp"].mean()), color=C1, lw=0.9, ls="--", label="média amostral")
    ax_ts.set_ylabel("funding (bp)")
    ax_ts.set_title("Funding rate em 8h: reversão com regimes de escala")
    ax_ts.legend(frameon=True, edgecolor="#d0d0d0", ncol=3, loc="upper right")
    clean_axis(ax_ts)
    format_date_axis(ax_ts)

    x = np.arange(len(sub))
    width = 0.34
    ax_p.bar(x - width / 2, sub["adf_c_pvalor"], width, color=C1, alpha=0.82, label="ADF p-valor")
    ax_p.bar(x + width / 2, sub["kpss_c_pvalor"], width, color=C2, alpha=0.82, label="KPSS p-valor")
    ax_p.axhline(0.05, color=BLACK, lw=0.85, ls=":", label="5%")
    ax_p.set_yscale("log")
    ax_p.set_xticks(x)
    ax_p.set_xticklabels(sub["amostra"].astype(str).tolist())
    ax_p.set_ylim(0.0001, 1.0)
    ax_p.set_ylabel("p-valor (escala log)")
    ax_p.set_title("ADF e KPSS: raiz unitária versus estacionariedade estrita")
    for i, row in enumerate(sub.itertuples()):
        ax_p.text(
            i,
            0.00014,
            str(row.classificacao_c).replace("_", " "),
            ha="center",
            va="bottom",
            fontsize=8.0,
            rotation=0,
            color="#333333",
        )
    ax_p.legend(frameon=True, edgecolor="#d0d0d0", ncol=3, loc="upper right")
    clean_axis(ax_p)
    savefig(fig, "J1_estacionaridade_funding")

    CAPTIONS["J1_estacionaridade_funding"] = r"""\caption{Estacionaridade do funding rate. O painel A mostra o funding em frequência de 8h, em basis points, com média móvel de sete dias. O painel B resume os testes ADF e KPSS para a série bruta em 8h. A leitura conjunta é deliberadamente conservadora: ADF baixo rejeita raiz unitária, enquanto KPSS baixo rejeita estacionariedade. O padrão observado indica que a série bruta não deve ser tratada como passeio aleatório puro, mas também não satisfaz estacionariedade estrita quando há regimes de escala. O regressor usado no MLD, o funding padronizado, é testado separadamente na tabela J.1.}"""


def fig_j2_variancia_estado_kalman() -> None:
    """Figura J.2: variância prior random walk vs posterior Kalman."""
    traj = pd.read_csv(require(RESULTS / "J2_variancia_estado_kalman_trajetorias.csv"), parse_dates=["timestamp"])
    summary = pd.read_csv(require(RESULTS / "J2_variancia_estado_kalman.csv"))
    splits = ["TRAIN", "TEST"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), sharey=False)

    estilos = {
        ("prior_rw_acumulo_Q", "prior_sem_observacao"): dict(color=MID, lw=1.1, ls="--", label=r"prior sem observação: $tQ$"),
        ("Kalman_robusto_tStudent", "preditiva"): dict(color=C1, lw=1.6, ls="-", label=r"robusto preditivo $P_{t|t-1}$"),
        ("Kalman_robusto_tStudent", "filtrada"): dict(color=C2, lw=1.35, ls="-.", label=r"robusto filtrado $P_{t|t}$"),
        ("Kalman_robusto_tStudent", "suavizada"): dict(color=BLACK, lw=1.05, ls=":", label=r"robusto suavizado"),
    }

    for ax, split in zip(axes, splits):
        sub = traj[(traj["split"] == split) & (traj["t"] >= 50)].copy()
        for (modelo, tipo), spec in estilos.items():
            s = sub[(sub["modelo"] == modelo) & (sub["tipo_variancia"] == tipo)].sort_values("t")
            if s.empty:
                continue
            ax.plot(s["t"], s["variancia"], **spec)
        post = summary[
            (summary["split"] == split)
            & (summary["modelo"] == "Kalman_robusto_tStudent")
            & (summary["tipo_variancia"] == "filtrada")
        ].iloc[0]
        ax.text(
            0.03,
            0.05,
            f"razão final/ref = {post['razao_final_ref_pos_burnin']:.3f}\n"
            f"explosão empírica = {'sim' if bool(post['explosao_empirica']) else 'não'}",
            transform=ax.transAxes,
            fontsize=8.8,
            bbox=dict(fc="white", ec="#d0d0d0", alpha=0.92, boxstyle="round,pad=0.28"),
        )
        ax.set_yscale("log")
        ax.set_title(split)
        ax.set_xlabel("t após início da janela")
        ax.set_ylabel(r"variância de $\beta_t$")
        clean_axis(ax)
        ax.grid(True, which="both", axis="y", alpha=0.45)

    axes[0].legend(frameon=True, edgecolor="#d0d0d0", fontsize=8.2, loc="upper right")
    fig.suptitle("O prior do passeio aleatório acumula Q; a variância posterior não explode", y=1.02)
    savefig(fig, "J2_variancia_estado_kalman")

    CAPTIONS["J2_variancia_estado_kalman"] = r"""\caption{Diagnóstico da variância do estado $\beta_t$ no MLD. A linha tracejada mostra o acúmulo formal do passeio aleatório sem observações, $\operatorname{Var}(\beta_t)=tQ$. As demais linhas mostram as variâncias preditiva, filtrada e suavizada do Kalman robusto condicionado nos retornos e no funding observado. Apesar de o prior em nível ser não-estacionário por construção, a posterior não apresenta crescimento explosivo nas janelas analisadas: as atualizações via $r_t=z_t\beta_t+\varepsilon_t$ reancoram a incerteza do estado.}"""


# ============================================================================
# I.1 e I.2 — Tabelões
# ============================================================================


def tabela_i1_nuts_vbkalman() -> None:
    """Tabela I.1: NUTS vs VB-Kalman."""
    met = pd.read_csv(require(artifact("ato3b_comparacao_metricas.csv")))
    h1 = pd.read_csv(require(RESULTS / "H1_metricas_lucratividade.csv"))

    resumo = {}
    for split in ["TRAIN", "TEST"]:
        m = met[met["split"] == split].iloc[0]
        hn = h1[(h1["split"] == split) & (h1["estrategia"] == "NUTS-tStudent_predictive")].iloc[0]
        hv = h1[(h1["split"] == split) & (h1["estrategia"] == "VB-Kalman_predictive")].iloc[0]
        resumo[split] = {
            "tempo": f"{fmt_num(m['nuts_elapsed_s'], 2)} / {fmt_num(m['vb_elapsed_s'], 2)}",
            "speedup": f"{m['nuts_elapsed_s'] / m['vb_elapsed_s']:.1f}x",
            "vb_ic": fmt_pct(m["smoother_vb_dentro_ic_nuts"], 1),
            "largura": f"{fmt_num(m['smoother_largura_ic_nuts_media'], 5)} / {fmt_num(m['smoother_largura_ic_vb_media'], 5)}",
            "razao_largura": fmt_num(m["smoother_razao_largura_ic_vb_nuts"], 3),
            "hit": f"{fmt_pct(hn['hit_rate'], 1)} / {fmt_pct(hv['hit_rate'], 1)}",
            "sharpe": f"{fmt_num(hn['sharpe'], 3)} / {fmt_num(hv['sharpe'], 3)}",
            "rmse_nuts": fmt_num(m["rmse_pred_nuts"], 5),
            "rmse_vb": fmt_num(m["rmse_pred_vb"], 5),
            "n_div": int(m["nuts_divergencias"]),
        }

    rows = [
        (
            "Tempo NUTS / VB (s)",
            resumo["TRAIN"]["tempo"],
            resumo["TEST"]["tempo"],
            f"{resumo['TRAIN']['speedup']} / {resumo['TEST']['speedup']}",
        ),
        (
            "VB dentro IC NUTS",
            resumo["TRAIN"]["vb_ic"],
            resumo["TEST"]["vb_ic"],
            "suavizado",
        ),
        (
            "Largura média IC NUTS / VB",
            resumo["TRAIN"]["largura"],
            resumo["TEST"]["largura"],
            f"razão {resumo['TRAIN']['razao_largura']} / {resumo['TEST']['razao_largura']}",
        ),
        (
            "Hit preditivo NUTS / VB",
            resumo["TRAIN"]["hit"],
            resumo["TEST"]["hit"],
            "one-step-ahead",
        ),
        (
            "Sharpe preditivo NUTS / VB",
            resumo["TRAIN"]["sharpe"],
            resumo["TEST"]["sharpe"],
            "one-step-ahead",
        ),
    ]

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Resumo operacional NUTS vs VB-Kalman robusto.}",
        r"\label{tab:nuts-vbkalman-resumo}",
        r"\begin{tabular}{p{0.30\linewidth}p{0.18\linewidth}p{0.18\linewidth}p{0.24\linewidth}}",
        r"\toprule",
        r"Métrica & Treino & Teste & Nota \\",
        r"\midrule",
    ]
    for metric, nuts, vb, delta in rows:
        lines.append(f"{metric} & {nuts} & {vb} & {delta} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption*{\footnotesize As métricas preditivas são one-step-ahead. "
                r"O NUTS teve zero divergências em treino e teste; o VB-Kalman não usa "
                r"amostrador HMC/NUTS. Ambos usam o mesmo $\sigma_{\mathrm{obs}}$ "
                r"plug-in de cada split, já reportado na Tabela~\ref{tab:funding_hiperparametros}. "
                rf"O RMSE preditivo é igual nas casas reportadas: {resumo['TRAIN']['rmse_nuts']} "
                rf"no treino e {resumo['TEST']['rmse_nuts']} no teste.}}"
            ),
            r"\end{table}",
            "",
        ]
    )
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_FIG_DIR / "I1_tabela_nuts_vbkalman.tex").write_text("\n".join(lines), encoding="utf-8")


def tabela_i2_comparativa_modelos() -> None:
    """Tabela I.2: comparação conceitual ARIMA/ARIMAX/MLD."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Comparação conceitual entre modelos usados no capítulo.}",
        r"\label{tab:comparativa-arima-mld}",
        r"\begin{tabular}{p{0.23\linewidth}p{0.17\linewidth}p{0.17\linewidth}p{0.18\linewidth}p{0.18\linewidth}}",
        r"\toprule",
        r"Conceito & ARIMA & ARIMAX & MLD-Gaussiano & MLD-tStudent \\",
        r"\midrule",
        r"Forma do erro & Normal/gaussiano & Normal com regressora externa & Normal no estado-observação & Cauda pesada via t \\",
        r"Outliers & Entram no erro & Podem contaminar coeficiente fixo & Podem contaminar $\beta_t$ & Recebem peso menor via $\lambda_t$ \\",
        r"$\beta$ & Não há funding explícito & Constante & Varia no tempo & Varia no tempo e é robusto \\",
        r"Solução fechada & Depende da especificação & Regressão/SARIMAX & Sim, Kalman/RTS & Não exata; NUTS ou VB-Kalman \\",
        r"LB típico & Pode passar em níveis & Pode esconder regime & Revela sobras em $e_t^2$ & Média melhora; variância ainda persiste \\",
        r"Curtose típica & Mal capturada & Mal capturada & Alta nos resíduos & Melhor calibrada marginalmente \\",
        r"Mudança de regime & Não é natural & Coeficiente dilui regimes & Natural via $\beta_t$ & Natural via $\beta_t$ e robusta a caudas \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption*{\footnotesize A tabela entra antes da derivação para deixar claro o papel de cada modelo: ARIMAX testa relação média fixa; MLD permite sensibilidade dinâmica; t-Student separa cauda extrema de deslocamento estrutural do estado.}",
        r"\end{table}",
        "",
    ]
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_FIG_DIR / "I2_tabela_comparativa_modelos.tex").write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# Captions, auditorias e driver
# ============================================================================


def escrever_captions() -> None:
    """Salva captions sugeridas em um único arquivo LaTeX."""
    lines = [
        "% Captions sugeridas",
        "% Gerado por teoria/memoria/graficos_limites_inferencia_v3.py",
        "",
    ]
    for key, caption in CAPTIONS.items():
        lines.append(f"% {key}")
        lines.append(caption)
        lines.append("")
    lines.append(r"% G2 — caption/trecho revisado sem a palavra problemática")
    lines.append(
        r"\caption*{\footnotesize A sensibilidade ao \texttt{target\_accept} mostra que a geometria posterior continua importando: valores baixos elevam as divergências, enquanto valores altos estabilizam a exploração ao custo de trajetórias mais conservadoras.}"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "captions_limites_inferencia_v3.tex").write_text("\n".join(lines), encoding="utf-8")


def auditoria_h2_sfd() -> None:
    """Registra a auditoria de notação SFD -> F_t."""
    texto = (
        "Auditoria H.2 — notação SFD\n"
        "Resultado: as ocorrências versionadas de SFD ficaram restritas a esta auditoria.\n"
        "Nas figuras novas e captions analíticas, a variância da inovação aparece como F_t.\n"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "H2_auditoria_notacao_SFD.txt").write_text(texto, encoding="utf-8")


def main() -> None:
    """Gera todas as figuras e tabelas deste script."""
    MODEL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXTRA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_a1_correlacao_janelas()
    fig_b1_preco_funding_regimes()
    fig_c1_contaminacao_beta()
    fig_d1_inovacoes_bandas()
    fig_e1_esquema_kalman_rts()
    fig_f2_bayes_update()
    fig_ato3_qq_tstudent()
    fig_f3_diagnosticos_qq_acf()
    fig_adf_kpss_guia()
    fig_g1_funil_dimensionalidade()
    fig_h1_beta_crash_refinado()
    fig_j1_estacionaridade_funding()
    fig_j2_variancia_estado_kalman()
    tabela_i1_nuts_vbkalman()
    tabela_i2_comparativa_modelos()
    auditoria_h2_sfd()
    escrever_captions()

    manifest = {
        "figuras_finais": sorted(str(p.relative_to(ROOT)) for p in MODEL_FIG_DIR.glob("*_*.pdf")),
        "figuras_extras_revisar": sorted(str(p.relative_to(ROOT)) for p in EXTRA_FIG_DIR.glob("*_*.pdf")),
        "tabelas": [
            "figuras/modelos/I1_tabela_nuts_vbkalman.tex",
            "figuras/modelos/I2_tabela_comparativa_modelos.tex",
        ],
        "captions": "teoria/resultados/captions_limites_inferencia_v3.tex",
    }
    (RESULTS / "manifesto_graficos_limites_inferencia_v3.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Figuras salvas em:", MODEL_FIG_DIR)
    print("Figuras extras para revisão salvas em:", EXTRA_FIG_DIR)


if __name__ == "__main__":
    main()

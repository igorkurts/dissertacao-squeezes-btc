# -*- coding: utf-8 -*-
"""estilo_figuras.py — estilo unico das figuras (serif + seaborn-whitegrid).

Os scripts de figura importam o estilo daqui em vez de redefinir rcParams
localmente; assim todas as figuras saem com a mesma fonte, grade e paleta.

Uso minimo:
    from estilo_figuras import aplicar_estilo, clean_axis, PALETA, acf_formal, salvar
    aplicar_estilo()
    fig, ax = plt.subplots()
    ...
    clean_axis(ax)
    salvar(fig, PASTA_PNG, "nome")     # grava PDF + PNG, mesmo nome
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf

# Paleta SEMANTICA fixa (cada cor quer dizer uma coisa) ---------------------- #
# Convencao:
#   AZUL  = retorno / NIVEL  (r_t, e_t)
#   LARANJA = volatilidade / QUADRADO (r_t^2, e_t^2)
#   a banda de Bartlett vai na MESMA cor da serie.
PALETA = {
    "retorno": "#1f77b4",       # AZUL — nivel: r_t, e_t (e sua banda de Bartlett)
    "volatilidade": "#ff7f0e",  # LARANJA — quadrado: r_t^2, e_t^2 (e sua banda)
    "squeeze_viz": "#c9a227",   # ouro — vizinhanca de squeeze (±12h)
    "squeeze_pico": "#C62828",  # vermelho — pico do evento (outlier de cauda)
    "neutro": "#9aa0a6",        # nuvem de pontos / ruido
    "kalman_normal": "#34495e", # rotulo do tipo de residuo (Kalman gaussiano)
    "vb_kalman": "#2E7D32",     # rotulo do tipo de residuo (VB-Kalman-t)
    "tinta": "#2f2f2f",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}

# Espectro de cor dos DIAGNOSTICOS:
#   volatilidade (Teste B) = espectro QUENTE (tom distinto por elemento);
#   retorno = verde; direcao (Teste A) = azul (reservado); referencia = tinta.
PALETA_VOL = {
    "ouro": "#F4B942",      # volatilidade · dado real / empirico (histograma)
    "laranja": "#EF8A17",   # volatilidade · ruido log chi^2 / Kalman gaussiano (base)
    "vermelho": "#C0392B",  # volatilidade · VB-Kalman-t / inovacao do estado (enfase)
    "vinho": "#7B241C",     # volatilidade · PF / mais escuro
    "retorno": "#2E8B57",   # retorno r_t (verde)
    "direcao": "#1f77b4",   # direcao / Teste A (azul, reservado)
    "tinta": "#2c3e50",     # referencia (reta N(0,1), eixos, Normal/QML)
}


def aplicar_estilo() -> None:
    """rcParams formais (serif, seaborn-whitegrid)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.7,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "mathtext.fontset": "dejavuserif",
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": PALETA["grid"],
        "grid.linewidth": 0.62,
        "grid.alpha": 0.68,
    })


def clean_axis(ax: plt.Axes, xgrid: bool = False) -> None:
    """Minimalismo: tira top/right; grade so em y (x opcional, fraca)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETA["spine"])
    ax.spines["bottom"].set_color(PALETA["spine"])
    ax.grid(True, axis="y", color=PALETA["grid"], linewidth=0.62, alpha=0.68)
    ax.grid(xgrid, axis="x", color=PALETA["grid"], linewidth=0.5, alpha=0.45)


def titulo_formal(ax, titulo: str, subtitulo: str | None = None) -> None:
    """Titulo a esquerda (negrito) + subtitulo cinza com a LEITURA da figura.

    O `pad` afasta o titulo do topo do eixo para o subtitulo caber EMBAIXO dele
    sem sobrepor (sem o pad, titulo e subtitulo ficariam na mesma linha)."""
    ax.set_title(titulo, loc="left", fontweight="bold", pad=20 if subtitulo else 8)
    if subtitulo:
        ax.text(0.0, 1.016, subtitulo, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.8, color=PALETA["neutro"])


def bartlett_se(r, n: int):
    """Erro-padrão de Bartlett da ACF amostral (alarga com o lag).

    SE(r_k) = sqrt( (1 + 2·Σ_{j=1}^{k-1} r_j²) / n ). `r` inclui o lag0."""
    r = np.asarray(r, float)
    K = len(r) - 1
    return np.array([np.sqrt((1.0 + 2.0 * np.sum(r[1:k] ** 2)) / n) for k in range(1, K + 1)])


def acf_formal(ax, serie, n: int, cor: str, rotulo: str, lags: int = 48,
               banda_label: str = "banda de Bartlett 95%"):
    """ACF formal de UMA série: banda de BARTLETT (cone, mesma cor) + hastes + marcadores.

    Recebe a SÉRIE (não a acf pronta), para calcular a banda de Bartlett correta.
    Retorna (acf_incl_lag0, banda_por_lag)."""
    serie = np.asarray(serie, float)
    r = acf(serie, nlags=lags, fft=True)
    x = np.arange(1, lags + 1)
    banda = 1.96 * bartlett_se(r, n)
    ax.fill_between(x, -banda, banda, color=cor, alpha=0.16, linewidth=0, zorder=0,
                    label=banda_label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.6, zorder=1)
    ax.vlines(x, 0, r[1:lags + 1], color=cor, linewidth=1.3, alpha=0.6, zorder=2)
    ax.scatter(x, r[1:lags + 1], s=18, color=cor, alpha=0.95, linewidth=0, zorder=3, label=rotulo)
    ax.set_xlabel("defasagem (horas)")
    ax.set_ylabel("autocorrelação")
    ax.set_xlim(0.5, lags + 0.5)
    return r, banda


def salvar(fig, pasta: Path, nome: str, *, pdf: bool = True, png: bool = True) -> None:
    """Grava PDF (300 dpi) e PNG (180 dpi) com o MESMO nome, bbox tight."""
    pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    if pdf:
        fig.savefig(pasta / f"{nome}.pdf", dpi=300, bbox_inches="tight")
    if png:
        fig.savefig(pasta / f"{nome}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

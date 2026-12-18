from pathlib import Path
import os
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import MPL_CACHE, SAIDAS  # noqa: E402

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(MPL_CACHE),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = SAIDAS / "fundamentos" / "memoria"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AZUL = "#1f77b4"
LARANJA = "#ff8c1a"
CINZA = "#666666"
CINZA_CLARO = "#b8b8b8"
PRETO = "#222222"


def simular_decomposicao(seed=16, n=180, phi=0.62):
    rng = np.random.default_rng(seed)
    inovacao_estado = rng.normal(0.0, 0.36, n)
    estado = np.zeros(n)
    for t in range(n):
        estado[t] = phi * (estado[t - 1] if t > 0 else 0.0) + inovacao_estado[t]

    ruido_obs = rng.normal(0.0, 0.32, n)
    observado = estado + ruido_obs
    return np.arange(n), observado, estado, ruido_obs


def acf_manual(x, max_lag=24):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = np.dot(x, x)
    vals = [1.0]
    for lag in range(1, max_lag + 1):
        vals.append(np.dot(x[lag:], x[:-lag]) / denom)
    return np.asarray(vals)


def plot_acf(ax, serie, cor, titulo, max_lag=24):
    vals = acf_manual(serie, max_lag=max_lag)
    lags = np.arange(max_lag + 1)
    banda = 1.96 / np.sqrt(len(serie))

    ax.axhspan(-banda, banda, color=cor, alpha=0.11, linewidth=0)
    ax.vlines(lags, 0, vals, color=cor, linewidth=1.6, alpha=0.75)
    ax.scatter(lags, vals, color=cor, s=24, zorder=3)
    ax.axhline(0, color=PRETO, linewidth=0.9, alpha=0.55)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("defasagem")
    ax.set_ylabel("FAC")
    ax.set_xlim(-0.5, max_lag + 0.5)
    ax.set_ylim(-0.34, 1.05)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def estilizar_serie(ax):
    ax.axhline(0, color=PRETO, linewidth=0.9, alpha=0.55)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def gerar_figura():
    tempo, observado, estado, ruido = simular_decomposicao()
    janela = slice(0, 75)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11.0,
            "axes.titlesize": 12.8,
            "axes.labelsize": 11.0,
            "figure.titlesize": 16.0,
            "figure.autolayout": False,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.2, 7.2),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    ax = axes[0, 0]
    ax.vlines(
        tempo[janela],
        estado[janela],
        observado[janela],
        color=CINZA_CLARO,
        linewidth=0.9,
        alpha=0.50,
    )
    ax.plot(
        tempo[janela],
        observado[janela],
        color=PRETO,
        linewidth=2.3,
        marker="o",
        markersize=3.6,
        alpha=0.82,
        label="série observada",
    )
    ax.plot(
        tempo[janela],
        estado[janela],
        color=AZUL,
        linewidth=2.1,
        marker="o",
        markersize=3.4,
        alpha=0.46,
        label="estado",
    )
    ax.set_title(r"Painel A — Decomposição $y_t = \theta_t + v_t$", fontweight="bold")
    ax.set_xlabel("tempo")
    ax.set_ylabel("valor")
    ax.legend(loc="upper right", frameon=True, fontsize=9.7)
    estilizar_serie(ax)

    ax = axes[1, 0]
    ax.plot(
        tempo[janela],
        ruido[janela],
        color=LARANJA,
        linewidth=1.6,
        marker="o",
        markersize=3.5,
        alpha=0.78,
    )
    ax.fill_between(tempo[janela], ruido[janela], 0, color=LARANJA, alpha=0.10)
    ax.set_title(r"Painel C — Ruído $v_t = y_t - \theta_t$", fontweight="bold")
    ax.set_xlabel("tempo")
    ax.set_ylabel("resíduo")
    estilizar_serie(ax)

    plot_acf(axes[0, 1], observado, PRETO, "Painel B — FAC da série observada")
    plot_acf(axes[1, 1], ruido, LARANJA, "Painel D — FAC do ruído")

    fig.subplots_adjust(left=0.07, right=0.985, top=0.94, bottom=0.10, hspace=0.42, wspace=0.28)

    for ext, dpi in (("pdf", 300), ("png", 190)):
        fig.savefig(OUT_DIR / f"wold_ruido_branco_acf.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    gerar_figura()

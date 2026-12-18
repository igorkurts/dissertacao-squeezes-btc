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


OUT_DIR = SAIDAS / "fundamentos" / "mld"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AZUL = "#1f77b4"
LARANJA = "#ff8c1a"
CINZA = "#6b6b6b"
CINZA_CLARO = "#b8b8b8"
PRETO = "#222222"


def simular_serie(psi=0.5, seed=11):
    rng = np.random.default_rng(seed)
    tempo = np.arange(26)

    inovacao = np.zeros(len(tempo))
    inovacao[[3, 4, 5, 12, 13, 19, 20]] = 0.55

    estado = np.zeros(len(tempo))
    for t in range(len(tempo)):
        anterior = estado[t - 1] if t > 0 else 0.0
        estado[t] = psi * anterior + inovacao[t]

    ruido = rng.normal(0.0, 0.18, len(tempo))
    observado = estado + ruido
    return tempo, inovacao, estado, observado


def gerar_figura():
    tempo, inovacao, estado, observado = simular_serie()

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11.5,
            "axes.labelsize": 11.5,
            "figure.autolayout": False,
        }
    )

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.axhline(0, color=PRETO, linewidth=0.9, alpha=0.55, zorder=0)

    ax.vlines(
        tempo,
        estado,
        observado,
        color=CINZA_CLARO,
        linewidth=1.0,
        alpha=0.45,
        zorder=1,
    )

    nao_zero = inovacao != 0
    ax.bar(
        tempo[nao_zero],
        inovacao[nao_zero],
        width=0.42,
        color=LARANJA,
        edgecolor=LARANJA,
        alpha=0.42,
        label="inovação: choque novo",
        zorder=2,
    )

    ax.plot(
        tempo,
        estado,
        color=AZUL,
        linewidth=1.8,
        marker="o",
        markersize=4.0,
        alpha=0.42,
        label="estado: choques acumulados",
        zorder=3,
    )

    ax.plot(
        tempo,
        observado,
        color=PRETO,
        linewidth=3.0,
        marker="o",
        markersize=5.4,
        alpha=0.90,
        label="série observada = estado + ruído",
        zorder=4,
    )

    ax.set_xlabel("tempo")
    ax.set_ylabel("valor")
    ax.set_xlim(0, tempo[-1])
    ax.set_ylim(-0.45, 1.45)
    ax.set_xticks(np.arange(0, tempo[-1] + 1, 2))
    handles, labels = ax.get_legend_handles_labels()
    ordem = [labels.index("série observada = estado + ruído"),
             labels.index("estado: choques acumulados"),
             labels.index("inovação: choque novo")]
    ax.legend(
        [handles[i] for i in ordem],
        [labels[i] for i in ordem],
        loc="upper right",
        frameon=True,
        fontsize=10.3,
    )
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.8, alpha=0.82)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.15)

    for ext, dpi in (("pdf", 300), ("png", 190)):
        fig.savefig(OUT_DIR / f"wold_estado_previsao.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    gerar_figura()

import numpy as np
import matplotlib.pyplot as plt

from config import AZUL, CINZA, OUT_DIR, VERDE, VERDE_ESCURO, LARANJA, pvalor, salvar_figura
from plot_utils import desenhar_acf_manual
from testes import diagnostico_ljung


def diagnosticos_acf_hierarquia(series):
    rw = series["random_walk"]
    martingale = series["martingale"]
    fair_game = series["fair_game"]
    return {
        "Random Walk": {
            "painel_central": "retornos",
            "painel_direito": "retornos^2",
            "p_central": diagnostico_ljung(rw["retornos"]),
            "p_direito": diagnostico_ljung(rw["retornos"] ** 2),
        },
        "Martingale": {
            "painel_central": "retornos",
            "painel_direito": "retornos^2",
            "p_central": diagnostico_ljung(martingale["retornos"]),
            "p_direito": diagnostico_ljung(martingale["retornos"] ** 2),
        },
        "Fair Game": {
            "painel_central": "retorno antes de remover mu_t",
            "painel_direito": "inovacao",
            "p_central": diagnostico_ljung(fair_game["retornos"]),
            "p_direito": diagnostico_ljung(fair_game["inovacao"]),
            "p_inovacao2": diagnostico_ljung(fair_game["inovacao"] ** 2),
        },
    }


def gerar_plot_acfs(series):
    rw = series["random_walk"]
    martingale = series["martingale"]
    fair_game = series["fair_game"]

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0))
    lags = 40

    tempo_rw = np.arange(1, len(rw["retornos"]) + 1)
    ax = axes[0, 0]
    ax.plot(tempo_rw, rw["retornos"], color=AZUL, linewidth=0.90, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel A — Random Walk", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno")
    ax.set_xlim(0, len(rw["retornos"]))
    desenhar_acf_manual(axes[0, 1], rw["retornos"], AZUL, "Painel B — FAC dos retornos", lags=lags, ylim=(-0.16, 0.52))
    desenhar_acf_manual(axes[0, 2], rw["retornos"] ** 2, AZUL, "Painel C — FAC dos retornos²", lags=lags, ylim=(-0.16, 0.52))

    tempo_m = np.arange(1, len(martingale["retornos"]) + 1)
    ax = axes[1, 0]
    ax.plot(tempo_m, martingale["retornos"], color=LARANJA, linewidth=0.95, alpha=0.92)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel D — Martingale", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno")
    ax.set_xlim(0, len(martingale["retornos"]))
    desenhar_acf_manual(axes[1, 1], martingale["retornos"], LARANJA, "Painel E — FAC dos retornos", lags=lags, ylim=(-0.16, 0.52))
    desenhar_acf_manual(axes[1, 2], martingale["retornos"] ** 2, LARANJA, "Painel F — FAC dos retornos²", lags=lags, ylim=(-0.16, 0.62))

    tempo_fg = np.arange(1, len(fair_game["retornos"]) + 1)
    ax = axes[2, 0]
    ax.plot(tempo_fg, fair_game["retornos"], color=CINZA, linewidth=0.92, alpha=0.52, label=r"retorno $r_t$")
    ax.plot(tempo_fg, fair_game["mu"], color=VERDE_ESCURO, linewidth=2.45, linestyle=(0, (8, 4)), alpha=0.96, label=r"componente esperado $\mu_t$")
    ax.plot(tempo_fg, fair_game["inovacao"], color=VERDE, linewidth=0.88, alpha=0.82, label=r"inovação $\varepsilon_t$")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel G — Fair Game", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno/erro")
    ax.set_xlim(0, len(fair_game["retornos"]))
    ax.legend(loc="upper left", fontsize=7.7, framealpha=0.90)
    desenhar_acf_manual(axes[2, 1], fair_game["retornos"], CINZA, "Painel H — FAC do retorno com $\\mu_t$", lags=lags, ylim=(-0.28, 0.52))
    desenhar_acf_manual(axes[2, 2], fair_game["inovacao"], VERDE, "Painel I — FAC da inovação $\\varepsilon_t$", lags=lags, ylim=(-0.16, 0.52))

    salvar_figura(fig, "fama_acf_hierarquia")

    diagnosticos = diagnosticos_acf_hierarquia(series)
    escrever_relatorio_acfs(diagnosticos)
    return diagnosticos


def escrever_relatorio_acfs(diagnosticos):
    linhas = [
        "# Diagnósticos - ACF na hierarquia de Fama",
        "",
        "| Definição | Painel central | p-valor | Painel direito | p-valor |",
        "|---|---|---:|---|---:|",
    ]
    for nome, diag in diagnosticos.items():
        linhas.append(
            f"| {nome} | {diag['painel_central']} | {pvalor(diag['p_central'])} | {diag['painel_direito']} | {pvalor(diag['p_direito'])} |"
        )
    linhas.extend(
        [
            "",
            "No Fair Game, o retorno bruto pode carregar estrutura previsível porque contém `mu_t`.",
            "A restrição relevante é que a inovação restante não apresente dependência linear.",
        ]
    )
    if "Fair Game" in diagnosticos:
        linhas.append("")
        linhas.append(
            f"Ljung-Box Q(20) da inovação ao quadrado no Fair Game: {pvalor(diagnosticos['Fair Game']['p_inovacao2'])}."
        )
    (OUT_DIR / "fama_acf_hierarquia_testes.md").write_text("\n".join(linhas), encoding="utf-8")

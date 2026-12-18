import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

from config import AZUL, OUT_DIR, ROXO, VERDE, pvalor, salvar_figura


def adf_p(serie, regression="c"):
    return float(adfuller(np.asarray(serie, dtype=float), regression=regression, autolag="AIC")[1])


def retorno_estacionario_com_memoria(choques, phi=0.72):
    retorno = np.zeros_like(choques, dtype=float)
    for t in range(1, len(choques)):
        retorno[t] = phi * retorno[t - 1] + choques[t]
    return retorno


def desenhar_resposta(ax, resposta, cor, titulo, label):
    h = np.arange(len(resposta))
    ax.plot(h, resposta, color=cor, linewidth=2.8, marker="o", markersize=3.0, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Horizonte")
    ax.set_ylabel("Resposta")
    ax.set_xlim(0, h[-1])
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)


def gerar_plot_integracao_impulso(series):
    fair_game = series["fair_game"]
    inovacao = fair_game["inovacao"] - np.mean(fair_game["inovacao"])
    phi_i0 = 0.72

    retorno_i0 = retorno_estacionario_com_memoria(inovacao, phi=phi_i0)
    log_preco_i1 = np.log(fair_game["preco_realizado"])
    retorno_ajustado_i1 = fair_game["inovacao"]
    tendencia_i2 = np.cumsum(np.cumsum(inovacao))
    segunda_diferenca_i2 = np.diff(np.diff(tendencia_i2))

    h = np.arange(31)
    resposta_i0 = phi_i0**h
    resposta_i1 = np.ones_like(h, dtype=float)
    resposta_i2 = h + 1.0

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(14.8, 9.0),
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.14]},
    )

    # I(0)
    tempo_i0 = np.arange(len(retorno_i0))
    ax = axes[0, 0]
    ax.plot(tempo_i0, retorno_i0, color=VERDE, linewidth=0.95)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel A — Série I(0)", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Retorno")

    desenhar_resposta(
        axes[0, 1],
        resposta_i0,
        VERDE,
        "Painel B — Choque em I(0)",
        rf"$\phi^h$, $\phi={phi_i0:.2f}$",
    )
    axes[0, 1].set_ylim(-0.05, 1.08)

    ax = axes[0, 2]
    ax.plot(tempo_i0, retorno_i0, color=VERDE, linewidth=0.95)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title("Painel C — Nível já estacionário", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel(r"$r_t$")

    # I(1)
    tempo_i1 = np.arange(len(log_preco_i1))
    tempo_ret = np.arange(1, len(log_preco_i1))
    ax = axes[1, 0]
    ax.plot(tempo_i1, log_preco_i1, color=AZUL, linewidth=1.25)
    ax.set_title("Painel D — Série I(1), log-preço", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel(r"$\log P_t$")

    desenhar_resposta(
        axes[1, 1],
        resposta_i1,
        AZUL,
        "Painel E — Choque em I(1)",
        "impacto constante",
    )
    axes[1, 1].set_ylim(-0.05, 1.12)

    ax = axes[1, 2]
    ax.plot(tempo_ret, retorno_ajustado_i1, color=AZUL, linewidth=0.90)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Painel F — $\Delta\log P_t-\mu_t$", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel(r"$\varepsilon_t$")

    # I(2)
    tempo_i2 = np.arange(len(tendencia_i2))
    ax = axes[2, 0]
    ax.plot(tempo_i2, tendencia_i2, color=ROXO, linewidth=1.2)
    ax.set_title("Painel G — Série I(2)", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel(r"$y_t=\sum\sum\varepsilon_t$")

    desenhar_resposta(
        axes[2, 1],
        resposta_i2,
        ROXO,
        "Painel H — Choque em I(2)",
        r"$h+1$",
    )

    ax = axes[2, 2]
    ax.plot(np.arange(2, len(tendencia_i2)), segunda_diferenca_i2, color=ROXO, linewidth=0.90)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(r"Painel I — $\Delta^2 y_t$", fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel(r"$\Delta^2 y_t$")

    salvar_figura(fig, "fama_integracao_impulso")

    diagnosticos = {
        "I(0) retorno estacionario": {
            "ordem": "I(0)",
            "adf_nivel_p": adf_p(retorno_i0),
            "adf_estacionaria_p": adf_p(retorno_i0),
            "serie_estacionaria": "nivel",
        },
        "I(1) Fair Game/log-preco": {
            "ordem": "I(1)",
            "adf_nivel_p": adf_p(log_preco_i1),
            "adf_estacionaria_p": adf_p(retorno_ajustado_i1),
            "serie_estacionaria": "Delta log P_t - mu_t",
        },
        "I(2) tendencia estocastica": {
            "ordem": "I(2)",
            "adf_nivel_p": adf_p(tendencia_i2),
            "adf_primeira_diferenca_p": adf_p(np.diff(tendencia_i2)),
            "adf_estacionaria_p": adf_p(segunda_diferenca_i2),
            "serie_estacionaria": "Delta^2 y_t",
        },
    }
    escrever_relatorio_integracao(diagnosticos)
    return diagnosticos


def escrever_relatorio_integracao(diagnosticos):
    linhas = [
        "# Diagnósticos - I(0), I(1), I(2) e memória de choques",
        "",
        "A figura separa a intuição de integração da hierarquia de Fama. ACF fica como",
        "diagnóstico principal da diferença entre Random Walk, Martingale e Fair Game;",
        "aqui o foco é a memória de choques por ordem de integração.",
        "",
        "| Série | Ordem | ADF nível | Série estacionária usada | ADF estacionária |",
        "|---|---|---:|---|---:|",
    ]
    for nome, diag in diagnosticos.items():
        linhas.append(
            f"| {nome} | {diag['ordem']} | {pvalor(diag['adf_nivel_p'])} | "
            f"{diag['serie_estacionaria']} | {pvalor(diag['adf_estacionaria_p'])} |"
        )
    linhas.extend(
        [
            "",
            "Leitura:",
            "",
            "- I(0): o choque afeta a série estacionária e decai para zero.",
            "- I(1): o choque no nível permanece; no Fair Game, a série estacionária relevante é `Delta log P_t - mu_t`.",
            "- I(2): o choque acumula sobre a tendência e gera resposta linear; só a segunda diferença volta a ser estacionária.",
        ]
    )
    if "I(2) tendencia estocastica" in diagnosticos:
        p_d1 = diagnosticos["I(2) tendencia estocastica"]["adf_primeira_diferenca_p"]
        linhas.extend(
            [
                "",
                f"ADF da primeira diferença do I(2): {pvalor(p_d1)}. Ela ainda não estaciona; por isso a segunda diferença é necessária.",
            ]
        )
    (OUT_DIR / "fama_integracao_impulso_testes.md").write_text("\n".join(linhas), encoding="utf-8")

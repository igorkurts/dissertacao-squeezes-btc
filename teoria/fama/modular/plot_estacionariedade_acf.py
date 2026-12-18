import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, levene
from statsmodels.tsa.stattools import acf, kpss

from config import AZUL, CINZA, LARANJA, OUT_DIR, ROXO, pvalor, salvar_figura


def gerar_bloco_estacionario(rng, tamanho, lags=24):
    for _ in range(5000):
        bloco = rng.normal(0.0, 1.0, tamanho)
        bloco = (bloco - np.mean(bloco)) / np.std(bloco)
        valores = acf(bloco, nlags=lags, fft=False)[1:]
        if abs(valores[0]) < 0.04 and np.max(np.abs(valores)) < 0.16:
            return bloco
    return bloco


def montar_base_acf_constante(rng, n, lags=24):
    tamanho = n // 3
    bloco = gerar_bloco_estacionario(rng, tamanho, lags=lags)
    return np.r_[bloco, -bloco[::-1], -bloco]


def ar1_por_regime(choques, phis):
    n = len(choques)
    corte = n // 3
    serie = np.zeros(n)
    for idx, phi in enumerate(phis):
        ini = idx * corte
        fim = (idx + 1) * corte if idx < 2 else n
        trecho = np.zeros(fim - ini)
        escala_choque = np.sqrt(max(1 - phi**2, 0.01))
        choques_trecho = choques[ini:fim] * escala_choque
        for t in range(1, len(trecho)):
            trecho[t] = phi * trecho[t - 1] + choques_trecho[t]
        trecho = (trecho - np.mean(trecho)) / np.std(trecho)
        trecho = np.clip(trecho, -2.7, 2.7)
        trecho = (trecho - np.mean(trecho)) / np.std(trecho)
        serie[ini:fim] = trecho
    return serie


def janelas_tercos(serie):
    n = len(serie)
    return [
        ("início", 0, n // 3),
        ("meio", n // 3, 2 * n // 3),
        ("fim", 2 * n // 3, n),
    ]


def partes(serie):
    return [serie[ini:fim] for _, ini, fim in janelas_tercos(serie)]


def acfs_por_janela(serie, lags=18):
    return [
        (label, acf(serie[ini:fim], nlags=lags, fft=False)[1:])
        for label, ini, fim in janelas_tercos(serie)
    ]


def kpss_pvalor(serie):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(kpss(serie, regression="c", nlags="auto")[1])
        except Exception:
            return np.nan


def diagnosticar(serie):
    blocos = partes(serie)
    medias = np.array([np.mean(bloco) for bloco in blocos])
    variancias = np.array([np.var(bloco) for bloco in blocos])
    acfs_janelas = np.array([valores for _, valores in acfs_por_janela(serie)])
    acf1_janelas = acfs_janelas[:, 0]
    return {
        "kpss_p": kpss_pvalor(serie),
        "anova_media_p": float(f_oneway(*blocos).pvalue),
        "levene_variancia_p": float(levene(*blocos, center="median").pvalue),
        "amplitude_media": float(np.max(medias) - np.min(medias)),
        "razao_variancia": float(np.max(variancias) / np.min(variancias)),
        "amplitude_acf1_janelas": float(np.max(acf1_janelas) - np.min(acf1_janelas)),
        "dispersao_acf_janelas": float(np.mean(np.std(acfs_janelas, axis=0))),
    }


def plotar_faixas_janelas(ax, cor, n):
    for _, ini, fim in janelas_tercos(np.zeros(n)):
        ax.axvspan(ini, fim, color=cor, alpha=0.045, linewidth=0)


def desenhar_serie(ax, serie, cor, titulo, media=None, escala=None, phis=None):
    tempo = np.arange(len(serie))
    ax.plot(tempo, serie, color=cor, linewidth=0.95, alpha=0.92)
    if media is not None:
        ax.plot(tempo, media, color="black", linewidth=1.8, linestyle=(0, (7, 4)), alpha=0.68)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Série")


def desenhar_barras(ax, valores, cor, titulo, ylabel, linha=None, ylim=None):
    labels = ["início", "meio", "fim"]
    x = np.arange(len(labels))
    ax.bar(x, valores, color=cor, alpha=0.72, width=0.62)
    if linha is not None:
        ax.axhline(linha, color="black", linewidth=1.1, linestyle=(0, (5, 3)), alpha=0.68)
    ax.set_xticks(x, labels)
    ax.set_title(titulo, fontweight="bold")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)


def desenhar_acf_global(ax, serie, cor, titulo, lags=60, quadrado=False):
    alvo = serie**2 if quadrado else serie
    valores = acf(alvo, nlags=lags, fft=False)[1:]
    x = np.arange(1, lags + 1)
    ic = 1.96 / np.sqrt(len(alvo))
    ax.axhspan(-ic, ic, color=cor, alpha=0.12, linewidth=0)
    ax.vlines(x, 0, valores, color=cor, linewidth=1.15, alpha=0.58)
    ax.scatter(x, valores, color=cor, s=18, alpha=0.88, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Defasagem")
    ax.set_ylabel("Autocorrelação")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(-0.24, 0.86)


def desenhar_acf_janelas(ax, serie, cor, titulo, lags=40):
    x = np.arange(1, lags + 1)
    estilos = [("-", 0.95), ((0, (5, 3)), 0.88), ((0, (1.6, 2.2)), 0.88)]
    ic = 1.96 / np.sqrt(len(serie) // 3)
    ax.axhspan(-ic, ic, color=cor, alpha=0.12, linewidth=0)
    for (label, valores), (estilo, alpha) in zip(acfs_por_janela(serie, lags), estilos):
        ax.plot(x, valores, color=cor, linewidth=2.0, linestyle=estilo, marker="o", markersize=3.0, alpha=alpha, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Defasagem")
    ax.set_ylabel("Autocorrelação")
    ax.set_xlim(1, lags)
    ax.set_ylim(-0.30, 0.95)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)


def gerar_plot_estacionariedade_acf(series):
    n = 480
    rng = np.random.default_rng(7)
    choques = rng.normal(0.0, 1.0, n)
    base = montar_base_acf_constante(rng, n)

    corte = n // 3
    media_quebrada = np.r_[np.full(corte, -2.0), np.zeros(corte), np.full(n - 2 * corte, 2.0)]
    escala_quebrada = np.r_[np.full(corte, 0.45), np.ones(corte), np.full(n - 2 * corte, 2.2)]
    phis = (0.08, 0.50, 0.76)

    series_experimento = [
        {
            "nome": "Controle estacionário",
            "violacao": "nenhuma",
            "cor": CINZA,
            "serie": base,
            "titulo_serie": "Painel A — Controle estacionário",
            "tipo_propriedade": "acf1",
            "titulo_propriedade": "Painel B — FAC(1) por janela",
            "acf": "global",
            "titulo_acf": "Painel C — FAC global",
        },
        {
            "nome": "Média não constante",
            "violacao": "média",
            "cor": AZUL,
            "serie": base + media_quebrada,
            "media": media_quebrada,
            "titulo_serie": "Painel D — Média não constante",
            "tipo_propriedade": "media",
            "titulo_propriedade": "Painel E — Média por janela",
            "acf": "global",
            "titulo_acf": "Painel F — FAC global",
        },
        {
            "nome": "Variância não constante",
            "violacao": "variância",
            "cor": LARANJA,
            "serie": base * escala_quebrada,
            "escala": escala_quebrada,
            "titulo_serie": "Painel G — Variância não constante",
            "tipo_propriedade": "variancia",
            "titulo_propriedade": "Painel H — Variância por janela",
            "acf": "quadrado",
            "titulo_acf": "Painel I — FAC da magnitude",
        },
        {
            "nome": "Autocovariância muda no tempo",
            "violacao": "autocovariância",
            "cor": ROXO,
            "serie": ar1_por_regime(choques, phis),
            "phis": phis,
            "titulo_serie": "Painel J — Autocovariância não constante",
            "tipo_propriedade": "acf1",
            "titulo_propriedade": "Painel K — FAC(1) por janela",
            "acf": "janelas",
            "titulo_acf": "Painel L — FAC por janela",
        },
    ]

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(15.2, 11.5),
        gridspec_kw={"width_ratios": [1.22, 0.88, 1.05]},
    )

    diagnosticos = {}
    for linha, item in enumerate(series_experimento):
        serie = item["serie"]
        cor = item["cor"]
        blocos = partes(serie)
        medias = np.array([np.mean(bloco) for bloco in blocos])
        variancias = np.array([np.var(bloco) for bloco in blocos])
        acf1 = np.array([acf(bloco, nlags=1, fft=False)[1] for bloco in blocos])

        desenhar_serie(
            axes[linha, 0],
            serie,
            cor,
            item["titulo_serie"],
            media=item.get("media"),
            escala=item.get("escala"),
            phis=item.get("phis"),
        )
        if item["tipo_propriedade"] == "media":
            desenhar_barras(axes[linha, 1], medias, cor, item["titulo_propriedade"], "Média", linha=0)
        elif item["tipo_propriedade"] == "variancia":
            desenhar_barras(axes[linha, 1], variancias, cor, item["titulo_propriedade"], "Variância", linha=np.mean(variancias))
        else:
            ylim = (-0.08, 0.16) if item["violacao"] == "nenhuma" else (0.0, 0.92)
            desenhar_barras(axes[linha, 1], acf1, cor, item["titulo_propriedade"], "FAC(1)", linha=np.mean(acf1), ylim=ylim)

        if item["acf"] == "global":
            desenhar_acf_global(axes[linha, 2], serie, cor, item["titulo_acf"])
        elif item["acf"] == "quadrado":
            desenhar_acf_global(axes[linha, 2], serie, cor, item["titulo_acf"], quadrado=True)
        else:
            desenhar_acf_janelas(axes[linha, 2], serie, cor, item["titulo_acf"])

        diagnosticos[item["nome"]] = diagnosticar(serie)
        diagnosticos[item["nome"]]["violacao"] = item["violacao"]

    salvar_figura(fig, "fama_estacionariedade_acf")
    escrever_relatorio_estacionariedade_acf(diagnosticos)
    return diagnosticos


def escrever_relatorio_estacionariedade_acf(diagnosticos):
    linhas = [
        "# Diagnósticos - Premissas da estacionariedade fraca e ACF",
        "",
        "O experimento parte de uma mesma base estacionária com ACF(1) local fixa.",
        "A primeira linha é o controle fracamente estacionário. Nas linhas seguintes, apenas",
        "uma propriedade é alterada por vez: média, variância ou autocovariância.",
        "Nos três primeiros casos, a amplitude da ACF(1) por janela fica travada em zero;",
        "assim, qualquer persistência visual vem da premissa quebrada, não de memória local",
        "diferente.",
        "",
        "| Série | Premissa alterada | KPSS p-valor | ANOVA médias | Levene variâncias | Amplitude média | Razão variância | Amplitude ACF(1) | Dispersão ACF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nome, diag in diagnosticos.items():
        linhas.append(
            f"| {nome} | {diag['violacao']} | {pvalor(diag['kpss_p'])} | "
            f"{pvalor(diag['anova_media_p'])} | "
            f"{pvalor(diag['levene_variancia_p'])} | "
            f"{diag['amplitude_media']:.3f} | "
            f"{diag['razao_variancia']:.2f} | "
            f"{diag['amplitude_acf1_janelas']:.3f} | "
            f"{diag['dispersao_acf_janelas']:.3f} |"
        )
    linhas.extend(
        [
            "",
            "Leitura:",
            "",
            "- Se a média muda, uma ACF global calculada com uma média única cria persistência espúria.",
            "- Se a variância muda, os produtos defasados entram em escalas diferentes; a magnitude passa a carregar estrutura.",
            "- Se a autocovariância muda no tempo, a ACF por janela mostra que não existe uma única função de `h` para toda a amostra.",
            "",
            "A figura de MQO versus modelo linear dinâmico deve vir depois: ali a pergunta deixa de ser",
            "`qual premissa foi quebrada?` e passa a ser `os resíduos/inovações ficaram parecidos com",
            "ruído branco depois de modelar o componente dinâmico?`.",
        ]
    )
    (OUT_DIR / "fama_estacionariedade_acf_testes.md").write_text("\n".join(linhas), encoding="utf-8")

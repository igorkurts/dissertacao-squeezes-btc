import numpy as np

from testes import diagnosticos_random_walk


def pontuar_tigela_com_rompimento(precos):
    esquerda = np.max(precos[:, 30:75], axis=1)
    fundo = np.min(precos[:, 95:165], axis=1)
    fundo_idx = 95 + np.argmin(precos[:, 95:165], axis=1)
    direita = np.max(precos[:, 190:235], axis=1)
    handle_fundo = np.min(precos[:, 230:265], axis=1)
    rompimento = np.percentile(precos[:, 275:315], 90, axis=1)
    fechamento = precos[:, -1]

    resistencia = np.maximum(esquerda, direita)
    profundidade = (resistencia - fundo) / resistencia
    simetria_bordas = np.abs(esquerda - direita) / resistencia
    recuperacao_direita = direita / resistencia
    handle_recuo = (resistencia - handle_fundo) / resistencia
    rompimento_rel = (rompimento - resistencia) / resistencia
    fechamento_rel = (fechamento - resistencia) / resistencia

    score = (
        5.0 * profundidade
        - 9.0 * np.abs(profundidade - 0.25)
        - 7.0 * simetria_bordas
        + 2.0 * recuperacao_direita
        - 8.0 * np.abs(handle_recuo - 0.07)
        + 8.0 * rompimento_rel
        + 2.0 * fechamento_rel
    )

    score = np.where((profundidade > 0.16) & (profundidade < 0.38), score, score - 4.0)
    score = np.where(simetria_bordas < 0.08, score, score - 3.0)
    score = np.where((handle_recuo > 0.025) & (handle_recuo < 0.16), score, score - 3.0)
    score = np.where(rompimento_rel > 0.14, score, score - 5.0)
    score = np.where(fechamento_rel > 0.10, score, score - 3.0)
    score = np.where((fundo_idx >= 115) & (fundo_idx <= 155), score, score - 2.0)
    return score


def selecionar_random_walk_tigela(
    seed=20260602,
    n=320,
    sigma=0.016,
    n_simulacoes=450000,
    lote=5000,
):
    rng = np.random.default_rng(seed)
    melhor = None
    melhores = []

    for _ in range(n_simulacoes // lote):
        retornos = rng.normal(0.0, sigma, size=(lote, n))
        log_precos = np.cumsum(np.column_stack([np.zeros(lote), retornos]), axis=1)
        precos = 100 * np.exp(log_precos)
        scores = pontuar_tigela_com_rompimento(precos)

        for idx in np.argpartition(scores, -12)[-12:]:
            r = retornos[idx].copy()
            lp = log_precos[idx].copy()
            diag = diagnosticos_random_walk(r, lp)
            passa = (
                diag["ljung_box_ret_lag20_p"] > 0.05
                and diag["ljung_box_ret2_lag20_p"] > 0.05
                and diag["arch_lm_lag10_p"] > 0.05
                and diag["adf_log_preco_p"] > 0.05
                and diag["adf_retornos_p"] < 0.05
            )
            registro = (float(scores[idx]), r, lp, precos[idx].copy(), diag, passa)
            melhores.append(registro)
            if passa and (melhor is None or registro[0] > melhor[0]):
                melhor = registro

    if melhor is None:
        melhor = max(melhores, key=lambda item: item[0])

    score, retornos, log_precos, precos, diagnosticos, passa = melhor
    return {
        "score": score,
        "retornos": retornos,
        "log_precos": log_precos,
        "precos": precos,
        "diagnosticos": diagnosticos,
        "passa_filtros": passa,
        "seed": seed,
        "n_simulacoes": n_simulacoes,
        "sigma": sigma,
    }


def simular_martingale_volatilidade(seed=1000, n=260):
    rng = np.random.default_rng(seed)
    tempo = np.arange(n)
    sigma = np.full(n, 0.006)
    sigma += 0.018 * np.exp(-0.5 * ((tempo - 78) / 14) ** 2)
    sigma += 0.022 * np.exp(-0.5 * ((tempo - 176) / 18) ** 2)
    sigma += 0.014 * np.exp(-0.5 * ((tempo - 222) / 10) ** 2)

    retornos = sigma * rng.normal(0.0, 1.0, size=n)
    retornos = np.clip(retornos, -0.11, 0.11)
    precos = 100 * np.cumprod(1 + retornos)
    precos = np.r_[100.0, precos]
    log_precos = np.log(precos)
    return {
        "retornos": retornos,
        "precos": precos,
        "log_precos": log_precos,
        "sigma": sigma,
        "seed": seed,
    }


def simular_fair_game(seed=473, n=280):
    rng = np.random.default_rng(seed)
    tempo = np.arange(n)
    mu = -0.0075 + 0.000070 * tempo + 0.0018 * np.sin(2 * np.pi * (tempo - 18) / 118)
    sigma = np.full(n, 0.0065)
    sigma += 0.015 * np.exp(-0.5 * ((tempo - 74) / 13) ** 2)
    sigma += 0.019 * np.exp(-0.5 * ((tempo - 188) / 17) ** 2)
    sigma += 0.012 * np.exp(-0.5 * ((tempo - 232) / 11) ** 2)

    inovacao = sigma * rng.normal(0.0, 1.0, size=n)
    inovacao = np.clip(inovacao, -0.09, 0.09)
    retornos = mu + inovacao

    preco_realizado = 100 * np.cumprod(1 + retornos)
    preco_esperado = 100 * np.cumprod(1 + mu)
    preco_realizado = np.r_[100.0, preco_realizado]
    preco_esperado = np.r_[100.0, preco_esperado]

    return {
        "tempo": tempo,
        "retornos": retornos,
        "mu": mu,
        "inovacao": inovacao,
        "sigma": sigma,
        "preco_realizado": preco_realizado,
        "preco_esperado": preco_esperado,
        "seed": seed,
    }


def simular_i2(seed=4242, n=280, sigma=0.018):
    rng = np.random.default_rng(seed)
    choque = rng.normal(0.0, sigma, size=n)
    primeira_diferenca = np.cumsum(choque)
    serie = np.cumsum(primeira_diferenca)
    serie = 100 + 30 * (serie - np.mean(serie)) / np.std(serie)
    return {
        "serie": serie,
        "d1": np.diff(serie),
        "d2": np.diff(np.diff(serie)),
        "choques": choque,
        "seed": seed,
    }


def gerar_series_fama():
    return {
        "random_walk": selecionar_random_walk_tigela(),
        "martingale": simular_martingale_volatilidade(),
        "fair_game": simular_fair_game(),
        "i2": simular_i2(),
    }

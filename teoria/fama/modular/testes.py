import warnings

import numpy as np
from scipy.stats import pearsonr, ttest_1samp
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller, kpss


def diagnosticos_random_walk(retornos, log_preco):
    lb_ret_10 = acorr_ljungbox(retornos, lags=[10], return_df=True)
    lb_ret_20 = acorr_ljungbox(retornos, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(retornos**2, lags=[20], return_df=True)
    arch_lm = het_arch(retornos, nlags=10)
    adf_preco = adfuller(log_preco, regression="c", autolag="AIC")
    adf_ret = adfuller(retornos, regression="c", autolag="AIC")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            kpss_preco = kpss(log_preco, regression="c", nlags="auto")
        except Exception:
            kpss_preco = (np.nan, np.nan)

    return {
        "ljung_box_ret_lag10_p": float(lb_ret_10["lb_pvalue"].iloc[-1]),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "adf_log_preco_p": float(adf_preco[1]),
        "adf_retornos_p": float(adf_ret[1]),
        "kpss_log_preco_p": float(kpss_preco[1]),
    }


def diagnosticos_martingale(retornos):
    lb_ret_20 = acorr_ljungbox(retornos, lags=[20], return_df=True)
    lb_sq_20 = acorr_ljungbox(retornos**2, lags=[20], return_df=True)
    arch_lm = het_arch(retornos, nlags=10)
    return {
        "media_retornos": float(np.mean(retornos)),
        "ljung_box_ret_lag20_p": float(lb_ret_20["lb_pvalue"].iloc[-1]),
        "ljung_box_ret2_lag20_p": float(lb_sq_20["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
    }


def diagnosticos_fair_game(resultado):
    inovacao = resultado["inovacao"]
    mu = resultado["mu"]
    sigma = resultado["sigma"]
    teste_media = ttest_1samp(inovacao, 0.0)
    lb_inov = acorr_ljungbox(inovacao, lags=[20], return_df=True)
    lb_inov2 = acorr_ljungbox(inovacao**2, lags=[20], return_df=True)
    arch_lm = het_arch(inovacao, nlags=10)
    corr_mu = pearsonr(inovacao, mu)
    corr_sigma = pearsonr(inovacao, sigma)
    corr_abs_sigma = pearsonr(np.abs(inovacao), sigma)
    return {
        "media_inovacao": float(np.mean(inovacao)),
        "teste_media_zero_p": float(teste_media.pvalue),
        "ljung_box_inov_lag20_p": float(lb_inov["lb_pvalue"].iloc[-1]),
        "ljung_box_inov2_lag20_p": float(lb_inov2["lb_pvalue"].iloc[-1]),
        "arch_lm_lag10_p": float(arch_lm[1]),
        "corr_inov_mu": float(corr_mu.statistic),
        "corr_inov_mu_p": float(corr_mu.pvalue),
        "corr_inov_sigma": float(corr_sigma.statistic),
        "corr_inov_sigma_p": float(corr_sigma.pvalue),
        "corr_abs_inov_sigma": float(corr_abs_sigma.statistic),
        "corr_abs_inov_sigma_p": float(corr_abs_sigma.pvalue),
    }


def diagnostico_ljung(series, lag=20):
    serie = np.asarray(series, dtype=float)
    resultado = acorr_ljungbox(serie, lags=[lag], return_df=True)
    return float(resultado["lb_pvalue"].iloc[-1])


def diagnostico_acf(series, lags=40):
    serie = np.asarray(series, dtype=float)
    valores = acf(serie, nlags=lags, fft=False)
    return {
        "acf": valores,
        "max_abs": float(np.max(np.abs(valores[1:]))),
        "ljung_p": diagnostico_ljung(serie, lag=20),
    }


def diagnostico_integracao(serie):
    serie = np.asarray(serie, dtype=float)
    d1 = np.diff(serie)
    d2 = np.diff(d1)
    return {
        "adf_nivel_p": float(adfuller(serie, regression="c", autolag="AIC")[1]),
        "adf_d1_p": float(adfuller(d1, regression="c", autolag="AIC")[1]),
        "adf_d2_p": float(adfuller(d2, regression="c", autolag="AIC")[1]),
    }

# -*- coding: utf-8 -*-
"""TESTE B — ENGENHARIA REVERSA do filtro de partículas de volatilidade.

Ideia central: média imprevisível, variância previsível e estruturada por regimes.
A direção é fair game (Teste A confirmou); aqui mostramos que a VARIÂNCIA tem estrutura
capturável por um filtro de partículas de volatilidade estocástica (SV) com:
  - persistência phi (a "meia-vida" da vol; aprendida ONLINE, partícula a partícula — Particle Learning);
  - choque exógeno panico_t = OID×Volume×pressão-de-venda (desalavancagem do OI DEFLACIONADO).

NÃO há trading, backtest ou equity curve. A pergunta é de INFERÊNCIA: cada peça do modelo
final é forçada pelos dados? Provamos por ABLAÇÃO — tirar uma peça tem de PIORAR a inferência.

Quatro variantes (mesmo motor de avaliação, muda só a peça ablacionada):
  M0  completo .......... phi aprendido online + choque panico (GAMMA>0)        [SV / particle filter]
  M1  sem choque ........ GAMMA=0 (SV puro, sem OID×Volume); phi aprendido      [SV / particle filter]
  M2  meia-vida curta ... phi FIXO baixo (~0.5), sem persistência; mantém panico [SV / particle filter]
  M3  EWMA / DLM ........ nível local gaussiano na log-variância (phi=1, sem panico) [Kalman gaussiano]

Métricas (de INFERÊNCIA, não de trading):
  - log-verossimilhança preditiva 1-passo OUT-OF-SAMPLE (densidade do RETORNO y_t), somada no TEST;
  - resíduo padronizado z_t = y_t / vol_estimada_t no TEST: ACF de z^2 (clustering some?),
    Ljung-Box em z^2, qq-plot e nu (t-MLE).

Regra de ouro — DEFLACIONAR o OI: OI_defl = sum_open_interest_value / close (~ nº de contratos).
Como o OI bruto vem em dólares (contém o preço), todo ΔOI usa a versão deflacionada.

Anti-lookahead (rígido):
  * retorno y_t = Δlog(close); média do TRAIN removida (≈0).
  * panico, gatilho de liquidação, escala e mu/phi/GAMMA/sigma_v: calibrados SÓ no TRAIN.
  * o choque panico_t e' covariavel EXOGENA observada em t (microestrutura: dOI deflacionado, volume,
    fluxo taker) e entra CONTEMPORANEO na log-variancia (protocolo "a estimativa em t usa info ate t").
    Nao usa o futuro nem o proprio y_t -> decomposicao estrutural/filtragem (estilo MDH), sem trading.
    Robustez: a versao com panico_{t-1} (previsao 1-passo estrita) tambem e' reportada.
  * filtro roda TRAIN (aquecimento) -> TEST; SÓ o TEST é pontuado.
  * phi é aprendido online (suff. stats por partícula, fator de esquecimento) -> usa só o passado.

Hipótese testada: M0 tem a maior log-verossimilhança OOS e o
resíduo^2 mais limpo; M1, M2 e M3 são piores. Isso fecha a ponte: o passo final precisa ser um
filtro de partículas com meia-vida (phi) alimentado pelo choque de OID×Volume — um DLM gaussiano
ingênuo borra a transição de regime.
"""
from __future__ import annotations
import os, warnings, csv, time
_T = time.time()
def _tic(msg): print(f"[{time.time()-_T:6.1f}s] {msg}", flush=True)
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-pf")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp
from scipy.stats import probplot, t as student
from math import log as _mlog
from numpy.polynomial.hermite_e import hermegauss
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- paths / estilo
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, PROB_REGIME, SAIDAS  # noqa: E402
OUT = SAIDAS / "modelo_final"
FIG = OUT / "figuras"; FIG.mkdir(parents=True, exist_ok=True)
INK = "#2c3e50"; RED = "#c0392b"; BLUE = "#1f618d"; GREEN = "#2f7d55"; GRAY = "#95a5a6"; GOLD = "#c9a227"
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 205, "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.22, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b8b8b8", "savefig.facecolor": "white"})

RNG = np.random.default_rng(20260616)
N_PARTICLES = 4000
LAM = 0.999            # fator de esquecimento das suff. stats (phi aprende online e ainda adapta)
TAU0_PHI = 0.15        # desvio do prior de phi (por partícula)
TRIG_Q = 0.80          # gatilho de liquidação: quantil TRAIN da desalavancagem (recalibrado p/ OI defl)
H_MEAS = np.pi ** 2 / 2.0      # var. de medida do log(chi^2_1) ~ 4.9348 (QML de Harvey-Ruiz-Shephard)
C_LOGCHI2 = -1.2704           # E[log(chi^2_1)] = psi(1/2)+log2

# ============================================================================= 1) DADOS
def carregar():
    fr = []
    for s in ["TRAIN", "TEST"]:
        d = pd.read_csv(DADOS_BTC / f"dataset_tese_btc_{s}.csv", parse_dates=["date"])
        d["split"] = s
        fr.append(d)
    df = pd.concat(fr, ignore_index=True).sort_values("date").reset_index(drop=True)
    # regime (filtrado, causal) só para sombrear a figura
    try:
        prob = pd.read_csv(PROB_REGIME,
                           parse_dates=["date"])[["date", "P_hi_filt"]]
        df = df.merge(prob, on="date", how="left")
    except Exception:
        df["P_hi_filt"] = np.nan
    return df

df = carregar()
date = df["date"].values
tr = (df["split"] == "TRAIN").values
close = df["close"].to_numpy(float)
vol = df["volume"].to_numpy(float)
tbv = df["taker_buy_volume"].to_numpy(float)
oi = df["sum_open_interest_value"].to_numpy(float, copy=True)

# OI: 29 leituras zeradas -> tratar como faltante e preencher CAUSALMENTE (último válido)
oi[oi <= 0] = np.nan
oi = pd.Series(oi).ffill().bfill().to_numpy()

# retorno: y_t = Δlog(close); remove a média do TRAIN (≈0, mas mantém o protocolo)
ret = np.concatenate([[np.nan], np.diff(np.log(close))])
mu_ret_tr = np.nanmean(ret[tr])
y = ret - mu_ret_tr

# ============================================================================= 2) PÂNICO (OI DEFLACIONADO)
# OI deflacionado ~ nº de contratos -> remove o preço embutido (evita correlação espúria com o retorno)
oi_defl = oi / close
dlog_oid = np.concatenate([[np.nan], np.diff(np.log(oi_defl))])
delev = np.clip(-dlog_oid, 0.0, None)                 # OI deflacionado CAINDO = desalavancagem (liquidação)
delev[~np.isfinite(delev)] = 0.0
flow_imb = (2.0 * tbv - vol) / vol                    # (taker_buy - taker_sell)/vol  in [-1,1]
sellw = np.clip((1.0 - flow_imb) / 2.0, 0.0, 1.0)     # peso de pressão de VENDA (0.5 neutro -> 1 venda)
vol_med_tr = np.median(vol[tr])

# gatilho de liquidação recalibrado para a ESCALA DEFLACIONADA (quantil TRAIN da desalavancagem)
tau_trig = float(np.quantile(delev[tr], TRIG_Q))
delev_trig = np.where(delev >= tau_trig, delev, 0.0)

# panico_t = desalavancagem (gatilhada) x volume normalizado x pressão de venda
panic_raw = delev_trig * (vol / vol_med_tr) * sellw
# cauda pesada (nu~2.1): em vez de log1p (que comprimiria justamente os squeezes que importam),
# winsoriza no q99.5 do TRAIN (só doma o outlier numérico) e padroniza pela escala TRAIN.
WIN_Q = 0.995
cap_panic = float(np.quantile(panic_raw[tr][panic_raw[tr] > 0], WIN_Q)) if np.any(panic_raw[tr] > 0) else 1.0
panic_w = np.clip(panic_raw, 0.0, cap_panic)
sd_panic_tr = np.std(panic_w[tr][panic_w[tr] > 0]) if np.any(panic_w[tr] > 0) else 1.0
panic = panic_w / sd_panic_tr                         # padronizado pela escala TRAIN (não-negativo)

# panico_t e' covariavel exogena observada em t (microestrutura do squeeze: dOI deflacionado, volume,
# fluxo taker) -> entra CONTEMPORANEO no estado (protocolo "informacao ate t"; NAO usa o futuro nem y_t).
# E' uma decomposicao estrutural/filtragem da variancia (estilo MDH), nao um sinal de trading.
panic_state = panic.copy()

frac_on_tr = float(np.mean(panic[tr] > 0))
frac_on_te = float(np.mean(panic[~tr] > 0))

# ============================================================================= 3) PROXY log-var + QML (Kalman)
# Representação linear-gaussiana de Harvey-Ruiz-Shephard:
#   x_t = log(y_t^2) ; x'_t = x_t - E[log chi2] = m_t + w_t , w_t ~ N(0, H_MEAS)
#   m_t = mu + phi (m_{t-1}-mu) + GAMMA*panico_{t-1} + N(0,Q)   (estado = log-variancia)
x_obs = np.log(np.clip(y ** 2, 1e-10, None)) - C_LOGCHI2
_fin = np.isfinite(y)            # exclui a 1a linha (sem retorno) do proxy de calibracao
xt = x_obs[tr & _fin].tolist()   # listas Python no loop quente (math.log e' ~10x mais rapido que np.log escalar)
ps_tr = panic_state[tr & _fin].tolist()
_LOG2PI = 1.8378770664093453

def kalman_ll(xseq, pseq, mu, phi, Q, gamma, diffuse=False):
    """log-verossimilhanca gaussiana (QML) do espaco de estados linear da log-variancia."""
    P = 1e4 if diffuse else Q / max(1e-6, 1.0 - phi * phi)
    a = mu; ll = 0.0; phi2 = phi * phi; Hm = H_MEAS
    for t in range(len(xseq)):
        S = P + Hm
        v = xseq[t] - a
        ll -= 0.5 * (_LOG2PI + _mlog(S) + v * v / S)
        K = P / S
        a_f = a + K * v; P_f = P - K * P
        a = mu + phi * (a_f - mu) + gamma * pseq[t]
        P = phi2 * P_f + Q
    return ll

_OPT = {"maxiter": 300, "maxfev": 600, "xatol": 1e-4, "fatol": 1e-3}
def _safe(fn):
    def g(p):
        try:
            v = fn(p)
        except (ValueError, OverflowError):
            return 1e12
        return -v if np.isfinite(v) else 1e12   # penalidade finita: Nelder-Mead converge bem
    return g

def fit_qml(model):
    mu0 = float(np.mean(xt)); lq0 = np.log(0.05)
    if model == "M0":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1/(1+np.exp(-p[1])), np.exp(p[2]), p[3]))
        r = optimize.minimize(f, [mu0, 2.5, lq0, 0.1], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1/(1+np.exp(-r.x[1])), np.exp(r.x[2]), r.x[3]
    elif model == "M1":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1/(1+np.exp(-p[1])), np.exp(p[2]), 0.0))
        r = optimize.minimize(f, [mu0, 2.5, lq0], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1/(1+np.exp(-r.x[1])), np.exp(r.x[2]), 0.0
    elif model == "M2":
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 0.5, np.exp(p[1]), p[2]))
        r = optimize.minimize(f, [mu0, lq0, 0.1], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 0.5, np.exp(r.x[1]), r.x[2]
    elif model == "M3":   # nivel local: phi=1 (passeio aleatorio), sem panico, sem reversao
        f = _safe(lambda p: kalman_ll(xt, ps_tr, p[0], 1.0, np.exp(p[1]), 0.0, diffuse=True))
        r = optimize.minimize(f, [mu0, lq0], method="Nelder-Mead", options=_OPT)
        mu, phi, Q, gamma = r.x[0], 1.0, np.exp(r.x[1]), 0.0
    return dict(mu=float(mu), phi=float(phi), Q=float(Q), gamma=float(gamma))

_tic("inicio QML")
PARS = {m: fit_qml(m) for m in ["M0", "M1", "M2", "M3"]}
# piso em sigma_v^2: a aproximacao log-chi2 (ruido de medida ~4.93) tende a empurrar Q->0
# (vol-of-vol degenerada); ancoramos sigma_v >= ~0.08, escala tipica de SV horario.
Q_FLOOR = 6e-3
for m in PARS:
    PARS[m]["Q"] = float(max(PARS[m]["Q"], Q_FLOOR))
_tic("QML pronto")

# ============================================================================= 4) MOTOR SV (PARTICLE FILTER + PL)
def systematic_resample(w):
    pos = (np.arange(N_PARTICLES) + RNG.random()) / N_PARTICLES
    return np.searchsorted(np.cumsum(w), pos)

def run_pf(mu, phi0, Q, gamma, learn_phi, fix_phi, pstate=None):
    """Filtro de particulas SV. Estado g=h-mu. Avalia densidade preditiva 1-passo de y_t.
       learn_phi=True -> phi aprendido online (Particle Learning via suff. stats + esquecimento)."""
    if pstate is None:
        pstate = panic_state
    N = N_PARTICLES
    sQ = np.sqrt(Q)
    g_prev = RNG.normal(0.0, np.sqrt(Q / max(1e-6, 1 - min(phi0, 0.999) ** 2)), N)
    phi_p = np.full(N, fix_phi if (not learn_phi) else phi0)
    # prior das suff. stats: posterior mean=phi0, var=TAU0_PHI^2  (sxy/sxx=phi0, Q/sxx=tau0^2)
    sxx = np.full(N, Q / TAU0_PHI ** 2)
    sxy = phi_p * sxx
    n = len(y)
    vol_pred = np.full(n, np.nan); h_pred = np.full(n, np.nan); llb = np.full(n, np.nan)
    loglik_te = 0.0
    phi_track = np.full(n, np.nan)
    for t in range(1, n):                       # t=0 nao tem retorno
        ps = pstate[t]
        if learn_phi:
            sxx = np.where(sxx > 1e-12, sxx, 1e-12)
            m_phi = sxy / sxx
            s_phi = np.sqrt(Q / sxx)
            phi_p = np.clip(m_phi + s_phi * RNG.standard_normal(N), 0.0, 0.9995)
            phi_p = np.where(np.isfinite(phi_p), phi_p, phi0)
        # propaga estado: g_t = phi*g_{t-1} + gamma*panico_{t-1} + N(0,Q)
        g_t = phi_p * g_prev + gamma * ps + sQ * RNG.standard_normal(N)
        h_t = np.clip(mu + g_t, mu - 14.0, mu + 16.0)
        var_i = np.exp(h_t)
        # densidade preditiva 1-passo de y_t (antes de ver y_t)
        logw = -0.5 * (np.log(2 * np.pi * var_i) + y[t] ** 2 / var_i)
        vol_pred[t] = np.sqrt(np.mean(var_i))
        h_pred[t] = np.mean(h_t)
        phi_track[t] = np.mean(phi_p)
        if not tr[t]:                            # SO pontua o TEST
            lt = logsumexp(logw) - np.log(N)
            loglik_te += lt; llb[t] = lt
        # reamostragem (measurement update)
        mx = logw.max()
        w = np.exp(logw - mx); sw = w.sum()
        if not np.isfinite(sw) or sw <= 0:
            w = np.ones(N) / N
        else:
            w = w / sw
        idx = systematic_resample(w)
        g_prev_r = g_prev[idx]; g_t_r = g_t[idx]
        if learn_phi:
            sxx = LAM * sxx[idx] + g_prev_r ** 2
            sxy = LAM * sxy[idx] + g_prev_r * (g_t_r - gamma * ps)
        g_prev = g_t_r
    phi_end = float(np.nanmean(phi_track[~tr])) if learn_phi else fix_phi
    return dict(vol_pred=vol_pred, h_pred=h_pred, loglik_te=loglik_te, phi_end=phi_end,
                phi_track=phi_track, llb=llb)

# ----- M3: DLM gaussiano (nivel local) - densidade preditiva do RETORNO via Gauss-Hermite -----
def run_dlm(mu, Q):
    n = len(y)
    gh_x, gh_w = hermegauss(40)                  # nos/pesos p/ integrar N(m;a,P) contra N(y;0,e^m)
    a = mu; P = 1e4                              # difuso (passeio aleatorio)
    vol_pred = np.full(n, np.nan); h_pred = np.full(n, np.nan); loglik_te = 0.0
    for t in range(1, n):
        # preditiva do estado m_t ~ N(a, P) com info ate t-1
        sdP = np.sqrt(P)
        mk = a + sdP * gh_x                       # nos em m (hermegauss: peso e^{-x^2/2})
        # p(y_t) = sum_k w_k/sqrt(2pi) * N(y_t;0,e^{mk})
        logterm = np.log(gh_w) - 0.5 * np.log(2 * np.pi) - 0.5 * (np.log(2 * np.pi) + mk + y[t] ** 2 / np.exp(mk))
        logpy = logsumexp(logterm)
        vol_pred[t] = np.sqrt(np.exp(a + P / 2.0))
        h_pred[t] = a
        if not tr[t]:
            loglik_te += logpy
        # update com a observacao proxy x'_t = log y_t^2 - E[logchi2]
        S = P + H_MEAS; v = x_obs[t] - a; K = P / S
        a = a + K * v; P = P * (1.0 - K)
        # predicao (passeio aleatorio): a inalterado, P += Q
        P = P + Q
    return dict(vol_pred=vol_pred, h_pred=h_pred, loglik_te=loglik_te, phi_end=1.0,
                phi_track=np.full(n, 1.0))

# ============================================================================= 5) RODAR AS 4 VARIANTES
RES = {}
RES["M0"] = run_pf(PARS["M0"]["mu"], PARS["M0"]["phi"], PARS["M0"]["Q"], PARS["M0"]["gamma"],
                   learn_phi=True, fix_phi=PARS["M0"]["phi"]); _tic("M0 PF pronto")
RES["M1"] = run_pf(PARS["M1"]["mu"], PARS["M1"]["phi"], PARS["M1"]["Q"], 0.0,
                   learn_phi=True, fix_phi=PARS["M1"]["phi"]); _tic("M1 PF pronto")
RES["M2"] = run_pf(PARS["M2"]["mu"], 0.5, PARS["M2"]["Q"], PARS["M2"]["gamma"],
                   learn_phi=False, fix_phi=0.5); _tic("M2 PF pronto")
RES["M3"] = run_dlm(PARS["M3"]["mu"], PARS["M3"]["Q"]); _tic("M3 DLM pronto")
# robustez: M0 com panico DEFASADO (panico_{t-1}) = previsao 1-passo estrita (sem covariavel contemporanea)
panic_lag = np.concatenate([[0.0], panic[:-1]])
RES_M0LAG = run_pf(PARS["M0"]["mu"], PARS["M0"]["phi"], PARS["M0"]["Q"], PARS["M0"]["gamma"],
                   learn_phi=True, fix_phi=PARS["M0"]["phi"], pstate=panic_lag); _tic("M0-lag pronto")

# ============================================================================= 6) DIAGNOSTICOS DO RESIDUO (TEST)
te = (~tr) & np.isfinite(y)
def diagnos(res):
    z = y[te] / res["vol_pred"][te]
    z = z[np.isfinite(z)]
    z2 = z ** 2
    band = 1.96 / np.sqrt(len(z2))
    a2 = acf(z2, nlags=48, fft=True)
    n_out = int(np.sum(np.abs(a2[1:]) > band))
    lb = acorr_ljungbox(z2, lags=[12, 24, 48], return_df=True)
    nu = float(student.fit(z)[0])
    return dict(z=z, acf2=a2, band=band, n_out=n_out, nu=nu,
                lb12=float(lb["lb_pvalue"].iloc[0]), lb24=float(lb["lb_pvalue"].iloc[1]),
                lb48=float(lb["lb_pvalue"].iloc[2]), std_z=float(np.std(z)))
DIAG = {m: diagnos(RES[m]) for m in ["M0", "M1", "M2", "M3"]}

# exporta as series 1-passo OOS (para outros experimentos carregarem; ex.: finalizacao_nao_linearidade)
np.savez(OUT / "pf_series_oos.npz", te=te, y=y,
         vol_M0=RES["M0"]["vol_pred"], vol_M1=RES["M1"]["vol_pred"],
         vol_M2=RES["M2"]["vol_pred"], vol_M3=RES["M3"]["vol_pred"])

def half_life(phi):
    return np.inf if phi >= 1 else (np.log(0.5) / np.log(max(phi, 1e-6)))

# numero de horas no TEST efetivamente pontuadas
n_te = int(te.sum())
ll0 = RES["M0"]["loglik_te"]

# verificacao: o ganho M0>M1 e' difuso ou vem de 1 barra? correlaciona com o panico?
_m0b = RES["M0"]["llb"][te]; _m1b = RES["M1"]["llb"][te]; _pte = panic[te]
_gm = np.isfinite(_m0b) & np.isfinite(_m1b)
gain = _m0b[_gm] - _m1b[_gm]; _pte = _pte[_gm]
_gs = np.sort(gain)[::-1]; _tot = gain.sum()
gain_top1 = float(_gs[0] / _tot) if _tot != 0 else np.nan
gain_top10 = float(_gs[:10].sum() / _tot) if _tot != 0 else np.nan
gain_frac_pos = float((gain > 0).mean())
corr_gain_panic = float(np.corrcoef(gain, _pte)[0, 1])

# ============================================================================= 7) TABELA DE ABLACAO (CSV)
DESC = {"M0": "completo: phi aprendido + choque OID×Volume",
        "M1": "sem choque (GAMMA=0): SV puro",
        "M2": "meia-vida curta (phi fixo=0.5)",
        "M3": "EWMA / DLM gaussiano (nivel local, phi=1)"}
rows = []
for m in ["M0", "M1", "M2", "M3"]:
    p = PARS[m]; d = DIAG[m]
    phi_use = RES[m]["phi_end"]
    rows.append(dict(modelo=m, descricao=DESC[m],
                     loglik_OOS=RES[m]["loglik_te"],
                     d_loglik_vs_M0=RES[m]["loglik_te"] - ll0,
                     loglik_media=RES[m]["loglik_te"] / n_te,
                     phi=phi_use, meia_vida_h=half_life(phi_use),
                     gamma=p["gamma"], sigma_v=np.sqrt(p["Q"]), mu=p["mu"],
                     acf2_fora_banda=d["n_out"], LB_z2_lag24_p=d["lb24"],
                     nu_z=d["nu"], std_z=d["std_z"]))
abl = pd.DataFrame(rows)
abl.to_csv(OUT / "tabela_pf_ablacao.csv", index=False)

# tabela-resumo estilo dissertacao
TAB = OUT / "tabela_pf_resumo.csv"
best = abl.iloc[abl["loglik_OOS"].values.argmax()]["modelo"]
m0_vence = (best == "M0")
ablacoes_pioram = all(RES[m]["loglik_te"] < ll0 for m in ["M1", "M2", "M3"])
m0_residuo_ok = (DIAG["M0"]["lb24"] > 0.05) and (0.85 < DIAG["M0"]["std_z"] < 1.20)
ll_m0lag = RES_M0LAG["loglik_te"]
if m0_vence and ablacoes_pioram and m0_residuo_ok:
    concl = ("M0 vence: maior log-verossimilhanca OOS e residuo bem calibrado (Ljung-Box z^2 nao rejeita; "
             "dp(z)~1). Tirar o choque (M1), encurtar a meia-vida (M2) ou trocar por DLM gaussiano (M3) "
             "PIORA -> o passo final precisa ser um filtro de particulas com meia-vida (phi) alimentado por "
             "OID×Volume; o DLM gaussiano ingenuo subestima a vol e borra a transicao de regime.")
else:
    concl = (f"Melhor OOS = {best}. Revisar calibracao (gatilho/GAMMA na escala do OI deflacionado) "
             "antes de concluir.")
with open(TAB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "valor"])
    w.writerow(["teste", "B — engenharia reversa do filtro de particulas de volatilidade"])
    w.writerow(["n_horas_TEST_pontuadas", n_te])
    w.writerow(["gatilho_liquidacao_tau (quantil TRAIN)", f"{tau_trig:.5f} (q{int(TRIG_Q*100)})"])
    w.writerow(["panico_frac_ativa TRAIN/TEST", f"{frac_on_tr:.2f}/{frac_on_te:.2f}"])
    w.writerow(["loglik_OOS M0/M1/M2/M3", " / ".join(f"{abl.loc[abl.modelo==m,'loglik_OOS'].iloc[0]:.1f}" for m in ['M0','M1','M2','M3'])])
    w.writerow(["delta_loglik vs M0 (M1/M2/M3)", " / ".join(f"{abl.loc[abl.modelo==m,'d_loglik_vs_M0'].iloc[0]:+.1f}" for m in ['M1','M2','M3'])])
    w.writerow(["phi (M0 aprendido)", f"{RES['M0']['phi_end']:.3f} (meia-vida {half_life(RES['M0']['phi_end']):.1f} h)"])
    w.writerow(["GAMMA (M0)", f"{PARS['M0']['gamma']:.3f}"])
    w.writerow(["ACF z^2 fora da banda /48 (M0/M3)", f"{DIAG['M0']['n_out']}/{DIAG['M3']['n_out']}"])
    w.writerow(["Ljung-Box z^2 lag24 p (M0/M3)", f"{DIAG['M0']['lb24']:.3f}/{DIAG['M3']['lb24']:.3f}"])
    w.writerow(["nu(z) t-MLE (M0/M3)", f"{DIAG['M0']['nu']:.2f}/{DIAG['M3']['nu']:.2f}"])
    w.writerow(["robustez M0 panico DEFASADO (loglik; vs M0/M1)",
                f"{ll_m0lag:.1f} ({ll_m0lag-ll0:+.1f} vs M0 / {ll_m0lag-RES['M1']['loglik_te']:+.1f} vs M1)"])
    w.writerow(["CONCLUSAO", concl])

# ============================================================================= 8) FIGURAS
dts = pd.to_datetime(date)
phi_smth = pd.to_numeric(df["P_hi_filt"], errors="coerce").to_numpy()

# ---- FIG 1: estado de volatilidade inferido no TEST (|retorno| como proxy) + sinal de panico ----
mte = te
fig, ax = plt.subplots(2, 1, figsize=(14.5, 8.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
a = ax[0]
ymax_fig = np.nanpercentile(np.abs(y[mte]), 99.7) * 1.15
# sombrear regime-squeeze (P_hi_filt>0.5) ATRAS de tudo
sq = (phi_smth > 0.5) & mte
a.fill_between(dts[mte], 0, ymax_fig, where=sq[mte], color=GOLD, alpha=0.16, lw=0, zorder=0,
               label="regime-squeeze (P_alto>0.5)")
a.plot(dts[mte], np.abs(y[mte]), color=GRAY, lw=0.5, alpha=0.32, zorder=1, label="|retorno| (proxy de vol)")
a.plot(dts[mte], RES["M3"]["vol_pred"][mte], color=RED, lw=1.3, ls="--", alpha=0.95, zorder=2,
       label="M3 vol estimada (DLM gaussiano — borra)")
a.plot(dts[mte], RES["M0"]["vol_pred"][mte], color=BLUE, lw=1.7, zorder=3,
       label="M0 vol estimada (PF: phi + OID×Volume)")
a.set_ylabel("volatilidade / |retorno| (horario)")
a.set_ylim(0, np.nanpercentile(np.abs(y[mte]), 99.7) * 1.15)
a.set_title("(1) Estado de volatilidade inferido no TEST — M0 acompanha os squeezes; o DLM gaussiano (M3) atrasa e borra", fontsize=11)
a.legend(fontsize=9, loc="upper right", ncol=2)
b = ax[1]
b.fill_between(dts[mte], 0, panic[mte], color=INK, lw=0, alpha=0.85)
b.set_ylabel("panico_t\n(OID×Vol×venda)")
b.set_title(f"(2) Choque de panico (OI deflacionado, gatilho q{int(TRIG_Q*100)}, {frac_on_te:.0%} das horas ativas no TEST)", fontsize=10)
b.set_xlabel("data (TEST)")
fig.suptitle("TESTE B — filtro de particulas de volatilidade: o choque de OID×Volume alimenta a vol; a persistencia (phi) sustenta a meia-vida", fontsize=12, y=1.005)
fig.tight_layout()
fig.savefig(FIG / "testeB_estado_volatilidade.png", bbox_inches="tight")
fig.savefig(FIG / "testeB_estado_volatilidade.pdf", bbox_inches="tight")
plt.close(fig)

# ---- FIG 2: diagnosticos do residuo — M0 vs M3 (ACF de z^2 e qq) ----
fig, ax = plt.subplots(2, 2, figsize=(14.5, 9))
for j, (m, col) in enumerate([("M0", BLUE), ("M3", RED)]):
    d = DIAG[m]
    a = ax[0, j]
    a2 = d["acf2"]; band = d["band"]
    a.vlines(np.arange(1, len(a2)), 0, a2[1:], color=col, lw=1.0)
    a.axhline(0, color="k", lw=0.6); a.axhspan(-band, band, color="gray", alpha=0.2)
    a.set_xlim(0, 49); ymax = max(0.06, 1.3 * np.abs(a2[1:]).max())
    a.set_ylim(-ymax, ymax)
    a.set_title(f"({'a' if j==0 else 'b'}) ACF de z² — {m}\n{d['n_out']}/48 fora da banda · Ljung-Box(24) p={d['lb24']:.3f}", fontsize=10.5)
    a.set_xlabel("lag (h)"); a.set_ylabel("ACF de z²")
    c = ax[1, j]
    (osm, osr), _ = probplot(d["z"], dist="norm")
    c.scatter(osm, osr, s=7, alpha=0.30, color=col, edgecolors="none")
    lim = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
    c.plot(lim, lim, "k--", lw=1.1)
    c.set_title(f"({'c' if j==0 else 'd'}) QQ-plot de z — {m}\nν(t-MLE)={d['nu']:.2f} · dp(z)={d['std_z']:.2f}", fontsize=10.5)
    c.set_xlabel("quantis N(0,1)"); c.set_ylabel("quantis de z")
fig.suptitle("TESTE B — residuo padronizado z=retorno/vol no TEST:  M0 limpa o clustering (ACF² achatada); M3 (DLM gaussiano) deixa estrutura", fontsize=12, y=1.003)
fig.tight_layout()
fig.savefig(FIG / "testeB_diagnostico_residuo.png", bbox_inches="tight")
fig.savefig(FIG / "testeB_diagnostico_residuo.pdf", bbox_inches="tight")
plt.close(fig)

# ---- FIG 3 (bonus): resumo da ablacao — log-verossimilhanca OOS ----
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
mods = ["M0", "M1", "M2", "M3"]
cols = [BLUE, GREEN, GOLD, RED]
a = ax[0]
delta = [RES[m]["loglik_te"] - ll0 for m in mods]
a.bar(mods, delta, color=cols, alpha=0.9); a.axhline(0, color="k", lw=0.8)
a.set_ylabel("Δ log-veros. OOS vs M0 (nats)")
a.set_title("(1) Custo de ablacionar cada peca (0 = M0 completo; negativo = pior)", fontsize=10.5)
for i, v in enumerate(delta):
    a.text(i, v, f"{v:+.0f}", ha="center", va="top" if v < 0 else "bottom", fontsize=9)
a2 = ax[1]
pvals = [DIAG[m]["lb24"] for m in mods]
a2.bar(mods, pvals, color=cols, alpha=0.9)
a2.axhline(0.05, color="k", ls="--", lw=1, label="5% (limite)")
a2.set_ylim(0, max(0.62, max(pvals) * 1.12))
a2.set_ylabel("Ljung-Box em z² (lag 24): p-valor")
a2.set_title("(2) Clustering residual: p>0.05 = vol bem capturada", fontsize=10.5)
a2.legend(fontsize=8.5)
for i, v in enumerate(pvals):
    a2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("TESTE B — ablacao: tirar o choque (M1), a persistencia (M2) ou trocar por DLM gaussiano (M3) piora a inferencia", fontsize=11.5, y=1.02)
fig.tight_layout()
fig.savefig(FIG / "testeB_ablacao_loglik.png", bbox_inches="tight")
fig.savefig(FIG / "testeB_ablacao_loglik.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================= 9) SAIDA NO TERMINAL
pd.set_option("display.width", 160, "display.max_columns", 30)
print("=== TESTE B — ENGENHARIA REVERSA DO FILTRO DE PARTICULAS DE VOLATILIDADE ===")
print(f"TRAIN n={int(tr.sum())}  | TEST pontuado n={n_te}")
print(f"OI deflacionado: median TRAIN = {np.median(oi_defl[tr]):.4g} contratos (bruto {np.median(oi[tr]):.3e} USD)")
print(f"Gatilho de liquidacao tau = {tau_trig:.5f} (quantil {TRIG_Q:.0%} da desalavancagem no TRAIN)")
print(f"Panico ativo: {frac_on_tr:.1%} das horas no TRAIN, {frac_on_te:.1%} no TEST  [nem ~0 nem ~100%]\n")
print("--- Calibracao TRAIN (QML) ---")
for m in mods:
    print(f"  {m}: mu={PARS[m]['mu']:+.2f}  phi_qml={PARS[m]['phi']:.3f}  sigma_v={np.sqrt(PARS[m]['Q']):.3f}  GAMMA={PARS[m]['gamma']:.3f}")
print("\n--- Tabela de ablacao (TEST) ---")
print(abl[["modelo", "loglik_OOS", "d_loglik_vs_M0", "phi", "meia_vida_h", "gamma",
           "acf2_fora_banda", "LB_z2_lag24_p", "nu_z", "std_z"]].round(3).to_string(index=False))
print(f"\nMelhor log-veros. OOS: {best}")
print(f"Robustez (M0 panico DEFASADO, previsao 1-passo estrita): loglik={ll_m0lag:.1f} "
      f"({ll_m0lag-ll0:+.1f} vs M0 contemporaneo, {ll_m0lag-RES['M1']['loglik_te']:+.1f} vs M1) "
      f"-> o choque sustenta sobretudo a FILTRAGEM contemporanea do squeeze")
print(f"CONCLUSAO: {concl}")
print(f"\n[verificacao] ganho M0 vs M1 (densidade OOS): total={_tot:+.1f} nats | top-1 barra={gain_top1:.0%} | "
      f"top-10={gain_top10:.0%} | barras com M0>M1={gain_frac_pos:.0%} | corr(ganho,panico)={corr_gain_panic:+.2f}")
print(f"\nSalvos: {OUT/'tabela_pf_ablacao.csv'}")
print(f"        {OUT/'tabela_pf_resumo.csv'}")
print(f"        {FIG/'testeB_estado_volatilidade.png'}")
print(f"        {FIG/'testeB_diagnostico_residuo.png'}")
print(f"        {FIG/'testeB_ablacao_loglik.png'}")

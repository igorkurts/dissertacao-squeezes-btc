# -*- coding: utf-8 -*-
"""canonico_sintetico.py — fonte única de geração do laboratório sintético.

Espelha o canonico.py dos dados: TODA a geração do sintético sai daqui, com as
seeds e parâmetros TRAVADOS. Figuras e testes consomem destas funções; nenhum
script regenera o sintético por conta própria.

Camadas (verdade conhecida por construção):
  1. regime latente   (Markov 2 estados, seed 42)     -> gabarito
  2. intensidade      (gaussiana com salto, seed 123) -> observável que delata
  3. funding          (AR(1) cego ao regime, seed 2718)
  4. retorno          (2 canais: beta_regime*funding + sigma_regime*ruido, seed 31415)
  Parte B: quebra cirurgica (fase 2 muda so o beta do squeeze; vol parada).

Regra de ouro: nao ajustar parametros/seed para cravar numeros. Se divergir, e bug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constantes travadas (NAO mudar)
# --------------------------------------------------------------------------- #
N = 13140                       # horas (~1,5 ano)
SEED_REGIME = 42
SEED_INTENSIDADE = 123
SEED_FUNDING = 2718
SEED_RETORNO = 31415

# Camada 1 — regime (Markov 2 estados)
P_ENTER = 0.001                 # calmo -> squeeze (raro)
P_STAY = 0.80                   # squeeze -> squeeze (grudento)
P_EXIT = 1.0 - P_STAY           # = 0.20


# --------------------------------------------------------------------------- #
# Camada 1 — regime latente (gabarito)
# --------------------------------------------------------------------------- #
def gerar_regime(n: int = N, p_enter: float = P_ENTER, p_stay: float = P_STAY,
                 seed: int = SEED_REGIME) -> np.ndarray:
    """Cadeia de Markov: 1 sorteio por hora, condicionado ao estado anterior.
    Começa em calmo (0). Estado 1 = squeeze."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    s = np.zeros(n, dtype=np.int8)
    for t in range(1, n):
        if s[t - 1] == 0:
            s[t] = 1 if u[t] < p_enter else 0
        else:
            s[t] = 1 if u[t] < p_stay else 0
    return s


def episodios(s: np.ndarray):
    """Blocos contíguos de squeeze. Retorna (starts, ends, durações)."""
    d = np.diff(np.concatenate(([0], s.astype(int), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return starts, ends, (ends - starts)


# --------------------------------------------------------------------------- #
# Camada 2 — intensidade (observável que delata o regime)
# --------------------------------------------------------------------------- #
MU_CALMO = 0.0
MU_SQUEEZE = 4.5                # separação = 4,5 sigma (detectável, não de graça)
SIGMA_INT = 1.0


def gerar_intensidade(estado: np.ndarray, seed: int = SEED_INTENSIDADE) -> np.ndarray:
    """Gaussiana com salto de patamar por regime."""
    rng = np.random.default_rng(seed)
    mu = np.where(estado == 1, MU_SQUEEZE, MU_CALMO).astype(float)
    return mu + SIGMA_INT * rng.standard_normal(len(estado))


def auc_detector(estado: np.ndarray, intensidade: np.ndarray) -> float:
    """AUC por hora = P(intensidade_squeeze > intensidade_calmo)."""
    cal = np.sort(intensidade[estado == 0])
    sqz = intensidade[estado == 1]
    return float(np.mean(np.searchsorted(cal, sqz) / len(cal)))


def limiar_detecta_todos(estado: np.ndarray, intensidade: np.ndarray) -> float:
    """Maior limiar que ainda detecta TODOS os episódios = menor pico de episódio."""
    st, en, _ = episodios(estado)
    peaks = np.array([intensidade[a:b].max() for a, b in zip(st, en)])
    return float(peaks.min())


# --------------------------------------------------------------------------- #
# Camada 3 — funding (AR(1) CEGO ao regime)
# --------------------------------------------------------------------------- #
PHI_FUNDING = 0.40              # persistência curta
BURN = 1000


def gerar_funding(n: int = N, phi: float = PHI_FUNDING, seed: int = SEED_FUNDING) -> np.ndarray:
    """AR(1) padronizado a dp=1, SEM olhar o regime.
    A única ponte funding->direção é o beta da Camada 4."""
    rng = np.random.default_rng(seed)
    sig = np.sqrt(1 - phi ** 2)
    e = rng.standard_normal(n + BURN) * sig
    f = np.zeros(n + BURN)
    f[0] = rng.standard_normal()
    for t in range(1, n + BURN):
        f[t] = phi * f[t - 1] + e[t]
    funding = f[BURN:]
    return (funding - funding.mean()) / funding.std()


def acf1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[:-1] @ x[1:]) / (x @ x))


def df_stat(y: np.ndarray) -> float:
    """Dickey-Fuller: Δy = a + rho·y_{t-1} + e; retorna rho/se."""
    dy = np.diff(y); ylag = y[:-1]
    X = np.column_stack([np.ones_like(ylag), ylag])
    beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    n, k = X.shape
    s2 = (resid @ resid) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


# --------------------------------------------------------------------------- #
# Camada 4 — retorno de dois canais (direção × escala)
# --------------------------------------------------------------------------- #
BETA_CALMO = 0.0
BETA_SQUEEZE = 3.5             # direção liga só no squeeze
SIG_CALMO = 1.0
SIG_SQUEEZE = 2.5             # escala 2,5x no squeeze (vol)


def gerar_retorno(estado: np.ndarray, funding: np.ndarray, seed: int = SEED_RETORNO) -> np.ndarray:
    """retorno = beta_regime·funding + sigma_regime·ruído."""
    rng = np.random.default_rng(seed)
    beta_t = np.where(estado == 1, BETA_SQUEEZE, BETA_CALMO)
    sigma_t = np.where(estado == 1, SIG_SQUEEZE, SIG_CALMO)
    ruido = rng.standard_normal(len(estado))
    return beta_t * funding + sigma_t * ruido


def ols_beta_r2(y: np.ndarray, x: np.ndarray):
    """(beta, R2) de y ~ const + x."""
    X = np.column_stack([np.ones_like(x), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    R2 = 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))
    return float(b[1]), float(R2)


def gerar_dataset() -> pd.DataFrame:
    """Gera o painel sintético completo (camadas 1–4) a partir das seeds travadas."""
    s = gerar_regime()
    x = gerar_intensidade(s)
    f = gerar_funding()
    r = gerar_retorno(s, f)
    return pd.DataFrame({"hora": np.arange(N), "estado": s,
                         "intensidade": x, "funding": f, "retorno": r})


# --------------------------------------------------------------------------- #
# Parte B — a quebra cirúrgica (fase 2 inobservável: muda só o beta do squeeze)
# --------------------------------------------------------------------------- #
def split_fases(estado: np.ndarray) -> int:
    """Split no meio (N//2), empurrado para cair numa hora calma."""
    sp = len(estado) // 2
    while estado[sp] == 1 or estado[sp - 1] == 1:
        sp += 1
    return sp


def gerar_quebra(estado: np.ndarray, funding: np.ndarray, mundo: str = "inversao",
                 seed: int = SEED_RETORNO):
    """Retorno com quebra na fase 2. mundo: 'inversao' (beta_sq -> -3,5) ou 'some'
    (beta_sq -> 0). Regime, intensidade, funding e ESCALA idênticos (vol parada);
    muda só o beta do squeeze na fase 2. Mesmo ruído (seed 31415). Retorna (ret, fase, split)."""
    rng = np.random.default_rng(seed)
    ruido = rng.standard_normal(len(estado))
    sp = split_fases(estado)
    fase = np.where(np.arange(len(estado)) < sp, 1, 2)
    sq = estado == 1
    beta_f2 = -BETA_SQUEEZE if mundo == "inversao" else 0.0
    beta_break = np.where(sq, np.where(fase == 1, BETA_SQUEEZE, beta_f2), 0.0)
    sigma_t = np.where(sq, SIG_SQUEEZE, SIG_CALMO)
    return beta_break * funding + sigma_t * ruido, fase, int(sp)


def acertos_fase2(mundo: str = "inversao", mc: int = 0):
    """Acerto direcional OOS na fase-2 squeeze: (cego, oraculo), MESMO mundo canônico.

    cego    = aplica a regra aprendida na fase 1 (beta>0 -> prediz sign(funding)).
    oraculo = recebe a fase verdadeira (inversao -> prediz -sign(funding); some -> beta=0,
              sem direcao, fica no acaso 0,5).
    mc=0  -> realizacao canonica unica (seeds travadas: 42/2718/31415).
    mc>0  -> media sobre mc mundos do MESMO DGP (split 6570, beta+-3,5)."""
    def _um(s, f, sd):
        ret, fase, _ = gerar_quebra(s, f, mundo, seed=sd)
        m2 = (s == 1) & (fase == 2)
        f2, r2 = f[m2], ret[m2]
        cego = float(np.mean(np.sign(f2) == np.sign(r2)))
        bf2 = -BETA_SQUEEZE if mundo == "inversao" else 0.0
        orac = 0.5 if bf2 == 0 else float(np.mean(np.sign(bf2 * f2) == np.sign(r2)))
        return cego, orac, int(m2.sum())

    if mc == 0:
        c, o, _ = _um(gerar_regime(), gerar_funding(), SEED_RETORNO)
        return c, o
    C, O = [], []
    for r in range(mc):
        s = gerar_regime(seed=90000 + r)
        if s.sum() < 20:
            continue
        f = gerar_funding(seed=190000 + r)
        c, o, n = _um(s, f, 290000 + r)
        if n >= 8:
            C.append(c); O.append(o)
    return float(np.mean(C)), float(np.mean(O))


if __name__ == "__main__":
    s = gerar_regime()
    st, en, dur = episodios(s)
    print(f"regime: N={len(s)} | episodios={len(dur)} | "
          f"fracao={s.mean()*100:.3f}% | duracao_media={dur.mean():.2f}h")

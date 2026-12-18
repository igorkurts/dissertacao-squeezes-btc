# -*- coding: utf-8 -*-
"""Módulo comum dos scripts do Teste A (direção: fair game por
imprevisibilidade de regime, não por ausência de sinal).

Convenções:
  - funding padronizado por z-score MÓVEL CAUSAL de 30 dias (sem look-ahead);
  - regime de squeeze via P_hi_filt (probabilidade filtrada do regime alto);
  - eventos: 15 squeezes, dir = +1 short / -1 long; sinal aprendido no TRAIN;
  - β estado: Kalman (RW e AR(1)), mais o suavizador RTS (forward-backward).
SPLIT TRAIN->TEST = 2025-07-01 (a virada bull -> pós-pico, "verdade" do change-point).
"""
from __future__ import annotations
import os, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-ta")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from caminhos import DADOS_BTC, DADOS_SQUEEZES, PROB_REGIME, SAIDAS   # comum/caminhos.py
FIG  = SAIDAS / "figuras"; RES = SAIDAS / "resultados"

SPLIT = pd.Timestamp("2025-07-01")                          # virada verdadeira
WINS  = [8, 16, 24, 48, 72, 96, 168]
SEED  = 20260619

# paleta
INK="#2c3e50"; RED="#c0392b"; BLUE="#1f618d"; GREEN="#2f7d55"; GOLD="#c9a227"; GRAY="#95a5a6"
plt.rcParams.update({"figure.dpi":130,"savefig.dpi":205,"font.size":11,"axes.grid":True,
    "grid.alpha":0.22,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#b8b8b8","savefig.facecolor":"white"})

def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG/f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------
# dados reais + regime + funding causal
# ----------------------------------------------------------------------
def load_real():
    fr=[]
    for s in ["TRAIN","TEST"]:
        d=pd.read_csv(DADOS_BTC/f"dataset_tese_btc_{s}.csv",parse_dates=["date"]); d["split"]=s; fr.append(d)
    df=pd.concat(fr,ignore_index=True).sort_values("date").reset_index(drop=True).set_index("date")
    df["fund"]=pd.to_numeric(df["fundingRate"],errors="coerce")
    df["ret"]=pd.to_numeric(df["target_return"],errors="coerce")
    prob=pd.read_csv(PROB_REGIME,
                     parse_dates=["date"]).set_index("date")
    df=df.join(prob[["P_hi_filt"]])
    df["fz24"]=fz_window(df["fund"],24)
    df["tr"]=(df.split=="TRAIN"); df["sq"]=(df["P_hi_filt"]>0.5)
    return df

def fz_window(fund, w, W=30):
    """z móvel causal: soma em w h, padroniza pelos últimos W dias (só passado)."""
    fa=fund.rolling(w,min_periods=w).sum()
    Wh=W*24; mp=7*24
    mu=fa.rolling(Wh,min_periods=mp).mean().shift(1)
    sd=fa.rolling(Wh,min_periods=mp).std(ddof=0).shift(1)
    return (fa-mu)/sd

def load_events(df=None):
    ev=pd.read_csv(DADOS_SQUEEZES/"metadados"/"eventos_squeezes.csv",
                   parse_dates=["evento"]).sort_values("evento").reset_index(drop=True)
    ev["dir"]=np.where(ev.tipo=="short",1,-1)               # +1 short (sobe), -1 long (cai)
    if df is not None:
        ev["fz24"]=[df["fz24"].get(t,np.nan) for t in ev.evento]
        ev=ev.dropna(subset=["fz24"]).reset_index(drop=True)
        trm=ev.split=="TRAIN"
        sign_tr=np.sign(ev[trm].query("dir==1").fz24.mean()-ev[trm].query("dir==-1").fz24.mean())
        ev["pred"]=np.where(sign_tr*ev.fz24>0,1,-1); ev["hit"]=ev.pred==ev.dir
        ev.attrs["sign_tr"]=float(sign_tr)
    return ev

# ----------------------------------------------------------------------
# Kalman (β estado) — observação r_t = β_t · x_t + ε  (x_t = fz24)
# ----------------------------------------------------------------------
def kalman_rw(y, x, se, sn, b0=0.0, P0=None):
    """Filtro forward, estado passeio aleatório. Retorna trajetórias e loglik."""
    n=len(y); P0=(sn**2 if P0 is None else P0)
    bf=np.empty(n); Pf=np.empty(n); bp=np.empty(n); Pp=np.empty(n); ll=0.0
    b=b0; P=P0
    for t in range(n):
        bpt=b; Ppt=P+sn**2                                  # predição (RW)
        F=x[t]**2*Ppt+se**2; e=y[t]-bpt*x[t]
        ll+=-0.5*(np.log(2*np.pi*F)+e**2/F)
        K=Ppt*x[t]/F; b=bpt+K*e; P=Ppt*(1-K*x[t])
        bf[t]=b; Pf[t]=P; bp[t]=bpt; Pp[t]=Ppt
    return dict(bf=bf,Pf=Pf,bp=bp,Pp=Pp,ll=float(ll))

def rts_smoother(y, x, se, sn, b0=0.0, P0=None):
    """RTS smoother (forward-backward) p/ estado RW. Usa todos os dados."""
    f=kalman_rw(y,x,se,sn,b0,P0); bf,Pf,bp,Pp=f["bf"],f["Pf"],f["bp"],f["Pp"]
    n=len(y); bs=bf.copy(); Ps=Pf.copy()
    for t in range(n-2,-1,-1):
        C=Pf[t]/Pp[t+1]
        bs[t]=bf[t]+C*(bs[t+1]-bp[t+1])
        Ps[t]=Pf[t]+C**2*(Ps[t+1]-Pp[t+1])
    return dict(bs=bs,Ps=Ps,bf=bf,Pf=Pf,ll=f["ll"])

def kalman_ar1(y, x, se, sn, phi, mu):
    n=len(y); bf=np.empty(n); Pf=np.empty(n); ll=0.0
    b=mu; P=sn**2/max(1-phi**2,1e-6)
    for t in range(n):
        bpt=mu+phi*(b-mu); Ppt=phi**2*P+sn**2
        F=x[t]**2*Ppt+se**2; e=y[t]-bpt*x[t]
        ll+=-0.5*(np.log(2*np.pi*F)+e**2/F)
        K=Ppt*x[t]/F; b=bpt+K*e; P=Ppt*(1-K*x[t])
        bf[t]=b; Pf[t]=P
    return dict(bf=bf,Pf=Pf,ll=float(ll))

def fit_rw_hyper(y, x, sd_scale=None):
    """Estima (se, sn) do RW por ML no TRAIN (Nelder-Mead)."""
    from scipy import optimize
    sdy=np.std(y) if sd_scale is None else sd_scale
    r=optimize.minimize(lambda p:-kalman_rw(y,x,np.exp(p[0]),np.exp(p[1]))["ll"],
                        [np.log(sdy),np.log(sdy*0.05)],method="Nelder-Mead",
                        options={"maxiter":800})
    return np.exp(r.x[0]), np.exp(r.x[1]), -r.fun

def squeeze_series(df):
    """Subsérie das horas de squeeze (gaps de calmo colapsados), com timestamps."""
    m=df["sq"].values & np.isfinite(df["ret"].values) & np.isfinite(df["fz24"].values)
    sub=df.loc[m, ["ret","fz24","tr"]].copy()
    return sub

if __name__=="__main__":
    df=load_real(); ev=load_events(df)
    print("OK _comum: linhas",len(df),"| squeeze h",int(df.sq.sum()),
          "| eventos",len(ev),"| sign_tr",ev.attrs["sign_tr"])
    print("acc TRAIN",ev[ev.split=='TRAIN'].hit.mean(),"acc TEST",ev[ev.split=='TEST'].hit.mean())

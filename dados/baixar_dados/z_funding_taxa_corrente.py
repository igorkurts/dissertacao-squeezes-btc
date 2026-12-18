# -*- coding: utf-8 -*-
"""O z do funding passa a padronizar a taxa da própria hora.

ANTES (definição anterior de preparar_dados_btc.py):
    z_t = (fr_{t-1} - mu_t) / sigma_t,   funding_prev = fundingRate[t-1]
DEPOIS:
    z_t = (fr_t - mu_t) / sigma_t
Nos dois casos, mu_t e sigma_t são a média e o desvio-padrão de fr nas 720 h que terminam em t-1
(8 640 velas na base de 5 min): as colunas funding_mean e funding_std não mudam. O z continua causal.
A taxa fr_t é conhecida na abertura da vela t, porque o funding é liquidado na hora cheia (0 h, 8 h e
16 h UTC) e entra na vela da liquidação (corrigir_funding_hora.py).

MOTIVO: o funding fica disponível na hora em que sai; não há razão para atrasá-lo uma vela.

O QUE MUDA: só a coluna funding_zscore. z_novo - z_antigo = (fr_t - fr_{t-1}) / sigma_t, que só não é
zero nas velas em que a taxa troca (a vela da liquidação). Nas demais velas o valor fica igual byte a
byte. As colunas fundingRate, funding_prev, funding_mean e funding_std ficam como estão.

Arquivos: as quatro bases (dataset_tese_btc{,_5m}_{TRAIN,TEST}.csv) e as cópias do funding_zscore em
dados_limpos_1h.csv e nas janelas dos squeezes (dados/squeezes e
dados/squeezes_corrigidos_entradas), atualizadas pela data.

Uso:  python dados/baixar_dados/z_funding_taxa_corrente.py [--dry-run]
Idempotente: rodado de novo, encontra o z já na forma nova e não muda nada. Os originais vão para
dados/_pre_funding_z_20261103/ (fora do git), com a mesma estrutura de pastas.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS, DADOS_BTC, DADOS_SQUEEZES  # noqa: E402
from corrigir_funding_hora import ler, num, para_float, sha, texto  # noqa: E402

BACKUP = DADOS / "_pre_funding_z_20261103"
TOL_ESTADO = 1e-10   # z armazenado × fórmula recalculada (a de 5 min tem média e dp gravados com 16 algarismos)
TOL_COPIA = 1e-12    # cópia × base


def gravar(p: Path, cab, linhas, dry: bool) -> bool:
    novo = texto(cab, linhas)
    if novo == p.read_text(encoding="utf-8"):
        return False
    if not dry:
        destino = BACKUP / p.relative_to(DADOS)
        if not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, destino)
        p.write_text(novo, encoding="utf-8")
    return True


def dif_rel(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1.0))) if ok.any() else 0.0


def converter_base(freq: str, dry: bool) -> dict:
    pref = "" if freq == "1h" else "_5m"
    arquivos = [DADOS_BTC / f"dataset_tese_btc{pref}_{s}.csv" for s in ("TRAIN", "TEST")]
    lidos = [ler(a) for a in arquivos]
    for a, (cab, linhas) in zip(arquivos, lidos):
        assert texto(cab, linhas) == a.read_text(encoding="utf-8"), f"{a.name}: o CSV não faz ida e volta exata"
    cab = lidos[0][0]
    assert lidos[1][0] == cab
    n_tr = len(lidos[0][1])
    linhas = lidos[0][1] + lidos[1][1]
    cols = ["date", "fundingRate", "funding_prev", "funding_mean", "funding_std", "funding_zscore"]
    ix = {c: cab.index(c) for c in cols}
    datas = pd.DatetimeIndex(pd.to_datetime([l[ix["date"]] for l in linhas]))
    v = {c: np.array([para_float(l[ix[c]]) for l in linhas]) for c in cols[1:]}

    z_antigo = (v["funding_prev"] - v["funding_mean"]) / v["funding_std"]
    z_novo = (v["fundingRate"] - v["funding_mean"]) / v["funding_std"]
    d_antigo, d_novo = dif_rel(v["funding_zscore"], z_antigo), dif_rel(v["funding_zscore"], z_novo)
    if d_novo < TOL_ESTADO and not np.all(z_antigo[np.isfinite(z_antigo)] == z_novo[np.isfinite(z_novo)]):
        estado = "já usa fr_t"
    elif d_antigo < TOL_ESTADO:
        estado = "usa fr_{t-1}"
    else:
        raise AssertionError(f"{freq}: o z armazenado não bate com nenhuma das duas fórmulas "
                             f"(dif. relativa {d_antigo:.2e} com fr_t-1, {d_novo:.2e} com fr_t)")

    rel = dict(freq=freq, linhas=len(datas), estado_encontrado=estado,
               conferencia_z_armazenado=d_antigo if estado == "usa fr_{t-1}" else d_novo)
    if estado == "já usa fr_t":
        rel["linhas_alteradas"] = 0
        return dict(relatorio=rel, antigo=pd.Series(v["funding_zscore"], index=datas), novo=pd.Series(v["funding_zscore"], index=datas))

    # Base de 1 h: média e dp gravados com precisão completa, o z novo é a fórmula direta (o mesmo número
    # que preparar_dados_btc.py daria). Base de 5 min: média e dp gravados com 16 algarismos; recalcular o
    # z inteiro a partir deles erraria em até 6e-12, então soma-se ao z armazenado só a diferença.
    direto = d_antigo < 1e-14
    incremento = (v["fundingRate"] - v["funding_prev"]) / v["funding_std"]
    if not direto:
        z_novo = v["funding_zscore"] + incremento
    rel["z_novo_calculado"] = "(fr_t - funding_mean) / funding_std" if direto else "z armazenado + (fr_t - fr_{t-1}) / funding_std"
    # só troca onde a fórmula nova dá outro número; nas demais linhas o texto fica como está
    ok = np.isfinite(z_novo)
    muda = ok & (v["fundingRate"] != v["funding_prev"])
    for i in np.flatnonzero(muda):
        linhas[i][ix["funding_zscore"]] = num(z_novo[i])
    z_final = np.where(muda, z_novo, v["funding_zscore"])

    # conferências: só muda onde a taxa troca, e a troca é na vela da liquidação
    troca = v["fundingRate"] != v["funding_prev"]
    t_muda = datas[muda]
    rel.update(
        linhas_alteradas=int(muda.sum()),
        linhas_com_troca_de_taxa=int((troca & ok).sum()),
        horas_UTC_das_linhas_alteradas={int(k): int(n) for k, n in pd.Series(t_muda.hour).value_counts().sort_index().items()},
        fora_de_0_8_16h=int((~((t_muda.minute == 0) & (t_muda.hour % 8 == 0))).sum()),
        max_abs_dz=float(np.max(np.abs(incremento[muda]))) if muda.any() else 0.0,
        mediana_abs_dz=float(np.median(np.abs(incremento[muda]))) if muda.any() else 0.0,
        identidade_dz=float(np.max(np.abs((z_novo - v["funding_zscore"]) - incremento)[ok])),
        sem_mudanca_onde_a_taxa_nao_troca=bool(np.all((z_novo == v["funding_zscore"]) | ~ok | muda) if direto else True),
    )
    assert rel["sem_mudanca_onde_a_taxa_nao_troca"] and rel["fora_de_0_8_16h"] == 0 and rel["identidade_dz"] < 1e-12
    rel["arquivos"] = {}
    for a, parte in zip(arquivos, (linhas[:n_tr], linhas[n_tr:])):
        antes = sha(a)
        alterado = gravar(a, cab, parte, dry)
        rel["arquivos"][a.name] = (antes, sha(a) if (alterado and not dry) else antes)
    return dict(relatorio=rel, antigo=pd.Series(v["funding_zscore"], index=datas), novo=pd.Series(z_final, index=datas))


def atualizar_copia(arq: Path, res: dict, dry: bool) -> dict:
    cab, linhas = ler(arq)
    assert texto(cab, linhas) == arq.read_text(encoding="utf-8"), f"{arq}: o CSV não faz ida e volta exata"
    if "funding_zscore" not in cab:
        return dict(arquivo=str(arq.relative_to(DADOS)), linhas_alteradas=0, gravado=False)
    j, idate = cab.index("funding_zscore"), cab.index("date")
    antigo, novo = res["antigo"], res["novo"]
    n_alt, maior = 0, 0.0
    for l in linhas:
        t = pd.Timestamp(l[idate])
        if t not in novo.index:
            continue
        a_arq, a_base, n_base = para_float(l[j]), antigo.at[t], novo.at[t]
        if not (np.isnan(a_arq) and np.isnan(a_base)):
            maior = max(maior, abs(a_arq - a_base) / max(abs(a_base), 1.0))
        if n_base != a_base:
            l[j] = num(n_base)
            n_alt += 1
    assert maior < TOL_COPIA, f"{arq}: o funding_zscore não é cópia da base (dif. relativa {maior:.2e})"
    gravado = gravar(arq, cab, linhas, dry) if n_alt else False
    return dict(arquivo=str(arq.relative_to(DADOS)), linhas_alteradas=n_alt, gravado=gravado)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="mede e informa, sem gravar")
    a = ap.parse_args()

    res = {f: converter_base(f, a.dry_run) for f in ("1h", "5m")}
    for f, r in res.items():
        print(f"\n== base de {f}")
        for k, x in r["relatorio"].items():
            print(f"   {k}: {x}")

    copias = [(DADOS_BTC / "dados_limpos_1h.csv", "1h")]
    for raiz in (DADOS_SQUEEZES, DADOS / "squeezes_corrigidos_entradas"):
        for p in sorted(raiz.rglob("*.csv")):
            partes = p.relative_to(raiz).parts
            if "1h" in partes or "5m" in partes:
                copias.append((p, "1h" if "1h" in partes else "5m"))
    print("\ncópias do funding_zscore:")
    total = 0
    for p, f in copias:
        r = atualizar_copia(p, res[f], a.dry_run)
        if r["linhas_alteradas"]:
            total += 1
            print(f"   {r['arquivo']}: {r['linhas_alteradas']} linhas")
    print(f"   ({total} de {len(copias)} arquivos com mudança)")
    print("\n(dry-run: nada foi gravado)" if a.dry_run else f"\noriginais em {BACKUP.relative_to(DADOS.parent)}/")


if __name__ == "__main__":
    main()

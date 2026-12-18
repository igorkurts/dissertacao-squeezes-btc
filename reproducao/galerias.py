#!/usr/bin/env python3
"""Escreve a galeria de figuras no README de cada tema (economia, teoria, experimentos, modelo).

Lê `reproducao/manifesto_figuras.csv` e troca o trecho entre `<!-- figuras:inicio -->` e `<!-- figuras:fim -->`
de `<tema>/README.md` por uma tabela de duas colunas: prévia (PNG de `<tema>/figuras/png/`), título, link para o PDF
e para o script. Rodar depois de `reproduzir.py --atualizar-figuras`:

    python reproducao/galerias.py              # escreve
    python reproducao/galerias.py --conferir   # só confere se os README estão em dia (não grava; sai com erro se não estiverem)
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
TEMAS = ("economia", "teoria", "experimentos", "modelo")

TITULOS = {
    "introducao/prata_trading_volume_perps.pdf": "Prata: futuro COMEX e perpétuo on-chain",
    "economia/continuosf.pdf": "Série contínua ajustada pela rolagem",
    "economia/funding-rate.pdf": "Funding rate: o perpétuo e o spot",
    "economia/nearest.pdf": "Vencimento mais próximo e os saltos da rolagem",
    "economia/slippage.pdf": "Slippage: a mesma ordem em livros diferentes",
    "economia/squeeze.pdf": "O squeeze, esquemático",
    "economia/liquidez_futuros_cme_2018.pdf": "Os futuros da CME e o ciclo de 2017 a 2019",
    "squeezes/squeezes_eventos_2x2.pdf": "Quatro squeezes noticiados e as cascatas da regra",
    "MLD/wold_estado_previsao.pdf": "Decomposição de Wold: estado e previsão",
    "fama/fama_01_random_walk_tigela.pdf": "Hierarquia de Fama: passeio aleatório",
    "fama/fama_02_martingale_condicional.pdf": "Hierarquia de Fama: martingal",
    "fama/fama_03_fair_game_inovacao.pdf": "Hierarquia de Fama: jogo justo",
    "fama/fama_acf_hierarquia.pdf": "Hierarquia de Fama pela FAC",
    "fama/fama_integracao_impulso.pdf": "Integração e resposta ao impulso",
    "memoria/adf_kpss_guia.pdf": "Testes ADF e KPSS",
    "memoria/estacionariedade_acf.pdf": "Estacionariedade fraca e FAC",
    "memoria/fama_acf_pacf_memorias.pdf": "Memória finita, geométrica e permanente",
    "memoria/wold_ruido_branco_acf.pdf": "Decomposição de Wold: ruído branco e FAC",
    "descritiva/decomposicao_oi.pdf": "Do valor à quantidade: o OI deflacionado",
    "descritiva/anatomia_squeeze.pdf": "A assinatura do squeeze",
    "descritiva/regra_na_pratica.pdf": "A regra de identificação na prática",
    "descritiva/intensidade_5min_catalogo.pdf": "Ocorrência e intensidade em 5 minutos",
    "descritiva/mapa_risco.pdf": "O mapa de risco",
    "descritiva/granularidade.pdf": "A escala do evento: 5 minutos e 1 hora",
    "descritiva/sazonalidade_volume.pdf": "Calendário e memória",
    "descritiva/funding_janela.pdf": "O funding e a direção da cascata",
    "descritiva/funding_padronizacao.pdf": "Por que padronizar o funding",
    "descritiva/funding_ruido_branco.pdf": "O funding hora a hora",
    "descritiva/funding_rolling_corr.pdf": "A correlação dia após dia",
    "sintetico/convergencia.pdf": "Sintético: a direção se recupera no caso base",
    "sintetico/regime.pdf": "Sintético: a intensidade revela o regime",
    "sintetico/inversao.pdf": "Sintético: a inversão da direção",
    "modelo/direcao_virada_media.pdf": "A direção cascata a cascata",
    "modelo/estac_funding_foco.pdf": "O funding em torno da virada",
    "modelo/qq_mapa_calor.pdf": "A cauda do resíduo",
    "modelo/acf_residuo_quadrado.pdf": "A memória do resíduo",
    "modelo/H1_circulos.pdf": "A cadeia de três estados",
    "modelo/H0_estados_velas.pdf": "Uma hora de cada estado",
    "modelo/volatil_x_cascata.pdf": "O estado volátil e a cascata",
    "modelo/H5_alarme.pdf": "O alarme",
    "modelo/acf_r2.pdf": "A memória do retorno ao quadrado",
    "modelo/qq_pit_residuo.pdf": "O resíduo do nível local gaussiano",
    "modelo/vbkalman_t_volatilidade.pdf": "A t-Student corrige a forma",
    "modelo/ruido_linearizacao.pdf": "O ruído da linearização",
    "PF/f1.pdf": "Filtro de partículas: a nuvem inicial",
    "PF/f3.pdf": "Filtro de partículas: os pesos",
    "PF/f4.pdf": "Filtro de partículas: a reamostragem",
    "PF/f8.pdf": "Filtro de partículas: a estimativa final",
    "PF/pf_regime_R4.pdf": "Filtro de partículas com mudança de regime",
    "PF/pf_barco.gif": "Animação: previsão, atualização e reamostragem",
    "PF/pf_regime.gif": "Animação: o filtro com e sem regime",
    "nuts/nuts_figura_1_custo_cegueira.pdf": "NUTS: o custo da cegueira",
    "nuts/nuts_figura_2_arvore_tempo.pdf": "NUTS: a árvore no tempo",
    "nuts/nuts_figura_3_freio_emergencia.pdf": "NUTS: o freio de emergência",
}


def celula(l: dict, tema: str) -> str:
    arq = Path(l["arquivo"]).relative_to(tema)                     # figuras/<nome>
    previa = arq if arq.suffix == ".gif" else arq.parent / "png" / (arq.stem + ".png")
    script = Path(l["script"]).relative_to(tema) if l["script"].startswith(tema + "/") else Path("..") / l["script"]
    cap = "apêndice" if l["capitulo"].lower().startswith("ap") else f"cap. {l['capitulo']}"
    titulo = TITULOS.get(l["figura"], Path(l["figura"]).stem)
    tipo = "GIF" if arq.suffix == ".gif" else "PDF"
    return (f"**{l['n']}. {titulo}** ({cap})<br>[![{titulo}]({previa.as_posix()})]({arq.as_posix()})<br>"
            f"[{tipo}]({arq.as_posix()}) · script [`{script.as_posix()}`]({script.as_posix()})")


def galeria(linhas: list[dict], tema: str) -> str:
    cel = [celula(l, tema) for l in linhas]
    if len(cel) % 2:
        cel.append(" ")
    corpo = "\n".join(f"| {a} | {b} |" for a, b in zip(cel[0::2], cel[1::2]))
    return "| | |\n|---|---|\n" + corpo


def main() -> None:
    conferir = "--conferir" in sys.argv
    desatualizados = []
    with (RAIZ / "reproducao" / "manifesto_figuras.csv").open(encoding="utf-8") as f:
        man = list(csv.DictReader(f))
    for tema in TEMAS:
        linhas = [l for l in man if l["arquivo"].startswith(tema + "/") and l["estado"] == "aprovada"]
        readme = RAIZ / tema / "README.md"
        t = readme.read_text(encoding="utf-8")
        novo = f"<!-- figuras:inicio -->\n{galeria(linhas, tema)}\n<!-- figuras:fim -->"
        t2, n = re.subn(r"<!-- figuras:inicio -->.*?<!-- figuras:fim -->", lambda _: novo, t, flags=re.S)
        assert n == 1, f"{readme}: marcadores não encontrados"
        if conferir:
            ok = t2 == t
            desatualizados += [] if ok else [str(readme.relative_to(RAIZ))]
            print(f"{readme.relative_to(RAIZ)}: {len(linhas)} figuras; galeria {'em dia' if ok else 'DESATUALIZADA'}")
        else:
            readme.write_text(t2, encoding="utf-8")
            print(f"{readme.relative_to(RAIZ)}: {len(linhas)} figuras")
    if desatualizados:
        sys.exit(f"galerias desatualizadas: {desatualizados} (rode reproducao/galerias.py)")


if __name__ == "__main__":
    main()

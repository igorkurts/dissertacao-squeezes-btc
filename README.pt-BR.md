[English](README.md) · **Português** · [Русский](README.ru.md)

# Squeezes em futuros perpétuos de Bitcoin

[![testes](https://github.com/igorkurts/dissertacao-squeezes-btc/actions/workflows/testes.yml/badge.svg)](https://github.com/igorkurts/dissertacao-squeezes-btc/actions/workflows/testes.yml)

Código, dados e figuras da dissertação de mestrado em Estatística (IME-USP) sobre *squeezes* no futuro perpétuo BTCUSDT da Binance, em velas de 1 hora e de 5 minutos. A versão é a revisada depois da defesa.

**A dissertação.** *Dinâmica de squeezes no bitcoin: uma abordagem bayesiana por modelos lineares dinâmicos e filtros de partículas*, de Igor Gusev. Mestrado no Programa de Pós-Graduação em Probabilidade e Estatística do Instituto de Matemática, Estatística e Ciência da Computação (IME) da Universidade de São Paulo, com orientação do Prof. Dr. Maicon Josué Karling e defesa em 3 de setembro de 2026. Apoio do CNPq. Texto completo: [Biblioteca Digital de Teses e Dissertações da USP](https://teses.usp.br/teses/disponiveis/45/45133/tde-13112026-125402/pt-br.html).

**A pergunta.** Um *squeeze* torna o retorno do Bitcoin previsível?

**A resposta.** Depende do canal. O **tamanho** do movimento se prevê em parte: numa cadeia de três estados em velas de 5 minutos, o estado volátil ocupa 7,5 % do tempo e acende antes de uma em cada três cascatas, embora a maior parte dos alarmes seja falsa. O **lado** do movimento não se prevê a tempo: nenhuma regra aprendida no treino acerta a direção melhor que a média. O que separa os dois canais é se o estado que governa cada um pode ser observado no instante da decisão.

[![A assinatura do squeeze](experimentos/figuras/png/anatomia_squeeze.png)](experimentos/figuras/anatomia_squeeze.pdf)

**Comece por aqui:** três notebooks, na ordem da dissertação: [Mercado e dados](notebooks/01_mercado_e_dados.ipynb), [Teoria](notebooks/02_teoria.ipynb), [Resultados](notebooks/03_resultados.ipynb). Eles explicam cada figura, com fórmulas curtas e as tabelas da tese, e refazem as figuras a partir do código. Para ler no navegador, com as animações: [igorkurts.github.io/dissertacao-squeezes-btc](https://igorkurts.github.io/dissertacao-squeezes-btc/).

**Reproduzir em 3 comandos** (Python 3.14):

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python reproducao/reproduzir.py --saida saidas/regeneradas
```

O último comando refaz as 52 figuras da tese e as 2 animações em cerca de 7 minutos.

## O que é um *squeeze*

Um *squeeze* é uma cascata de liquidações. O preço anda num sentido, as posições alavancadas do lado oposto são fechadas à força, o *open interest* cai e esse fechamento empurra o preço ainda mais. A dissertação identifica essas cascatas nos dados, mede a sua intensidade, testa se o *funding* indica o lado que vai ser liquidado e modela o regime em que elas acontecem.

## Resultados principais

- **As cascatas.** Uma regra de identificação encontra 357 cascatas em dois anos: 318 no treino e 39 no teste, 219 de comprados saindo e 138 de vendidos. Na mediana, uma cascata dura 25 minutos e tira 1,7 % dos contratos. Das 15 notícias de *squeeze* do período, 11 coincidem com uma cascata no sentido noticiado.
- **A direção.** A relação entre o *funding* e o lado da cascata é nula no treino e aparece no teste. A fase que liga essa relação não deixa sinal observável no instante, e, com o que o treino ensina, a melhor previsão do lado é a média. Em tempo real, a direção é um jogo justo.
- **A variância.** O quadrado do retorno continua autocorrelacionado muito além do acaso. Na cadeia de três estados, o desvio-padrão do retorno de 5 minutos é de 7,4 pontos-base no estado calmo, 16,5 no intenso e 42,0 no volátil.
- **O controle sintético.** Num mundo simulado com a mesma volatilidade, o filtro que conhece a fase acerta 79,4 % das horas de *squeeze*, e o que a ignora acerta 20,6 %. Os métodos recuperam o que foi simulado, então uma falha nos dados reais aponta para o dado, e não para o método.
- **A implicação econômica.** A cascata típica move o preço 1,5 % em 25 minutos. Sair do mercado quando o estado volátil acende reduz a volatilidade mais do que sair ao acaso, mas o custo de entrar e sair, num estado que dura menos de duas horas, consome o ganho.

## Algumas figuras

Os três notebooks ([Mercado e dados](notebooks/01_mercado_e_dados.ipynb), [Teoria](notebooks/02_teoria.ipynb), [Resultados](notebooks/03_resultados.ipynb)) passam pelas 54 figuras, cada uma com uma linha sobre o que mostra. O GitHub os exibe com as imagens, e as mesmas páginas abrem no navegador em [igorkurts.github.io/dissertacao-squeezes-btc](https://igorkurts.github.io/dissertacao-squeezes-btc/).

| | |
|---|---|
| [![Quatro squeezes noticiados e as cascatas que a regra encontra](economia/figuras/png/squeezes_eventos_2x2.png)](economia/figuras/squeezes_eventos_2x2.pdf)<br>*Quatro squeezes noticiados e as cascatas que a regra encontra* | [![O mapa de risco](experimentos/figuras/png/mapa_risco.png)](experimentos/figuras/mapa_risco.pdf)<br>*O mapa de risco* |
| [![O alarme antes de uma cascata](modelo/figuras/png/H5_alarme.png)](modelo/figuras/H5_alarme.pdf)<br>*O alarme antes de uma cascata* | [![Uma hora de cada estado da cadeia](modelo/figuras/png/H0_estados_velas.png)](modelo/figuras/H0_estados_velas.pdf)<br>*Uma hora de cada estado da cadeia* |

## Por onde começar

Há uma versão completa em inglês, com código, comentários e figuras em inglês, em [btc-perpetual-squeezes](https://github.com/igorkurts/btc-perpetual-squeezes).

| Quero ver… | Pasta |
|---|---|
| a parte econômica (caps. 1 e 2: derivativos, *funding*, CME, *squeezes* reais) | [`economia/`](economia/) |
| a parte teórica (cap. 3: Fama, Wold, memória, filtro de partículas, NUTS) | [`teoria/`](teoria/) |
| a análise descritiva dos *squeezes* e o laboratório sintético (cap. 4) | [`experimentos/`](experimentos/) |
| o modelo: direção pelo *funding*, regime de três estados, volatilidade (cap. 4) | [`modelo/`](modelo/) |
| os dados e como foram baixados e corrigidos | [`dados/`](dados/) |
| a dissertação figura por figura, com fórmulas e tabelas | [`notebooks/`](notebooks/) |
| refazer as figuras ou rodar os testes | [`reproducao/`](reproducao/) |

Cada pasta de tema tem o mesmo formato: um `README.md` com a galeria das figuras (clique para abrir o PDF), a pasta `figuras/`, a pasta `resultados/` com o que as figuras leem pronto e uma subpasta de código por assunto.

## Estrutura

```
.
├── economia/       caps. 1 e 2 ─ figuras/, resultados/, metais/, derivativos/, squeezes/
├── teoria/         cap. 3, conclusão e apêndice ─ figuras/, fama/, wold/, memoria/, filtro_particulas/, nuts/
├── experimentos/   cap. 4 ─ figuras/, resultados/, descritiva/, sintetico/
├── modelo/         cap. 4 ─ figuras/, resultados/, direcao/, residuos/, regime/, volatilidade/
│
├── dados/          as bases (btc/, squeezes/, sintetico/, externos/...) e baixar_dados/, que as montou
├── reproducao/     reproduzir.py, manifesto_figuras.csv, testes das invariantes e auditoria dos dados
├── comum/          código compartilhado: caminhos, variáveis canônicas, estilo das figuras
├── notebooks/      01 mercado e dados, 02 teoria, 03 resultados (.ipynb e .html)
└── requirements.txt
```

As 52 figuras e as 2 animações estão em [`reproducao/manifesto_figuras.csv`](reproducao/manifesto_figuras.csv), uma linha por figura, com o script que a gera.

## Reprodução

Os testes das invariantes e a auditoria dos dados, que vêm antes de qualquer experimento:

```bash
.venv/bin/python reproducao/test_canonico.py
```

```bash
.venv/bin/python reproducao/auditoria_dados.py
```

Os scripts **leem** de `dados/` e de `<tema>/resultados/` e **escrevem** só em `saidas/`, que não é versionada. Outras opções, como refazer uma figura só, estão em [`reproducao/`](reproducao/).

## Dados

- **Fonte.** Velas, volume, *funding* e *open interest* do futuro perpétuo BTCUSDT, dos dados públicos da Binance ([data.binance.vision](https://data.binance.vision)). O script de download é [`dados/baixar_dados/baixar_btc_mensal.py`](dados/baixar_dados/baixar_btc_mensal.py). Os dados de CME e de metais vêm do Yahoo Finance e da Hyperliquid ([`dados/externos/`](dados/externos/)).
- **Amostra.** Treino de 01/01/2024 a 30/06/2025 e teste de 01/07/2025 a 31/12/2025 16:00 (UTC).
- **Eventos.** 15 *squeezes* noticiados, usados como validação externa (5 no treino e 10 no teste; 9 de comprados e 6 de vendidos), e o catálogo de cascatas da regra de identificação.
- **A base da tese é a de 19/06/2026**, com duas correções: o alinhamento do OI na base de 5 min (16/10/2026) e a hora do *funding* (03/11/2026). Um download novo **não** é a base da tese e muda os números. Tamanhos, períodos e SHA-256 estão em [`dados/README.md`](dados/README.md).

## Definições canônicas

Definidas uma única vez em [`comum/canonico.py`](comum/canonico.py).

| Item | Definição |
|---|---|
| Treino e teste | fronteira em `2025-07-01`; o 1.º evento do teste é de 2025-07-10 |
| OI deflacionado | `sum_open_interest_value / close` (contratos, não dólares) |
| Ocorrência de queda | `D_t = 1{queda_t · V_t > 0}`, com `queda_t = max(−Δlog OI_defl_t, 0)` (só a queda, nunca o módulo) |
| Intensidade | `ι_t = log(queda_t · V_t)`, só nas velas com `D_t = 1` |
| *Funding* | a taxa entra na vela da liquidação (0 h, 8 h e 16 h UTC) |
| *Funding* padronizado | `z_t = (fr_t − μ_t)/σ_t`, com μ_t e σ_t em janela móvel **causal** de 30 dias (720 h) que termina em t−1 |

Convenções: limiar de exaustão do *funding* `|z| ≥ 2`; os diagnósticos usam alinhamento contemporâneo (t); o passo preditivo usa informação só até t−1.

## Como citar

Use os dados de [`CITATION.cff`](CITATION.cff). No GitHub, o botão "Cite this repository" gera a referência em BibTeX e APA.

## Licença

O código está sob a licença MIT. O conteúdo (texto, figuras e dados) está sob CC BY-NC-SA 4.0, porque as bases BTCUSDT contêm dados do [Binance Vision](https://data.binance.vision), fornecidos sob essa licença; só para uso não comercial. Ver [`LICENSE`](LICENSE) e [`LICENSE-CONTEUDO`](LICENSE-CONTEUDO). Este projeto não tem ligação com a Binance.

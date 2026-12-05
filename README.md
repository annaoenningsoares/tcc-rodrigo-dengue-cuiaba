# Previsão de casos semanais de dengue em Cuiabá–MT: modelo SIR sazonal, floresta aleatória e referências ingênuas

Material de reprodução do Trabalho de Conclusão de Curso de Rodrigo Rizzo dos Santos Galvão
(Licenciatura em Matemática, UFMT, 2026), orientado pela Profa. Dra. Anna Lígia Oenning Soares.

## Conteúdo

| Pasta | O que tem |
|---|---|
| `codigo/` | Scripts em Python (numerados na ordem em que foram executados), a base processada e as tabelas de resultados (`.csv`) |
| `codigo/base_completa.csv` | **Base processada usada no trabalho**: 661 semanas (SE 1/2014 a SE 34/2026), casos, temperatura e umidade semanais do InfoDengue (versão de 2/9/2026) e precipitação semanal da estação A901 do INMET |
| `codigo/dengue_cuiaba_semanal_corrigido.csv` | Série semanal da fase 1 (casos, população e clima do InfoDengue), entrada do ajuste do SIR (scripts 04 e 55) |
| `codigo/dados_novos/` | Versão de 23/10/2026 do InfoDengue, usada só na análise de sensibilidade (script 45) e na demonstração operacional (scripts 43 e 44) |
| `protocolos/` | Protocolos das análises posteriores à abertura do conjunto de teste, registrados **antes** da execução (ver a seção Protocolos) |
| `resumos/` | Saída em texto de cada etapa, com os números citados no TCC |
| `figuras/` | Figuras 1 a 3 do TCC |

## Fontes dos dados

- Casos de dengue: InfoDengue (Cuiabá, código IBGE 5103403), versão de 2/9/2026; coluna-alvo `casos_est`.
- Temperatura média e umidade relativa média: InfoDengue, já agregadas por semana epidemiológica.
- Precipitação: INMET, estação automática A901 (Cuiabá), arquivos históricos anuais com medições horárias, de 1/1/2013 a 31/8/2026. Chuva diária = soma das horas (dias com menos de 20 horas medidas descartados); chuva semanal = soma dos dias da semana epidemiológica (semanas com menos de 4 dias medidos descartadas).

As quatro últimas semanas (SE 31 a 34/2026) são descartadas nas análises, por atraso de notificação.

## Scripts e seções do TCC

| Script | Etapa | Seção do TCC |
|---|---|---|
| `colab_fase1_celula_unica.py`, `01_base_dados.py` | montagem da base semanal (InfoDengue) | 2.1 |
| `02_corrigir_clima.py` | marca as semanas sem medição de temperatura e umidade (InfoDengue) | 2.2 |
| `colab_fase3b_inmet.py`, `03b_chuva.py` | precipitação do INMET (horária → diária → semanal); correlações cruzadas com a chuva e tamanho efetivo da amostra (Bartlett) | 2.1, 2.2, 3.1 |
| `03_exploratoria.py` | análise exploratória, picos, correlações cruzadas de temperatura e umidade | 2.2, 3.1 |
| `04_sir_sazonal.py` | ajuste do SIR sazonal (seis partidas), Tabela 1, Figura 2, sensibilidade a 1/γ | 2.3, 3.2 |
| `08` a `10`, `13` a `16` | análises de apoio do SIR (figuras da solução, digitalização da Figura 2B de Siraj et al., escala do objetivo, projeções longas) | 2.3, 3.2 |
| `55_numeros_sir.py` | números derivados do SIR: trajetória de S(t)/N, balanço de nascimentos e infecções, R_e no vale, no pico e na média | 2.3, 3.2 |
| `05_floresta.py` | referências ingênuas e florestas aleatórias na validação (2022–2023) | 2.4, 2.5 |
| `07_avaliacao_final.py` | **avaliação final no conjunto de teste (16/9/2026)**: persistência, sazonal-ingênuo, SIR e floresta original (Tabela 2) | 3.3 |
| `17` a `25`, `27`, `28` | análises exploratórias nas sete dobras de origem móvel: retransformação, alvo em diferença, alvo âncora (19, 21), anos anteriores (20, 23), estabilidade do efeito do clima (22), tamanho da temporada (24), tabela das referências e florestas nas dobras (25), atributos climáticos de motivação biológica e definição da V1 (27), exemplo dos modelos (28) | 2.5, 2.6.1, 3.4.5 |
| `29_avaliacao_pos_teste.py` | avaliação complementar no teste: climatologia, original com clima, V1 (Tabela 2) | 3.3 |
| `30`, `31`, `32` | escala do alvo, XGBoost, calibração aninhada de hiperparâmetros | 2.6.1, 3.4.5 |
| `33_combinacao.py` | combinação V1 + persistência nas dobras | 2.6.1, 3.4.3 |
| `34_risco_limiar.py` | risco de ultrapassar o limiar nas dobras (Tabela 4, cruzamentos) | 2.6.2, 3.4.4 |
| `35_pos_teste_comb_risco.py` | combinação e risco no teste (Tabelas 2 e 4) | 3.3, 3.4.3, 3.4.4 |
| `36_sir_dobras.py` | SIR nas sete dobras | 3.3, 3.4.5 |
| `37_importancia_grupos.py` | importância por grupo de atributos (Figura 3) | 2.6.1, 3.4.2 |
| `38_v1_clima.py` | V1 com clima (desenho 2×2) nas dobras | 3.3, 3.4.1 |
| `40_pos_teste_v1_clima.py` | V1 com clima no teste (Tabela 2) | 3.3 |
| `41`, `42` | retirada do seno e cosseno; atributos de taxa de crescimento | 2.6.1, 3.4.5 |
| `43`, `44` | demonstração de uso operacional (não é avaliação; não entra no TCC) | — |
| `45_sensibilidade_revisao.py` | sensibilidade à revisão dos dados (versão de 23/10/2026) | 4 |
| `49_figuras_tcc.py` | Figuras 1 e 3 do TCC (a Figura 2 é a `fig-sir-ajuste.pdf` do script 04) | 3.1, 3.4.2 |
| `51_variancia_climatologia.py` | variância da série explicada pela climatologia semanal | 3.1, 5 |
| `54_tabela_dobras.py` | Tabela 3: desempenho nas sete dobras (RMSE, RMSE/P, vitórias sobre a persistência) | 3.3 |
| `12`, `39` | exportação da base para planilha e números de documentos de apoio | — |

A numeração tem lacunas (06, 11, 26, 46 a 48, 50, 52, 53): esses scripts eram análises preliminares
que não fazem parte do TCC ou ferramentas de edição do texto, e não foram incluídos. A avaliação final
de 16/9/2026 (`07_avaliacao_final.py` e `resumos/resumo-fase7.txt`) avaliou também dois modelos híbridos
que depois foram retirados do escopo do TCC; o script e o resumo foram mantidos sem alteração, por
serem o registro da única abertura confirmatória do conjunto de teste.

Na Tabela 2 do TCC, a coluna RMSE/P é a razão entre os RMSE da própria tabela. A fração de 26,6% das
janelas de oito semanas com chuva imputada (Seção 4) é impressa pelo script 27, que não a grava em
arquivo.

## Protocolos

O conjunto de teste (2024 à SE 30/2026) foi aberto uma única vez, em 16/9/2026 (script 07). As
análises feitas depois dessa data são exploratórias e se dividem em dois grupos:

- **Scripts 29 a 45** (21 a 24/10/2026): cada experimento tem um protocolo na pasta `protocolos/`,
  registrado antes da execução (os scripts 39, 43 e 44 não são experimentos e não têm protocolo), com os modelos, as configurações, a conferência com resultados anteriores e a
  regra de leitura. Os usos complementares do conjunto de teste (scripts 29, 35, 40 e 45) estão todos
  nesse grupo.
- **Scripts 17 a 28** (antes de 21/10/2026): não têm protocolo em documento separado. O desenho de
  cada análise está descrito no cabeçalho do próprio script (seção "PROTOCOLO" ou "DESENHO"), e
  nenhuma delas lê o conjunto de teste. Fazem parte desse grupo a avaliação por origem móvel
  (scripts 21, 22 e 25), o alvo âncora (19 e 21), os atributos climáticos de motivação biológica e a
  definição da V1 (27).

Os scripts 51, 54 e 55 não são experimentos: apenas recalculam ou organizam números de resultados já
registrados.

## Como executar

- Python 3 com pandas, NumPy, SciPy, scikit-learn, matplotlib e, para o script 31, xgboost.
  Versões no ambiente de execução em 5/12/2026: Python 3.13, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1,
  scikit-learn 1.9.1, matplotlib 3.11.2. Parte das análises foi executada antes com versões
  anteriores; diferenças de até 0,02 caso/semana no RMSE entre versões do scikit-learn foram
  registradas em `resumos/resumo-escalas.txt`.
- **Caminhos:** a maior parte dos scripts foi executada com todos os arquivos numa única pasta,
  `/mnt/user-data/outputs/`, e esse caminho está escrito no código. Para executar em outro computador,
  substitua esse caminho pelo da pasta `codigo/` (ou crie um atalho com esse nome). Os scripts 51, 54
  e 55 recebem a pasta como argumento, por exemplo `python 55_numeros_sir.py codigo`.
- Sementes aleatórias fixas: 42, 43, 44, 45 e 46 em todas as florestas. O ajuste do SIR é
  determinístico.
- Cada script grava um `resumo-*.txt` com os números da etapa e confere, quando aplicável, se reproduz os
  números de etapas anteriores. Os resumos dos scripts 51 e 54 (`resumo-variancia-climatologia.txt` e
  `resumo-tabela-dobras.txt`) são a saída de tela desses scripts.

## Uso de inteligência artificial

O código e os protocolos foram desenvolvidos com o assistente de IA Claude (Anthropic), sob supervisão
da orientadora, conforme a declaração do TCC.

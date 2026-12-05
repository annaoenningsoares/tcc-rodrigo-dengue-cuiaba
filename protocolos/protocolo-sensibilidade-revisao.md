# Protocolo — sensibilidade do teste à revisão dos dados do InfoDengue

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 24/10/2026, antes de qualquer execução. **Script previsto:** `45_sensibilidade_revisao.py`.

## 1. Situação
- A base de pesquisa usa a versão do InfoDengue de 2/9/2026. Na versão de 23/10/2026, várias semanas de 2026 foram revisadas para cima, em especial as SE 24 e 28 a 30, que fazem parte do teste (SE 29: 28 → 60; SE 30: 13 → 68).
- Pergunta: quanto os resultados do teste mudam se os valores observados (e os valores usados como ponto de partida das previsões) forem os consolidados?
- **Não é escolha nem ajuste de modelo.** O treino (2014–2023) não muda, então os modelos ajustados são idênticos; muda só o valor de referência de algumas semanas do teste. Ainda assim, é mais um uso do teste, complementar e não confirmatório.

## 2. Duas versões dos dados
- **A (como na avaliação):** `base_completa.csv`, versão de 2/9/2026.
- **B (revisada):** a mesma base, com as colunas do InfoDengue das semanas de 2026 até a SE 34 substituídas pela versão de 23/10/2026 (`dados_novos/infodengue_2026_versao20261023.csv`). As semanas posteriores à SE 34 **não** são acrescentadas, para manter o mesmo período de teste.
- Nas duas, aplica-se a mesma convenção: descartam-se as 4 últimas semanas (SE 31–34) e o teste vai de 2024 até a SE 30/2026.
- **Mesmas semanas avaliadas nas duas versões:** a máscara de semanas é calculada na versão A (a do script 29) e aplicada a ambas.

## 3. Modelos (configuração congelada, a da fase 7 e das avaliações complementares)
- **Referências:** persistência, sazonal-ingênuo, climatologia.
- **SIR sazonal:** ajuste em 2014–2023, como no script 07. Sua projeção não depende dos dados do teste; muda só o valor observado.
- **Florestas (sementes 42–46, previsão = média das sementes):** atual, atual com clima, V1, V1 com clima (como no script 40) e V1 + persistência (0,5 · V1 + 0,5 · y_t).
- **Risco de limiar** (L = 46 casos/semana): persistência, floresta de classificação com os atributos da atual e com os de V1, e combinação 0,5 · V1 + 0,5 · persistência, como no script 35.

## 4. Conferência
- Na versão A, devem ser reproduzidos na segunda casa decimal:
  - RMSE da persistência (21,39 e 50,66), do sazonal-ingênuo (74,18 e 74,90), da climatologia (53,05 e 53,63) e do SIR (62,90 e 63,48);
  - RMSE da floresta atual (29,10 e 44,37), da atual com clima (31,53 e 44,43), de V1 (27,15 e 41,70), de V1 com clima (29,77 e 43,43) e de V1 + persistência (21,97 e 43,62);
  - Brier de V1 no risco (0,062 e 0,117).
- Se algum não reproduzir, a execução para.

## 5. O que se relata
- RMSE e MAE no teste inteiro e por ano, nas duas versões, e a diferença.
- Para cada comparação usada no TCC, se o resultado no teste inteiro **muda de lado** entre A e B. As comparações são:
  - persistência × cada floresta;
  - V1 × atual;
  - clima × sem clima;
  - V1 + persistência × persistência;
  - climatologia × SIR.
- Brier e métricas de alarme do risco de limiar nas duas versões.
- Leitura descritiva. A versão A continua sendo a avaliação registrada; a versão B é apresentada ao lado, como análise de sensibilidade. Nenhum modelo é alterado.

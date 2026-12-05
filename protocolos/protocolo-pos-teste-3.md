# Protocolo — V1 com clima no período de teste

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 23/10/2026, antes de qualquer execução. **Script previsto:** `40_pos_teste_v1_clima.py`.

## 1. Situação e ressalvas fixadas antes de rodar
- Pedido da orientadora (23/10/2026): completar o quadro 2×2 das cinco florestas do TCC também no teste.
- É o **quarto uso** do período de teste:
  - fase 7, em 16/9;
  - avaliação dos nove modelos, em 21/10;
  - combinação e risco, em 21/10;
  - esta.
- **Avaliação complementar, não confirmatória.** V1 com clima foi definida depois de se conhecer o desempenho, no teste, da floresta atual, da atual com clima e de V1. Nada será alterado no modelo depois de ver o resultado.

## 2. Configuração (a mesma dos scripts 29 e 35)
- Descartam-se as 4 últimas semanas; treino 2014–2023; teste de 2024 até a SE 30 de 2026; h = 1 e h = 4.
- V1 com clima: `casos_lag1`–`casos_lag4`, `sin52`, `cos52` e as 6 defasagens climáticas da atual com clima (clima interpolado), exatamente como no script 38. Linhas de treino: as da atual com clima.
- Floresta: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46; previsão = média das sementes (convenção da fase 7).
- Mesmas semanas avaliadas do script 29. Recortes: teste inteiro e cada ano de origem.

## 3. Conferência
- Os seguintes valores devem reproduzir o script 29 na segunda casa decimal (RMSE, h=1 e h=4); caso contrário, a execução para:
  - persistência: 21,39 e 50,66;
  - floresta atual: 29,10 e 44,37;
  - atual com clima: 31,53 e 44,43;
  - V1: 27,15 e 41,70.

## 4. Métricas e leitura
- RMSE e MAE, no teste inteiro e por ano.
- Comparações:
  - V1 com clima × V1 (efeito do clima, 4 defasagens);
  - V1 com clima × atual com clima (4 vs 8 defasagens, com clima);
  - V1 com clima × persistência.
- Os três anos do teste são lidos **ao lado** das sete dobras, sem misturar. Um modelo só é chamado de **melhor** se for melhor de forma consistente nas dobras e no teste; se discordarem, "sem evidência consistente".
- Resultado exploratório; não entra em documento sem decisão da orientadora.

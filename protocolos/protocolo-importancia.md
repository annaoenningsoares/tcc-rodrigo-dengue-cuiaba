# Protocolo — importância dos atributos por grupo, nas sete dobras

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 22/10/2026, antes de qualquer execução. **Script previsto:** `37_importancia_grupos.py`.

## 1. Pergunta e situação
- Quais grupos de atributos cada floresta usa de fato para prever? A ordem é estável entre os anos?
- Hoje só existe a importância da floresta original numa janela, atributo por atributo. Com defasagens muito correlacionadas, a permutação individual divide o crédito de forma arbitrária. Por isso a medida principal é por grupo.
- O conjunto de teste (2024+) **não é usado**. Análise exploratória e descritiva: não escolhe nem altera modelo algum.

## 2. Modelos (configuração congelada)
- Florestas de regressão, escala log, 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46:
  - original (10 atributos);
  - original com clima (16);
  - V1 (6);
  - V2 (16);
  - V3 (16, clima em anomalia calculada só com os anos de treino da dobra).
- As mesmas linhas de treino e semanas avaliadas dos scripts 25 e 27.
- Florestas de classificação do risco de limiar (P75 do treino), com os atributos da original e de V1, como no script 34.

## 3. Grupos
- **Casos recentes:** `casos_lag1`–`casos_lag4`.
- **Casos antigos:** `casos_lag5`–`casos_lag8` (só original e original com clima).
- **Sazonalidade:** `sin52`, `cos52`.
- **Clima:** todos os atributos climáticos do modelo (original com clima, V2, V3).

## 4. Medida
- Para cada dobra (2017–2023), semente e grupo:
  - as colunas do grupo são embaralhadas juntas (mesma permutação de linhas) nas semanas avaliadas;
  - mede-se o aumento relativo do RMSE em casos por semana: RMSE_perm / RMSE_base − 1, em %;
  - 20 repetições; gerador com semente fixa por modelo, dobra e semente.
- Média nas 5 sementes; relatam-se a **mediana nas 7 dobras e a faixa (mínimo–máximo)**.
- Para o risco de limiar, aumento **absoluto** do escore de Brier, porque em anos sem evento o Brier de base é quase zero e a razão explode.
- **Descritivo:** os três atributos individuais mais importantes de cada modelo, pela mesma medida aplicada a um atributo de cada vez, mediana nas dobras.
- **Conferência:**
  - o RMSE de base (média das sementes) deve reproduzir `tabela_escalas.csv` para a original e V1 (tolerância 0,01);
  - deve reproduzir `tabela_rmse_dobras.csv` e `tabela_clima_biologico.csv` para a original com clima, V2 e V3. A tolerância é de 0,05, porque essas tabelas foram geradas com outra versão do scikit-learn, e a diferença conhecida é ≤ 0,02.
  - Se falhar, a execução para.

## 5. Leitura
- Puramente descritiva; nenhuma decisão de modelo depende dela.
- A ordem dos grupos é chamada de **estável** se o mesmo grupo for o mais importante em pelo menos 6 das 7 dobras.
- Importância baixa de um grupo significa que, **dados os demais atributos**, ele não traz informação nova para a previsão — não que a variável não tenha papel na transmissão.
- Resultado exploratório; não entra em documento sem decisão da orientadora.

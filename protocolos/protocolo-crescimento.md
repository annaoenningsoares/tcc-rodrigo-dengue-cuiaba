# Protocolo — atributos de crescimento ("derivadas") em V1, nas sete dobras

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 24/10/2026, antes de qualquer execução. **Script previsto:** `42_crescimento.py`.

## 1. Pergunta e motivação
- Dar à floresta, de forma explícita, a taxa de crescimento da curva e a sua aceleração ajuda a prever, em especial nas viradas?
- **Motivação:**
  - uma árvore só faz cortes paralelos aos eixos, e "a semana atual é maior que a anterior" é um corte diagonal no espaço das defasagens;
  - em escala log, a diferença semanal é a taxa de crescimento r, ligada ao número reprodutivo efetivo (R_e ≈ e^{rT}).
- **Previsão registrada antes de rodar:** ganho pequeno ou nulo no RMSE; se houver ganho, mais provável em h=4 e na antecipação de cruzamentos do limiar.
- O conjunto de teste (2024+) **não é usado**. Resultado exploratório.

## 2. Modelos (configuração congelada)
- Base: V1 (`casos_lag1`–`casos_lag4` em log(1+y), com `casos_lag1` = y_t; `sin52`, `cos52`).
- **V1 + crescimento (8 atributos):** V1 mais
  - `cresc1` = casos_lag1 − casos_lag2 (taxa semanal, em log);
  - `tend3` = (casos_lag1 − casos_lag4)/3 (tendência média de três semanas).
- **V1 + crescimento + aceleração (9):** os 8 mais `acel` = (casos_lag1 − casos_lag2) − (casos_lag2 − casos_lag3).
- Floresta: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46; RMSE = média do RMSE das sementes.
- Linhas de treino e semanas avaliadas: as de V1 nos scripts 27, 30 e 33. As três florestas são reajustadas no mesmo script.

## 3. Risco de limiar
- Florestas de classificação com os mesmos três conjuntos de atributos, como no script 34: L = P75 dos anos de treino de cada dobra; escore de Brier; alarme se p ≥ 0,5; cruzamentos antecipados somados nas sete dobras.

## 4. Conferência
- V1 de regressão deve reproduzir `tabela_escalas.csv` (tolerância 0,01).
- A floresta de classificação com os atributos de V1 deve reproduzir o Brier de `tabela_risco.csv` (tolerância 0,001).
- Se falhar, a execução para.

## 5. Comparações e leitura
- **Regressão:** V1 + crescimento × V1; V1 + crescimento + aceleração × V1; V1 + crescimento + aceleração × V1 + crescimento.
- **Risco:** Brier das versões novas × V1, e cruzamentos antecipados.
- Para cada comparação: vitórias em 7, ganho mediano, Wilcoxon.
- **Importância por grupo** das duas versões novas (casos recentes, sazonalidade, crescimento), pelo método do script 37.
- "Melhor" só com vitória nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente", com a direção relatada.
- Resultado exploratório; não entra em documento sem decisão da orientadora.

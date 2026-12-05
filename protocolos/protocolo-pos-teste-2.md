# Protocolo — combinação e risco de limiar no período de teste

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `35_pos_teste_comb_risco.py`.

## 1. Situação e ressalvas fixadas antes de rodar
- É o **terceiro uso** do período de teste (fase 7, em 16/9; avaliação complementar, em 21/10). Esta avaliação é **complementar e não confirmatória**; não substitui a fase 7.
- A combinação foi definida **depois** de se conhecer o desempenho, no teste, da floresta e da persistência. Parte do resultado é, portanto, previsível a partir do que já se sabe; isso será dito na leitura.
- O resultado entra no TCC, se entrar, na análise de robustez, rotulado como exploratório.

## 2. Configuração congelada (a mesma do script 29)
- Descartam-se as 4 últimas semanas (atraso de notificação). Treino: semanas de 2014–2023 com atributos e alvo, como na fase 7. Teste: 2024 até a SE 30 de 2026. Horizontes h = 1 e h = 4.
- Florestas: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46; previsão = média das 5 sementes (convenção da fase 7). Atributos da floresta atual (10) e de V1 (6), como nos scripts 05 e 27.
- Mesmas semanas para todos os modelos. Recortes: teste inteiro e cada ano (ano da semana de origem).

## 3. Parte A — combinação floresta + persistência
- **Modelos:** persistência; floresta atual; V1; combinação 0,5 · floresta atual + 0,5 · persistência; combinação 0,5 · V1 + 0,5 · persistência (combinação feita sobre a previsão média das sementes).
- **Métrica:** RMSE (e MAE). Pesos 0,25 e 0,75 relatados só como sensibilidade.
- **Conferência:** persistência (21,39 e 50,66), floresta atual (29,10 e 44,37) e V1 (27,15 e 41,70) devem reproduzir o script 29 na segunda casa decimal; se não reproduzirem, a execução para.

## 4. Parte B — risco de passar do limiar
- **Evento:** y(t+h) > L, com L = percentil 75 dos casos semanais em 2014–2023 (anos de treino).
- **Modelos:** persistência (1 se y(t) > L), frequência histórica da semana do ano (2014–2023), floresta de classificação com os atributos atuais, com os de V1, e combinação 0,5 · floresta V1 + 0,5 · persistência — como no script 34.
- **Métrica principal:** escore de Brier. **Secundárias** (alarme se p ≥ 0,5): eventos detectados, alarmes falsos e cruzamentos antecipados (y(t) ≤ L e y(t+h) > L).

## 5. Regra de leitura (a mesma da avaliação complementar)
- O teste é uma janela; cada ano é lido como mais uma janela, **ao lado** das sete dobras, sem misturar.
- Um modelo só é chamado de **melhor** se for melhor de forma consistente **nas dobras e no teste**; se dobras e teste discordarem, "não há evidência consistente".
- Anos sem nenhuma semana acima do limiar, se houver, são relatados como tais (neles a persistência pode ter Brier 0).

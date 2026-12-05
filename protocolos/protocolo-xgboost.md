# Protocolo — gradient boosting (XGBoost) contra a floresta

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `31_xgboost.py`.

## Pergunta
Trocar a floresta aleatória por gradient boosting (XGBoost), com os mesmos atributos e o mesmo alvo, melhora a previsão?

## Modelos (lista fechada)
- **XGBoost-atual:** os 10 atributos da floresta atual (8 defasagens, sin52, cos52).
- **XGBoost-V1:** os 6 atributos de V1 (4 defasagens, sin52, cos52).
- Alvo log(1+y), volta e^p − 1, como nas florestas (a escala log foi mantida pelo experimento das escalas).

## Configuração congelada (padrão da biblioteca, escrita explicitamente, sem calibração)
`xgboost.XGBRegressor` 3.4.1 com `n_estimators=100`, `max_depth=6`, `learning_rate=0.3`, `subsample=1`, `colsample_bytree=1`, `min_child_weight=1`, `reg_lambda=1`, `objective="reg:squarederror"`, `tree_method="hist"`; sementes 42–46. Com subamostragem desligada o algoritmo é determinístico, e as cinco sementes devem dar o mesmo resultado; isso será conferido e relatado. Previsões negativas viram 0.

## Janelas e comparação
- Sete dobras de origem móvel (2017–2023) e, como informação secundária, a janela de validação (2014–2021 → 2022–2023), com as mesmas linhas de treino e semanas avaliadas dos scripts 25, 27 e 30.
- Referência: a floresta correspondente (atual ou V1) na escala log, calculada no ambiente atual (`tabela_escalas.csv`), e a persistência.
- **O conjunto de teste (2024+) não é usado.**

## Regra de leitura
- XGBoost é comparado com a floresta de mesmos atributos, dobra a dobra: vitórias em 7, ganho mediano no RMSE, teste de Wilcoxon; também o MAE.
- XGBoost só será chamado de **melhor** que a floresta se vencer nas sete dobras em um horizonte sem perder (ganho mediano negativo) no outro; caso contrário, "sem evidência de melhora".
- Também se relata quantas vezes vence a persistência, e se alguma previsão ultrapassa o maior alvo do treino (o "teto" da floresta).
- A janela de validação, sozinha, não decide nada.

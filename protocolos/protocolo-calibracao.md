# Protocolo — calibração de hiperparâmetros por validação aninhada

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `32_calibracao_aninhada.py`.

## Perguntas
1. Calibrar os hiperparâmetros melhora a floresta aleatória?
2. Calibrar melhora o XGBoost?
3. O XGBoost calibrado supera a floresta calibrada?

## Modelos
Floresta aleatória e XGBoost, ambos com os 6 atributos de V1 (4 defasagens, sin52, cos52) e alvo log(1+y), volta e^p − 1.

## Validação aninhada
- **Dobras externas:** 2019, 2020, 2021, 2022 e 2023 (cinco). Para cada ano externo Y, o treino é tudo antes de Y.
- **Dobras internas:** dentro do passado de Y, os três anos imediatamente anteriores (Y−3, Y−2, Y−1). Para cada ano interno Z, treina-se em tudo antes de Z e avalia-se em Z.
- **Critério de escolha:** a média, nos três anos internos, de log(RMSE). O logaritmo dá peso igual a anos de muitos e de poucos casos.
- **Busca:** a mesma lista de 41 combinações para todas as dobras: a configuração atual (sem calibração) mais 40 sorteadas, uma única vez, com semente 2026, das grades abaixo. Na busca interna usa-se só a semente 42.
- **Avaliação externa:** com a combinação escolhida, treina-se em todos os anos anteriores a Y, com as sementes 42–46, e avalia-se em Y (média do RMSE das 5 sementes). O ano Y nunca participa da escolha.

## Grades
- **Floresta** (500 árvores fixas): `max_features` ∈ {0,33; 0,5; 0,67; 1,0}; `min_samples_leaf` ∈ {1, 2, 3, 5, 8, 12}; `max_depth` ∈ {sem limite, 4, 6, 8, 12}; `max_samples` ∈ {0,5; 0,7; 0,9; todas}. Configuração atual: `max_features='sqrt'`, `min_samples_leaf=2`, sem limite, todas.
- **XGBoost:** `n_estimators` ∈ {100, 200, 400, 800}; `learning_rate` ∈ {0,01; 0,03; 0,05; 0,1; 0,3}; `max_depth` ∈ {2, 3, 4, 6}; `min_child_weight` ∈ {1, 3, 5, 10}; `subsample` ∈ {0,6; 0,8; 1,0}; `colsample_bytree` ∈ {0,6; 0,8; 1,0}; `reg_lambda` ∈ {1, 5, 10}. Configuração atual: a padrão do script 31.

## Comparações e regra de leitura
- Nas cinco dobras externas: floresta calibrada contra floresta sem calibração; XGBoost calibrado contra XGBoost sem calibração; XGBoost calibrado contra floresta calibrada; cada um contra a persistência. As versões sem calibração vêm dos scripts 30 e 31 (ambiente atual).
- Relatam-se vitórias em 5, ganho mediano no RMSE, MAE e os hiperparâmetros escolhidos em cada dobra.
- Com cinco dobras, o menor valor p possível (todas as vitórias para o mesmo lado) é 0,0625. Um modelo só será chamado de **melhor** se vencer nas 5 dobras em um horizonte sem perder (ganho mediano negativo) no outro; caso contrário, "sem evidência consistente".
- **O conjunto de teste (2024+) não é usado.**

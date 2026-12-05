# Protocolo — combinação da floresta com a persistência

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `33_combinacao.py`.

## Pergunta
A média simples entre a previsão da floresta e a da persistência erra menos que cada uma delas sozinha?

## Modelo (fixado agora, sem calibração)
ŷ_comb(t+h) = 0,5 · ŷ_floresta(t+h) + 0,5 · y(t), em casos.
O peso 0,5 é fixado a priori e **não** será escolhido pelos resultados.
Florestas: floresta atual (10 atributos) e V1 (6 atributos), escala log, configuração de sempre (500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46). A combinação é feita semente a semente, e o RMSE de cada janela é a média das 5 sementes.

## Janelas
Sete dobras de origem móvel (2017–2023) e, como informação secundária, a janela de validação; mesmas linhas de treino e semanas dos scripts 25, 27 e 30. **O conjunto de teste não é usado.**

## Comparações e regra de leitura
- Combinação contra a persistência e contra a floresta de mesmos atributos, dobra a dobra: vitórias em 7, ganho mediano no RMSE, teste de Wilcoxon; também o MAE.
- A combinação só será chamada de **melhor** que um modelo se vencê-lo nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente".
- **Análise de sensibilidade (não decide nada):** os pesos 0,25 e 0,75 para a floresta serão relatados apenas para mostrar se o resultado depende do peso escolhido.
- Conferência: a floresta sozinha deve reproduzir os valores da escala log do script 30 (mesmo ambiente) na segunda casa decimal.

# Protocolo — escala do alvo da floresta

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `30_escalas_alvo.py`.

## Pergunta
Trocar a escala do alvo, hoje log(1+y) com volta por expm1, melhora a floresta?

## Modelos e escalas (lista fechada)
- **Modelos:** floresta atual (10 atributos) e V1 (6 atributos), com as definições dos scripts 05 e 27.
- **Quatro escalas:**
  1. **log** — alvo log(1+y), volta ŷ = e^p − 1 (a atual; serve de referência);
  2. **log corrigido** — mesmo modelo; na volta, (1+ŷ) = e^p · média(e^r), em que r são os resíduos *out-of-bag* em log do próprio treino (correção de Duan, como no script 17);
  3. **raiz** — alvo √y, volta ŷ = p², sem correção;
  4. **Poisson** — alvo y (casos), floresta com `criterion="poisson"`; a previsão já está em casos.

Nenhuma escala será acrescentada ou retirada depois de ver os resultados.

## Configuração congelada
- 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46; previsões negativas viram 0.
- Sete dobras de origem móvel (2017–2023), mesmas linhas de treino e mesmas semanas avaliadas dos scripts 25 e 27; também a janela de validação (treino 2014–2021, avaliação 2022–2023), como informação secundária.
- RMSE e MAE em casos; por dobra, média das 5 sementes (convenção das dobras).
- **O conjunto de teste (2024+) não é usado.**

## Conferência
A escala log precisa reproduzir os RMSE já reportados da floresta atual (script 25) e de V1 (script 27) em todas as janelas, na segunda casa decimal. Se não reproduzir, a execução para.

## Regra de leitura
- Cada escala é comparada com a escala log **do mesmo modelo**, dobra a dobra: número de vitórias em 7, ganho mediano e teste de Wilcoxon.
- Uma escala só será chamada de **melhor** se vencer a log nas sete dobras em pelo menos um horizonte sem perder no outro (só assim o teste chega a p < 0,05); caso contrário, "sem evidência de melhora".
- Também se relata a comparação com a persistência, para saber se alguma escala muda a conclusão principal.
- A janela de validação, sozinha, não decide nada.

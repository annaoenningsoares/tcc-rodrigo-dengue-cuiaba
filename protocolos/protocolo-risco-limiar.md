# Protocolo — previsão do risco de passar de um limiar de casos

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 21/10/2026, antes de qualquer execução. **Script previsto:** `34_risco_limiar.py`.

## 1. Pergunta
Em vez de prever o número de casos, os modelos preveem a **probabilidade** de a semana t+h ultrapassar um limiar alto de casos. A floresta é melhor que as referências nessa tarefa? Em especial, ela antecipa as semanas em que a curva **cruza** o limiar?

## 2. Evento e limiar
- **Evento:** y(t+h) > L, com y = casos estimados (`casos_est`).
- **Limiar L:** o percentil 75 dos casos semanais **nos anos de treino de cada janela** (recalculado em cada dobra, sem usar o ano avaliado). Em 2014–2023, esse percentil vale 46 casos por semana.
- **Por que não o nível de alerta do InfoDengue (coluna `nivel`):** ele não é um limiar de casos. Combina número reprodutivo e receptividade climática (há semanas com 134 casos no nível 1), e o nível 3 ocorre só 4 vezes. Um limiar de casos é transparente e reproduzível.
- **Por que não o percentil 90:** com ele, o evento ocorre em só 4 dos 10 anos, poucos para avaliar.

## 3. Modelos (lista fechada)
| Modelo | Probabilidade prevista para y(t+h) > L |
|---|---|
| Persistência | 1 se y(t) > L; 0 caso contrário |
| Frequência histórica | fração dos anos de treino em que a mesma semana do ano (a de t+h) passou de L |
| Floresta (atributos atuais) | `RandomForestClassifier` com os 10 atributos da floresta atual |
| Floresta (atributos de V1) | `RandomForestClassifier` com os 6 atributos de V1 |
| Combinação | 0,5 · floresta V1 + 0,5 · persistência |

- Florestas: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46; probabilidade = média das cinco sementes. Nenhuma calibração.
- Horizontes h = 1 e h = 4.
- Nenhum modelo será acrescentado ou retirado depois de ver os resultados.

## 4. Janelas
Sete dobras de origem móvel (2017–2023) e, como informação secundária, a janela de validação; mesmas linhas de treino e semanas avaliadas dos scripts 25, 27 e 30. **O conjunto de teste (2024+) não é usado.**

## 5. Métricas
- **Principal — escore de Brier** em cada dobra: média de (p − o)², com p a probabilidade prevista e o = 1 se o evento ocorreu, 0 se não. Vai de 0 (perfeito) a 1; menor é melhor. Para a persistência, que prevê só 0 ou 1, é a fração de semanas classificadas errado.
- **Secundárias**, somadas nas sete dobras (o evento é raro demais para avaliar dobra a dobra), com alarme quando p ≥ 0,5:
  - eventos detectados (sensibilidade) e alarmes falsos;
  - **cruzamentos antecipados:** semanas em que y(t) ≤ L e y(t+h) > L, isto é, a curva ainda está abaixo do limiar na origem e o ultrapassa no alvo. A persistência, por construção, não antecipa nenhum. É aqui que um modelo pode acrescentar valor.
- Anos sem nenhuma semana acima do limiar entram no Brier normalmente (todas as semanas são "não evento").

## 6. Regra de leitura
- Cada floresta e a combinação são comparadas, dobra a dobra no Brier, com a persistência e com a frequência histórica: vitórias em 7, ganho mediano, teste de Wilcoxon.
- Um modelo só será chamado de **melhor** que outro se vencê-lo nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente".
- As métricas secundárias são descritivas: mostram onde está a diferença, sem teste de significância.
- Como no restante dos experimentos posteriores à abertura do teste, o resultado entra no TCC como análise exploratória.

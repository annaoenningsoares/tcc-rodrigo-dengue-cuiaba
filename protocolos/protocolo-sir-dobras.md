# Protocolo — avaliação do SIR sazonal nas sete dobras de origem móvel

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 22/10/2026, antes de qualquer execução. **Script previsto:** `36_sir_dobras.py`.

## 1. Pergunta e situação
- O SIR sazonal só foi avaliado em duas janelas isoladas: validação 2022–2023 (fase 6) e teste (fase 7). Nelas, a ordem entre o SIR e o sazonal-ingênuo se inverteu. A floresta e as referências já têm a régua das sete dobras (2017–2023); o SIR não.
- Pergunta: nas mesmas sete dobras, o SIR sazonal supera a climatologia (referência do mesmo regime de informação) e as demais referências? Quanto ele fica atrás da floresta e da persistência?
- O conjunto de teste (2024+) **não é usado**. Como as dobras foram definidas depois da abertura do teste, o resultado é exploratório.

## 2. Modelo (congelado, o mesmo da fase 7)
- SIR com reposição populacional, β(t) = β₀[1 + β₁ cos(2π(t − φ)/52)], 1/γ = 4 semanas, μ = 1/(76,6 · 52,18), N = população média dos anos de treino da dobra.
- Parâmetros estimados: β₀, β₁, φ, S₀/N, I₀/N, por mínimos quadrados em escala log(1 + y), com os mesmos limites de busca e as mesmas 8 partidas da fase 7 (A–H). Fica a de menor SQR. Estimativas que encostarem no limite serão relatadas.
- Observação: as partidas G e H são os ótimos das fases 4 e 6, obtidos com dados até 2023 e 2021. São apenas pontos de partida; a função-objetivo de cada dobra usa só os anos de treino dela. Isso será dito na leitura.
- Previsão: integração para a frente a partir da primeira semana de 2014, sem nenhum reajuste dentro do ano avaliado; a previsão para a semana t + h é a incidência do modelo em t + h (projeção livre, a mesma da fase 7).

## 3. Janelas e semanas
- Sete dobras: para cada ano Y de 2017 a 2023, ajuste em 2014 até Y − 1 e avaliação nas semanas de origem de Y. Janela de validação 2022–2023 (ajuste em 2014–2021) como informação secundária.
- Mesmas semanas avaliadas dos scripts 33 e 34 (h = 1 e h = 4).
- **Conferência:**
  - a persistência deve reproduzir `tabela_rmse_dobras.csv` na segunda casa decimal;
  - o ajuste em 2014–2021 deve reproduzir o SQR da fase 6 (229,19), com tolerância de 0,05.
  - Se uma das duas falhar, a execução para.

## 4. Comparações e métricas
- RMSE e MAE por dobra.
- **Principal:** SIR × climatologia (mesmo regime de informação: as duas previsões dependem só da semana do ano).
- **Secundárias:** SIR × sazonal-ingênuo, SIR × persistência, SIR × floresta atual, SIR × V1 (valores das florestas de `tabela_escalas.csv`, escala log; média do RMSE por semente).
- Para cada comparação: vitórias em 7, ganho mediano de RMSE e teste de Wilcoxon.
- Descritivo: parâmetros, R₀ e SQR por dobra; pico projetado contra pico observado.

## 5. Regra de leitura
- O SIR só será chamado de **melhor** que uma referência se vencê-la nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente".
- A comparação com a floresta e a persistência é **descritiva**: mede o custo de não usar as observações recentes, não a qualidade do mecanismo.
- Resultado exploratório; não entra em documento sem decisão da orientadora.

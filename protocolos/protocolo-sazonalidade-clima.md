# Protocolo — sazonalidade × clima (segundo desenho 2×2) nas sete dobras

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 24/10/2026, antes de qualquer execução. **Script previsto:** `41_sazonalidade_clima.py`.

## 1. Pergunta e situação
- Hipótese a examinar: a informação preditiva do clima local é essencialmente **sazonal**; com o seno e o cosseno da semana do ano presentes, o clima nada acrescenta.
- Desenho (todas com as 4 semanas mais recentes de casos):

  |  | sem clima | com clima (6 defasagens) |
  |---|---|---|
  | com seno/cosseno | V1 | V1 com clima |
  | sem seno/cosseno | **Casos** (nova) | **Casos + clima** (nova) |

- **Previsão do resultado, escrita antes de rodar:**
  - sem seno e cosseno, o clima passa a ter importância alta e reduz o erro em relação a "Casos", sobretudo em h=4;
  - com seno e cosseno, o clima não ajuda (já observado).
  - Se isso ocorrer, sustenta a hipótese; se o clima ajudar também com seno e cosseno, ou não ajudar sem eles, a hipótese não se sustenta.
- O conjunto de teste (2024+) **não é usado**. Análise exploratória e explicativa: não seleciona modelo para o TCC.

## 2. Configuração (congelada)
- **Atributos:**
  - Casos: `casos_lag1`–`casos_lag4`;
  - Casos + clima: os mesmos mais `tempmed` 0 e 4, `umidmed` 2 e 5, `chuva_4s` 8 e 10 (clima interpolado, como nos scripts 25 e 38).
- Floresta: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46, alvo log(1+y); RMSE = média do RMSE das sementes.
- **As quatro células do quadro são reajustadas no mesmo script, com as mesmas linhas de treino** (as da floresta atual com clima, como no script 38) e as mesmas semanas avaliadas (scripts 25, 27, 33, 38).
- Sete dobras (2017–2023); janela 2022–2023 como secundária.

## 3. Conferência
- V1 com clima deve reproduzir `tabela_v1_clima.csv` (mesmo ambiente e mesmas linhas; tolerância 0,01).
- V1 reajustada nessas linhas é comparada com `tabela_escalas.csv` só como informação: as linhas de treino diferem minimamente. Se a diferença passar de 0,10, isso será relatado.
- Se a conferência de V1 com clima falhar, a execução para.

## 4. Comparações (vitórias em 7, ganho mediano de RMSE, Wilcoxon)
- Efeito do clima sem sazonalidade: Casos + clima × Casos.
- Efeito do clima com sazonalidade: V1 com clima × V1.
- Efeito da sazonalidade sem clima: V1 × Casos.
- Efeito da sazonalidade com clima: V1 com clima × Casos + clima.
- **Importância por grupo** (casos recentes, sazonalidade, clima) das duas florestas novas, pelo método do script 37.

## 5. Regra de leitura
- "Melhor" só com vitória nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente", com a direção relatada.
- Resultado exploratório; não entra em documento sem decisão da orientadora.

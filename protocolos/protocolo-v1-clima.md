# Protocolo — V1 com clima (desenho 2×2) nas sete dobras

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT
**Registrado em:** 23/10/2026, antes de qualquer execução. **Script previsto:** `38_v1_clima.py`.

## 1. Pergunta e situação
- A orientação decidiu (23/10/2026) que o TCC apresenta cinco florestas: atual, atual com clima, V1, V1 com clima e V1 + persistência. "V1 com clima" é definido como **V1 + as mesmas 6 defasagens climáticas da floresta atual com clima**, para formar um desenho 2×2:

  |  | sem clima | com clima |
  |---|---|---|
  | 8 defasagens | atual | atual com clima |
  | 4 defasagens | V1 | V1 com clima |

- Perguntas:
  - o clima ajuda quando há 4 defasagens (V1 com clima × V1)?
  - reduzir de 8 para 4 defasagens ajuda quando há clima (V1 com clima × atual com clima)?
- O conjunto de teste (2024+) **não é usado**: V1 com clima é avaliado só nas dobras. Resultado exploratório.

## 2. Modelo (configuração congelada)
- **Atributos de V1 com clima (12):**
  - `casos_lag1`–`casos_lag4` (log, `shift(k−1)`), `sin52`, `cos52`;
  - `tempmed` defasagens 0 e 4, `umidmed` defasagens 2 e 5, `chuva_4s` defasagens 8 e 10, com o clima interpolado como no script 25.
- Floresta: 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42–46, alvo log(1+y); RMSE = média do RMSE das sementes.
- **Linhas de treino:** as mesmas da floresta atual com clima (script 25), de modo que V1 com clima e atual com clima diferem só nas defasagens 5–8 de casos.
- **Semanas avaliadas:** as mesmas dos scripts 25, 27 e 33.
- A floresta atual com clima é reajustada no mesmo script, no ambiente atual, para a comparação pareada.

## 3. Janelas e conferência
- Sete dobras (2017–2023); janela de validação 2022–2023 como secundária.
- **Conferência:** a floresta atual com clima reajustada deve reproduzir `tabela_rmse_dobras.csv` com tolerância de 0,05 (versão diferente do scikit-learn; diferença conhecida ≤ 0,02). Se falhar, a execução para.
- V1 e floresta atual: valores de `tabela_escalas.csv` (mesmo ambiente; escala log).

## 4. Comparações
- **Principais:** V1 com clima × V1 (efeito do clima com 4 defasagens) e V1 com clima × atual com clima (efeito de reduzir as defasagens, com clima). Para cada uma: vitórias em 7, ganho mediano de RMSE e teste de Wilcoxon.
- **Descritivas:**
  - V1 com clima contra a persistência e contra a floresta atual;
  - o quadro 2×2 completo, com o RMSE mediano de cada célula nas dobras.
- **Importância por grupo** (casos recentes, sazonalidade, clima) de V1 com clima, pelo mesmo método do script 37 (colunas do grupo embaralhadas juntas, 20 repetições, aumento relativo do RMSE, mediana e faixa nas 7 dobras), para completar a tabela de importância dos cinco modelos.

## 5. Regra de leitura
- Um modelo só é **melhor** que outro se vencê-lo nas 7 dobras em um horizonte sem ganho mediano negativo no outro; caso contrário, "sem evidência consistente".
- Como V1 com clima não tem resultado no teste, ele não pode ser lido "nas dobras e no teste"; isso será dito no texto.

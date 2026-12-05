# Protocolo da avaliação complementar pós-teste

**TCC:** Modelagem dos casos de dengue em Cuiabá-MT (discente Rodrigo; orientadora Profa. Anna Lígia Oenning Soares)
**Registrado em:** 21/10/2026, **antes** de qualquer execução desta avaliação.
**Script previsto:** `29_avaliacao_pos_teste.py` (escrito depois deste protocolo, seguindo-o à risca).

---

## 1. Situação

- O conjunto de teste (2024 em diante) foi aberto **uma única vez**, em 16/9/2026, na fase 7. Lá foram avaliados: persistência, sazonal-ingênuo, SIR sazonal, floresta (a "floresta atual"), H1 e H4. **Esses resultados continuam sendo os resultados principais do TCC e não serão alterados.**
- Esta é uma **análise complementar pós-teste**. Os modelos novos foram concebidos depois da abertura do teste: a floresta âncora foi desenvolvida quando já se sabia que o pico de 2025 (268 casos) superou o teto de 228 da floresta, e V1 foi escolhida entre várias variantes. Por isso estes números **não têm valor confirmatório** e serão relatados com esse aviso.

## 2. Modelos (lista fechada)

Nove modelos. Nenhum será acrescentado ou retirado depois de ver os resultados.

| Modelo | Definição | Já avaliado no teste? |
|---|---|---|
| Persistência | ŷ(t+h) = y(t) | sim (fase 7) |
| Sazonal-ingênuo | ŷ(t+h) = y(t+h−52) | sim (fase 7) |
| Climatologia | média de log(1+y) da semana do ano em 2014–2023, devolvida por expm1 | não |
| Floresta atual | 8 defasagens + sin52 + cos52 (script 05/07) | sim (fase 7) |
| Floresta atual com clima | floresta atual + 6 climáticos (script 05) | não (definida na fase 5, antes da abertura) |
| Floresta âncora | 10 atributos da atual; alvo = log(1+y) − climatologia (scripts 19/21) | não (concebida depois) |
| V1 | 4 defasagens + sin52 + cos52 (script 27) | não (concebida depois) |
| V2 | V1 + 10 climáticos de motivação biológica (script 27) | não (concebida depois) |
| V3 | V2 com o clima em anomalia (script 27) | não (concebida depois) |

## 3. Configuração congelada

- **Dados:** `base_completa.csv`; descartam-se as 4 últimas semanas (atraso de notificação), como na fase 7.
- **Treino:** 2014–2023. As linhas de treino seguem a fase 7: semanas de 2014–2023 com atributos e alvo disponíveis. Como na fase 7, o alvo das últimas h semanas de 2023 está nas primeiras h semanas de 2024; isso é mantido para reproduzir a fase 7 e registrado como limitação.
- **Teste:** de 2024 até a última semana mantida (SE 30 de 2026); h = 1 e h = 4.
- **Florestas:** 500 árvores, `min_samples_leaf=2`, `max_features='sqrt'`, sementes 42 a 46; mesmas definições de atributos e alvo dos scripts indicados acima; V1, V2 e V3 treinam nas mesmas linhas da floresta atual (as que têm as 8 defasagens), como no script 27.
- **Climatologia, âncora e anomalias de V3:** médias por semana do ano calculadas **só com 2014–2023**.
- **Limiares de V2/V3** (chuva ≥ 10 mm; início das chuvas com 50 mm em 4 semanas a partir da SE 35): os mesmos do script 27.
- **Clima faltante:** a fase 7 não usou clima. Usa-se o procedimento da Seção 4.2 do projeto, já usado nas fases 5 e 27: interpolação linear sobre a série inteira até a última semana mantida. Será informado o número de semanas imputadas no teste. Limitação registrada: a interpolação usa a semana seguinte, que na previsão real ainda não existiria.
- **Mesmas semanas:** todos os nove modelos são avaliados exatamente nas mesmas semanas de teste.

## 4. Métricas e relato

- **Métrica principal:** RMSE da previsão média das 5 sementes (convenção da fase 7). Também: MAE e desvio-padrão do RMSE entre sementes.
- **Recortes:** teste inteiro e **cada ano separadamente** (2024, 2025, 2026 parcial).
- **Relatam-se os nove modelos**, não apenas o melhor.
- **Nenhum ajuste depois:** nenhum modelo, atributo, limiar ou recorte será modificado depois de ver os resultados.

## 5. Conferência de reprodução (antes de qualquer interpretação)

Persistência, sazonal-ingênuo e floresta atual precisam reproduzir a fase 7 (RMSE):

| Modelo | h = 1 | h = 4 |
|---|---|---|
| Persistência | 21,39 | 50,66 |
| Sazonal-ingênuo | 74,18 | 74,90 |
| Floresta atual | 29,10 | 44,37 |

Se algum valor diferir na segunda casa decimal, a execução para e a diferença é investigada e relatada antes de qualquer interpretação.

## 6. Regra de leitura (fixada agora)

1. O teste é **uma janela**; cada ano do teste é lido como mais uma janela, ao lado das sete dobras, **sem misturar** (por exemplo: "venceu a persistência em 5 de 7 dobras e em 2 de 3 anos do teste").
2. Um modelo só será chamado de **melhor** se for melhor de forma consistente **nas dobras e no teste**. Se dobras e teste discordarem, a conclusão será: "não há evidência consistente de superioridade".
3. Ao interpretar a âncora, registra-se que ela foi concebida conhecendo o pico de 2025; ao interpretar V1, que foi escolhida entre várias variantes.
4. No TCC, estes resultados entram em seção própria, "Análise complementar pós-teste", e não substituem os resultados da fase 7.

## 7. Saídas previstas

`29_avaliacao_pos_teste.py`, `tabela_pos_teste.csv` e um PDF com as tabelas (teste inteiro e por ano) e a leitura segundo a seção 6.

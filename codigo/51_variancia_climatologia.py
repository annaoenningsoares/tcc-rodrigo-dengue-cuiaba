"""
51_variancia_climatologia.py — fração da variância de log(1+casos) explicada pela
climatologia semanal (Seção 3.1 e Conclusão do TCC).

Climatologia: média de log(1+casos_est) de cada semana do ano (SE 1 a 53), calculada com
todos os anos da série. Variância explicada = 1 - soma dos quadrados dos desvios em relação
à climatologia / soma dos quadrados dos desvios em relação à média geral.

Série usada: SE 1/2014 a SE 30/2026 (657 semanas), sem as 4 semanas finais descartadas por
atraso de notificação. Com as 661 semanas (incluindo as descartadas), o valor seria 34,2%,
número que constava no texto antes da correção de 03/12/2026.

Nenhum modelo é ajustado aqui: é uma medida descritiva da série.

Uso: python 51_variancia_climatologia.py PASTA_COM_base_completa.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

b = pd.read_csv(Path(sys.argv[1]) / "base_completa.csv")
assert len(b) == 661, "base inesperada"


def variancia_explicada(d):
    """1 - SQ(desvios da climatologia) / SQ(desvios da média geral), em log(1+casos)."""
    y = np.log1p(d["casos_est"])
    clim = y.groupby(d["SE"] % 100).transform("mean")   # média de cada semana do ano
    return 1 - ((y - clim) ** 2).sum() / ((y - y.mean()) ** 2).sum()


usada = b[b["SE"] <= 202630]                 # sem as SE 31 a 34/2026
v = variancia_explicada(usada)
print(f"Semanas usadas: {len(usada)} (SE 1/2014 a SE 30/2026)")
print(f"Variância explicada pela climatologia: {100 * v:.1f}%   restante: {100 * (1 - v):.1f}%")
print(f"(com as 661 semanas, incluindo as descartadas: {100 * variancia_explicada(b):.1f}%)")

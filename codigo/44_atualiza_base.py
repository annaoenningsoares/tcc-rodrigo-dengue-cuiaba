# -*- coding: utf-8 -*-
"""
44_atualiza_base.py — cria uma base ATUALIZADA para uso operacional, sem tocar
na base de pesquisa (base_completa.csv, congelada desde a fase 7).

Entrada: dados_novos/infodengue_2026_versao20261023.csv (API do InfoDengue,
baixado pela orientadora em 24/10/2026; versão do modelo 2026-10-23).

  1. Para as semanas de 2026 presentes no arquivo novo, substitui as colunas do
     InfoDengue (casos, casos_est, clima do InfoDengue etc.); as colunas de chuva
     do INMET ficam como estavam (e vazias nas semanas novas: V1 não usa clima).
  2. Acrescenta as semanas novas (SE 202635 a 202641).
  3. Relata as revisões de casos_est entre a versão da base (2026-09-02) e a nova.
  4. Confere a demonstração anterior (demo/previsao_demo.csv, origem SE 202634)
     contra os valores agora disponíveis para as SE 35 a 38.

Saídas: dados_novos/base_atualizada_20261023.csv, dados_novos/revisoes_2026.csv,
        dados_novos/confere_demo_anterior.csv, dados_novos/resumo-atualizacao.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
BASE = Path("/mnt/user-data/outputs/base_completa.csv")
NOVO = RAIZ / "dados_novos" / "infodengue_2026_versao20261023.csv"
SAIDA = RAIZ / "dados_novos"


def main():
    b = pd.read_csv(BASE)
    n = pd.read_csv(NOVO).sort_values("SE").reset_index(drop=True)
    cols_id = [c for c in n.columns if c in b.columns]
    L = [f"ATUALIZAÇÃO DA BASE — arquivo novo: {len(n)} semanas, SE {n.SE.min()} a {n.SE.max()}, "
         f"versão do modelo {n.versao_modelo.unique().tolist()}; base anterior: versão "
         f"{b.versao_modelo.iloc[-1]}, até a SE {b.SE.max()}"]

    rev = b[["SE", "casos", "casos_est"]].merge(n[["SE", "casos", "casos_est"]], on="SE",
                                                suffixes=("_antes", "_agora"))
    rev["revisao"] = rev.casos_est_agora - rev.casos_est_antes
    rev.to_csv(SAIDA / "revisoes_2026.csv", index=False)
    mud = rev[rev.revisao != 0]
    L += ["", f"Semanas de 2026 com casos_est revisado: {len(mud)} de {len(rev)}"]
    for _, r in mud.iterrows():
        L.append(f"  SE {int(r.SE)}: {r.casos_est_antes:.0f} -> {r.casos_est_agora:.0f} ({r.revisao:+.0f})")

    a = b.copy().set_index("SE")
    nn = n.set_index("SE")
    comuns = a.index.intersection(nn.index)
    a.loc[comuns, cols_id[2:] if False else [c for c in cols_id if c != "SE"]] = \
        nn.loc[comuns, [c for c in cols_id if c != "SE"]].values
    novas = nn.index.difference(a.index)
    extra = nn.loc[novas, [c for c in cols_id if c != "SE"]].copy()
    a = pd.concat([a, extra]).sort_index()
    a["semana"] = (a.index % 100).astype(int)
    a = a.reset_index().rename(columns={"index": "SE"})
    a.to_csv(SAIDA / "base_atualizada_20261023.csv", index=False)
    L += ["", f"Base atualizada: {len(a)} semanas, até a SE {a.SE.max()}; semanas novas: "
          + ", ".join(str(s) for s in novas)]

    demo = Path(RAIZ / "demo" / "previsao_demo.csv")
    if demo.exists():
        d = pd.read_csv(demo)
        d = d[d.modelo.isin(["V1 + persistência", "V1", "Persistência"])].merge(
            n[["SE", "casos_est", "casos"]], left_on="SE_alvo", right_on="SE", how="left")
        d["dentro_80"] = (d.casos_est >= d.inf80) & (d.casos_est <= d.sup80)
        d.to_csv(SAIDA / "confere_demo_anterior.csv", index=False, float_format="%.2f")
        L += ["", "DEMONSTRAÇÃO ANTERIOR (origem SE 202634, base de 2/9) × VALOR ATUAL (versão 23/10)"]
        for _, r in d[d.modelo == "V1 + persistência"].iterrows():
            L.append(f"  SE {int(r.SE_alvo)}: previsto {r.previsao:.1f} [{r.inf80:.1f}; {r.sup80:.1f}]  "
                     f"atual {r.casos_est:.0f} (notificados {r.casos:.0f})  "
                     f"{'dentro' if r.dentro_80 else 'FORA'} do intervalo de 80%")
    txt = "\n".join(L)
    (SAIDA / "resumo-atualizacao.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
29_avaliacao_pos_teste.py — avaliação complementar PÓS-TESTE dos nove modelos.

Segue o protocolo `protocolo-avaliacao-pos-teste.md`, registrado em
21/10/2026 ANTES desta execução. Resumo:

  * o teste (2024+) já foi aberto uma vez, na fase 7 (16/9/2026); os
    resultados da fase 7 continuam sendo os principais e não mudam;
  * esta avaliação é COMPLEMENTAR e não confirmatória: âncora, V1, V2 e V3
    foram concebidos depois da abertura do teste;
  * lista fechada de nove modelos, configuração congelada (scripts 05, 07,
    19, 21, 27), mesmas semanas para todos, todos relatados;
  * métrica principal: RMSE da previsão média das 5 sementes (convenção da
    fase 7); também MAE e desvio-padrão do RMSE entre sementes;
  * recortes: teste inteiro e cada ano (ano da semana de ORIGEM, que é como
    a fase 7 define o conjunto de teste);
  * antes de interpretar: persistência, sazonal-ingênuo e floresta atual
    precisam reproduzir a fase 7 na segunda casa decimal.

Detalhes que reproduzem a fase 7: descartam-se as 4 últimas semanas (atraso
de notificação); treino = semanas de 2014–2023 com atributos e alvo (o alvo
das últimas h semanas de 2023 cai em 2024, como na fase 7).

Clima: a fase 7 não usou clima. Segue-se a Seção 4.2 do projeto (fases 5 e
27): interpolação linear sobre a série inteira até a última semana mantida.
Climatologia, âncora e anomalias de V3 usam SÓ 2014–2023.

Sementes 42 a 46. Saídas: tabela_pos_teste.csv, tab_pos_teste_*.tex,
resumo-pos-teste.txt.
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")                  # floresta atual e com clima
B = import_module("27_floresta_clima_biologico")  # V1, V2, V3

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
FIM_TREINO = 2023
SEMANAS_DESCARTADAS = 4
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
FASE7 = {("Persistência", 1): 21.39, ("Persistência", 4): 50.66,
         ("Sazonal-ingênuo", 1): 74.18, ("Sazonal-ingênuo", 4): 74.90,
         ("Floresta atual", 1): 29.10, ("Floresta atual", 4): 44.37}
MODELOS = ["Persistência", "Sazonal-ingênuo", "Climatologia", "Floresta atual",
           "Floresta atual com clima", "Floresta âncora", "V1", "V2", "V3"]
REFS = MODELOS[:3]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    L = ["AVALIAÇÃO COMPLEMENTAR PÓS-TESTE — protocolo de 21/10/2026", ""]

    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True).iloc[:-SEMANAS_DESCARTADAS].reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    i_tr = b["ano"] <= FIM_TREINO
    i_te = b["ano"] > FIM_TREINO
    idx = pd.Series(b.index, index=b.index)
    L += [f"Treino: {int(i_tr.sum())} semanas (2014–{FIM_TREINO})",
          f"Teste : {int(i_te.sum())} semanas, SE {b.loc[i_te, 'SE'].min()} a "
          f"SE {b.loc[i_te, 'SE'].max()}"]

    # ---- clima ---------------------------------------------------------------
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5 = b.copy()
    b5[cc] = b5[cc].interpolate(limit_direction="both")      # Seção 4.2
    XV, falt, desloc, med, _, cols = B.construir_atributos(b, ano_fim=int(b["ano"].max()))
    fte = falt.loc[i_te]
    L.append("Semanas imputadas no teste: " +
             ", ".join(f"{c} {int(fte[c].sum())}" for c in cols))
    L.append("Início das chuvas (semanas após a SE 35): " +
             ", ".join(f"{S}:{d}" for S, d in sorted(desloc.items())))

    # climatologia e anomalias: só 2014–2023
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
    XA = XV.copy()
    for c in B.CLIMA:
        tc = XV.loc[i_tr].groupby(b["semana"])[c].mean()
        XA[c] = XV[c] - b["semana"].map(tc).fillna(tc.loc[52])

    reg = []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clim_alvo = clim.shift(-h)
        sazonal = b["casos_est"].shift(52 - h)

        okV = (idx >= 7) & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        confs = [
            ("Floresta atual", Xs, y, None, list(Xs.columns), pd.Series(True, index=b.index)),
            ("Floresta atual com clima", Xc, y, None, list(Xc.columns), pd.Series(True, index=b.index)),
            ("Floresta âncora", Xs, y - clim_alvo, clim_alvo, list(Xs.columns), pd.Series(True, index=b.index)),
            ("V1", XV, y, None, B.CASOS + B.SAZ, okV),
            ("V2", XV, y, None, B.CASOS + B.SAZ + B.CLIMA, okV),
            ("V3", XA, y, None, B.CASOS + B.SAZ + B.CLIMA, okV),
        ]
        # mesmas semanas para todos os modelos
        te = i_te & obs.notna() & sazonal.notna() & clim_alvo.notna()
        for _, X, _, _, atr, _ in confs:
            te &= X[atr].notna().all(axis=1)
        yobs = obs[te].to_numpy()
        anos = b.loc[te, "ano"].to_numpy()

        prev, dp = {}, {}
        prev["Persistência"] = b.loc[te, "casos_est"].to_numpy()
        prev["Sazonal-ingênuo"] = sazonal[te].to_numpy()
        prev["Climatologia"] = np.expm1(clim_alvo[te].to_numpy())
        for nome, X, alvo, anc, atr, extra in confs:
            tr = i_tr & X[atr].notna().all(axis=1) & alvo.notna() & extra
            ps = []
            for s in SEMENTES:
                rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                           max_features="sqrt", random_state=s,
                                           n_jobs=-1)
                rf.fit(X.loc[tr, atr], alvo[tr])
                p = rf.predict(X.loc[te, atr])
                if anc is not None:
                    p = p + anc[te].to_numpy()
                ps.append(np.clip(np.expm1(p), 0, None))
            prev[nome] = np.mean(ps, axis=0)
            dp[nome] = float(np.std([rmse(yobs, q) for q in ps]))
            L.append(f"  h={h} {nome:26s} treino {int(tr.sum())} semanas")

        for m in MODELOS:
            for rec in ["teste"] + sorted(set(anos)):
                sel = np.ones(len(yobs), bool) if rec == "teste" else anos == rec
                reg.append({"h": h, "recorte": str(rec), "modelo": m,
                            "n": int(sel.sum()),
                            "RMSE": rmse(yobs[sel], prev[m][sel]),
                            "MAE": mae(yobs[sel], prev[m][sel]),
                            "RMSE_dp_sementes": dp.get(m, np.nan) if rec == "teste" else np.nan,
                            "pico_obs": float(yobs[sel].max())})

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_pos_teste.csv", index=False, float_format="%.4f")

    # ---- conferência de reprodução -------------------------------------------
    L += ["", "CONFERÊNCIA DE REPRODUÇÃO (fase 7, RMSE no teste inteiro)"]
    ok_rep = True
    for (m, h), v in FASE7.items():
        r = float(t[(t.h == h) & (t.recorte == "teste") & (t.modelo == m)].RMSE.iloc[0])
        bate = round(r, 2) == v
        ok_rep &= bate
        L.append(f"  {m:18s} h={h}: {r:6.2f}  (fase 7: {v:6.2f})  "
                 f"{'OK' if bate else 'DIFERENTE'}")
    L.append("  -> reprodução " + ("CONFIRMADA" if ok_rep else
             "FALHOU: não interpretar antes de investigar"))

    # ---- tabelas -------------------------------------------------------------
    for h in HORIZONTES:
        L += ["", f"h = {h}: RMSE (n semanas; pico observado)"]
        g = t[t.h == h].pivot(index="modelo", columns="recorte", values="RMSE").loc[MODELOS]
        ncol = t[(t.h == h) & (t.modelo == MODELOS[0])].set_index("recorte")
        L.append("  " + " " * 26 + "".join(f"{c:>12s}" for c in g.columns))
        L.append("  " + " " * 26 + "".join(
            f"{'n=' + str(int(ncol.loc[c, 'n'])) + ' p=' + str(int(ncol.loc[c, 'pico_obs'])):>12s}"
            for c in g.columns))
        for m in MODELOS:
            L.append(f"  {m:26s}" + "".join(f"{g.loc[m, c]:12.2f}" for c in g.columns))

    L += ["", "VITÓRIAS NOS ANOS DO TESTE (ao lado das 7 dobras, sem misturar)"]
    dob = pd.read_csv(SAIDA / "tabela_clima_biologico.csv")
    dob = dob[dob.janela != "2022–2023"].rename(columns={
        "Floresta sem clima": "Floresta atual", "Floresta com clima": "Floresta atual com clima"})
    for h in HORIZONTES:
        g = t[(t.h == h) & (t.recorte != "teste")].pivot(index="recorte", columns="modelo", values="RMSE")
        gt = t[(t.h == h) & (t.recorte == "teste")].set_index("modelo").RMSE
        d = dob[dob.h == h]
        for m in MODELOS[3:]:
            vp = int((g[m] < g["Persistência"]).sum())
            vr = int((g[m] < g[REFS].min(axis=1)).sum())
            dp_ = int((d[m] < d["Persistência"]).sum())
            dr = int((d[m] < d[REFS].min(axis=1)).sum())
            L.append(f"  h={h} {m:26s} vence persistência: dobras {dp_}/7, "
                     f"anos do teste {vp}/{len(g)}, teste inteiro "
                     f"{'sim' if gt[m] < gt['Persistência'] else 'não'} | "
                     f"vence melhor ref.: dobras {dr}/7, anos do teste {vr}/{len(g)}, "
                     f"teste inteiro {'sim' if gt[m] < gt[REFS].min() else 'não'}")

    # LaTeX: uma tabela por horizonte (teste inteiro e anos)
    for h in HORIZONTES:
        g = t[t.h == h].pivot(index="modelo", columns="recorte", values="RMSE").loc[MODELOS]
        cols = list(g.columns)
        R = []
        for k, m in enumerate(MODELOS):
            if k in (3,):
                R.append(r"\midrule")
            cel = [(r"\textbf{%s}" if g.loc[m, c] == g[c].min() else "%s") % br(g.loc[m, c])
                   for c in cols]
            R.append(f"{m} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_pos_teste_h{h}.tex").write_text("\n".join(R), encoding="utf-8")
        ncol = t[(t.h == h) & (t.modelo == MODELOS[0])].set_index("recorte")
        (SAIDA / f"tab_pos_teste_h{h}_n.tex").write_text(
            " & ".join([""] + [rf"{{\footnotesize {int(ncol.loc[c, 'n'])} sem.; pico {int(ncol.loc[c, 'pico_obs'])}}}"
                               for c in cols]) + r" \\", encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-pos-teste.txt").write_text(txt, encoding="utf-8")
    print(txt)
    tabela_vitorias()


def tabela_vitorias():
    """Vitórias de cada floresta nas 7 dobras e nos anos do teste, lado a lado."""
    t = pd.read_csv(SAIDA / "tabela_pos_teste.csv", dtype={"recorte": str})
    dob = pd.read_csv(SAIDA / "tabela_clima_biologico.csv")
    dob = dob[dob.janela != "2022–2023"].rename(columns={
        "Floresta sem clima": "Floresta atual",
        "Floresta com clima": "Floresta atual com clima"})
    R = []
    for base, rot in (("Persistência", "persistência"), ("Floresta atual", "floresta atual")):
        for m in MODELOS[3:]:
            if m == base:
                continue
            cel = []
            for h in HORIZONTES:
                g = t[(t.h == h) & (t.recorte != "teste")].pivot(
                    index="recorte", columns="modelo", values="RMSE")
                gt = t[(t.h == h) & (t.recorte == "teste")].set_index("modelo").RMSE
                d = dob[dob.h == h]
                cel += [f"{int((d[m] < d[base]).sum())} de 7",
                        f"{int((g[m] < g[base]).sum())} de {len(g)}",
                        "sim" if gt[m] < gt[base] else "não"]
            R.append(f"{m} & {rot} & " + " & ".join(cel) + r" \\")
        if base == "Persistência":
            R.append(r"\midrule")
    (SAIDA / "tab_pos_teste_vitorias.tex").write_text("\n".join(R), encoding="utf-8")


if __name__ == "__main__":
    main()

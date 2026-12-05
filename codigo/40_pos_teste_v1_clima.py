# -*- coding: utf-8 -*-
"""
40_pos_teste_v1_clima.py — V1 com clima no período de teste (quarto uso).

Segue `protocolo-pos-teste-3.md`, registrado em 23/10/2026 antes desta
execução. Avaliação COMPLEMENTAR, não confirmatória.

Configuração dos scripts 29 e 35: descartam-se as 4 últimas semanas; treino
2014–2023; teste 2024 até a SE 30/2026; h = 1 e 4; 500 árvores,
min_samples_leaf=2, max_features='sqrt', sementes 42–46, previsão = média das
sementes; mesmas semanas do script 29.

V1 com clima = casos_lag1–4 + sin52, cos52 + as 6 defasagens climáticas da
atual com clima (clima interpolado), treinada nas linhas da atual com clima
(como no script 38).

Saídas: tabela_pos_teste3.csv, tab_pt3_h1.tex, tab_pt3_h4.tex, resumo-pos-teste-3.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
FIM_TREINO, SEMANAS_DESCARTADAS = 2023, 4
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
CONFERE = {("Persistência", 1): 21.39, ("Persistência", 4): 50.66,
           ("Floresta atual", 1): 29.10, ("Floresta atual", 4): 44.37,
           ("Atual com clima", 1): 31.53, ("Atual com clima", 4): 44.43,
           ("V1", 1): 27.15, ("V1", 4): 41.70}
MODELOS = ["Persistência", "Floresta atual", "Atual com clima", "V1", "V1 com clima"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def media_reg(X, y, tr, te):
    ps = []
    for s in SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                   random_state=s, n_jobs=-1).fit(X[tr], y[tr])
        ps.append(np.clip(np.expm1(rf.predict(X[te])), 0, None))
    return np.mean(ps, axis=0)


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True).iloc[:-SEMANAS_DESCARTADAS].reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    i_tr = b["ano"] <= FIM_TREINO
    i_te = b["ano"] > FIM_TREINO
    idx = pd.Series(b.index, index=b.index)
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5 = b.copy()
    b5[cc] = b5[cc].interpolate(limit_direction="both")
    XV, *_ = B.construir_atributos(b, ano_fim=int(b["ano"].max()))
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))

    reg = []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clima6 = [c for c in Xc.columns if c not in Xs.columns]
        atr_v1c = [f"casos_lag{k}" for k in range(1, 5)] + ["sin52", "cos52"] + clima6
        clima_ok = XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & clima_ok & XV[B.CASOS + B.SAZ].notna().all(axis=1)
        sazonal = b["casos_est"].shift(52 - h)
        te = (i_te & obs.notna() & sazonal.notna() & clim.shift(-h).notna()
              & Xs.notna().all(axis=1) & Xc.notna().all(axis=1) & clima_ok)   # script 29
        yo = obs[te].to_numpy()
        anos = b.loc[te, "ano"].to_numpy()
        prev = {"Persistência": b.loc[te, "casos_est"].to_numpy(),
                "Floresta atual": media_reg(Xs, y, i_tr & ok_s, te),
                "Atual com clima": media_reg(Xc, y, i_tr & ok_c, te),
                "V1": media_reg(XV[B.CASOS + B.SAZ], y, i_tr & ok_v, te),
                "V1 com clima": media_reg(Xc[atr_v1c], y, i_tr & ok_c, te)}
        for m, p in prev.items():
            for rec in ["teste"] + sorted(set(anos)):
                sel = np.ones(len(yo), bool) if rec == "teste" else anos == rec
                reg.append({"h": h, "recorte": str(rec), "modelo": m, "n": int(sel.sum()),
                            "RMSE": rmse(yo[sel], p[sel]), "MAE": mae(yo[sel], p[sel])})

    T = pd.DataFrame(reg)
    T.to_csv(SAIDA / "tabela_pos_teste3.csv", index=False, float_format="%.4f")
    relatorio(T)


def relatorio(T):
    L = ["PÓS-TESTE 3 — V1 com clima no período de teste (quarto uso; complementar).", "",
         "CONFERÊNCIA (script 29)"]
    ok = True
    for (m, h), v in CONFERE.items():
        r = float(T[(T.h == h) & (T.recorte == "teste") & (T.modelo == m)].RMSE.iloc[0])
        bate = round(r, 2) == v
        ok &= bate
        L.append(f"  {m:16s} h={h}: {r:6.2f} (esperado {v:6.2f}) {'OK' if bate else 'DIFERENTE'}")
    L.append("  -> " + ("CONFIRMADA" if ok else "FALHOU"))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou: execução interrompida.")

    anos = sorted(r for r in T.recorte.unique() if r != "teste")
    cols = anos + ["teste"]
    for h in HORIZONTES:
        g = T[T.h == h].pivot(index="modelo", columns="recorte", values="RMSE")
        gm = T[T.h == h].pivot(index="modelo", columns="recorte", values="MAE")
        L += ["", f"h={h} — RMSE: " + "  ".join(f"{c:>8s}" for c in cols) + "   | MAE teste"]
        R = []
        for m in MODELOS:
            L.append(f"  {m:16s}" + "".join(f"{g.loc[m, c]:10.2f}" for c in cols) + f"   | {gm.loc[m, 'teste']:.2f}")
            cel = [(r"\textbf{%s}" if g.loc[m, c] == g.loc[MODELOS, c].min() else "%s") % br(g.loc[m, c]) for c in cols]
            R.append(f"{m} & " + " & ".join(cel) + f" & {br(gm.loc[m, 'teste'])} \\\\")
        (SAIDA / f"tab_pt3_h{h}.tex").write_text("\n".join(R), encoding="utf-8")
        for a, b_ in (("V1 com clima", "V1"), ("V1 com clima", "Atual com clima"),
                      ("V1 com clima", "Persistência")):
            v = int((g.loc[a, anos] < g.loc[b_, anos]).sum())
            gan = (1 - g.loc[a, "teste"] / g.loc[b_, "teste"]) * 100
            L.append(f"  {a} × {b_}: vence em {v}/{len(anos)} anos; teste inteiro {gan:+.1f}% "
                     f"({'vence' if gan > 0 else 'perde'})")
    txt = "\n".join(L)
    (SAIDA / "resumo-pos-teste-3.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

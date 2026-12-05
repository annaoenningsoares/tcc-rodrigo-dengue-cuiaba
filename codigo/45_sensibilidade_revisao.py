# -*- coding: utf-8 -*-
"""
45_sensibilidade_revisao.py — sensibilidade do teste à revisão dos dados do InfoDengue.

Segue `protocolo-sensibilidade-revisao.md`, registrado em 24/10/2026 antes desta execução.

  * versão A: base_completa.csv (InfoDengue de 2/9/2026) — a da avaliação;
  * versão B: a mesma base com as colunas do InfoDengue das semanas de 2026 até a
    SE 34 substituídas pela versão de 23/10/2026 (sem acrescentar semanas);
  * nas duas: descartam-se as 4 últimas semanas; treino 2014–2023 (idêntico);
    teste 2024 até a SE 30/2026; mesmas semanas (máscara do script 29, versão A);
  * modelos congelados: referências, SIR (script 07), florestas atual, atual com
    clima, V1, V1 com clima, V1 + persistência; risco de limiar (L = 46).
  Sementes 42–46. Nenhum modelo é escolhido ou alterado.

Saídas: tabela_sensibilidade.csv, risco_sensibilidade.csv, tab_sens_*.tex,
resumo-sensibilidade-revisao.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")
S7 = import_module("07_avaliacao_final")

RAIZ = Path(__file__).resolve().parent
BASE_A = Path("/mnt/user-data/outputs/base_completa.csv")
NOVO = RAIZ / "dados_novos" / "infodengue_2026_versao20261023.csv"
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
FIM_TREINO, DESCARTE, L_LIMIAR = 2023, 4, 46.0
CONFERE = {("Persistência", 1): 21.39, ("Persistência", 4): 50.66,
           ("Sazonal-ingênuo", 1): 74.18, ("Sazonal-ingênuo", 4): 74.90,
           ("Climatologia", 1): 53.05, ("Climatologia", 4): 53.63,
           ("SIR sazonal", 1): 62.90, ("SIR sazonal", 4): 63.48,
           ("Floresta atual", 1): 29.10, ("Floresta atual", 4): 44.37,
           ("Atual com clima", 1): 31.53, ("Atual com clima", 4): 44.43,
           ("V1", 1): 27.15, ("V1", 4): 41.70,
           ("V1 com clima", 1): 29.77, ("V1 com clima", 4): 43.43,
           ("V1 + persistência", 1): 21.97, ("V1 + persistência", 4): 43.62}
MODELOS = ["Persistência", "Sazonal-ingênuo", "Climatologia", "SIR sazonal", "Floresta atual",
           "Atual com clima", "V1", "V1 com clima", "V1 + persistência"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def carregar(versao):
    b = pd.read_csv(BASE_A, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    if versao == "B":
        n = pd.read_csv(NOVO).set_index("SE")
        cols = [c for c in n.columns if c in b.columns and c not in ("SE", "data_iniSE")]
        b = b.set_index("SE")
        comuns = b.index.intersection(n.index)
        b.loc[comuns, cols] = n.loc[comuns, cols].values
        b = b.reset_index()
    b = b.iloc[:-DESCARTE].reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"].astype(float))
    return b


def media(cls, X, y, tr, te):
    ps = []
    for s in SEMENTES:
        if cls == "reg":
            rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                       random_state=s, n_jobs=-1).fit(X[tr], y[tr])
            ps.append(np.clip(np.expm1(rf.predict(X[te])), 0, None))
        else:
            rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                        random_state=s, n_jobs=-1).fit(X[tr], y[tr])
            ps.append(rf.predict_proba(X[te])[:, list(rf.classes_).index(1)])
    return np.mean(ps, axis=0)


def avaliar(versao, mascaras, sir):
    b = carregar(versao)
    i_tr = b["ano"] <= FIM_TREINO
    i_te = b["ano"] > FIM_TREINO
    idx = pd.Series(b.index, index=b.index)
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5 = b.copy()
    b5[cc] = b5[cc].interpolate(limit_direction="both")
    XV, *_ = B.construir_atributos(b, ano_fim=int(b["ano"].max()))
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
    reg, risco = [], []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h).astype(float)
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clima6 = [c for c in Xc.columns if c not in Xs.columns]
        atr_v1c = B.CASOS + B.SAZ + clima6
        clima_ok = XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & clima_ok & XV[B.CASOS + B.SAZ].notna().all(axis=1)
        sazonal = b["casos_est"].shift(52 - h).astype(float)
        te_proprio = (i_te & obs.notna() & sazonal.notna() & clim.shift(-h).notna()
                      & Xs.notna().all(axis=1) & Xc.notna().all(axis=1) & clima_ok)
        if versao == "A":
            mascaras[h] = te_proprio.copy()
        te = mascaras[h]
        yo = obs[te].to_numpy()
        yt = b.loc[te, "casos_est"].astype(float).to_numpy()
        anos = b.loc[te, "ano"].to_numpy()
        pv = media("reg", XV[B.CASOS + B.SAZ], y, i_tr & ok_v, te)
        prev = {"Persistência": yt,
                "Sazonal-ingênuo": sazonal[te].to_numpy(),
                "Climatologia": np.expm1(clim.shift(-h)[te].to_numpy()),
                "SIR sazonal": sir.shift(-h)[te].to_numpy(),
                "Floresta atual": media("reg", Xs, y, i_tr & ok_s, te),
                "Atual com clima": media("reg", Xc, y, i_tr & ok_c, te),
                "V1": pv,
                "V1 com clima": media("reg", Xc[atr_v1c], y, i_tr & ok_c, te),
                "V1 + persistência": 0.5 * pv + 0.5 * yt}
        for m, p in prev.items():
            for rec in ["teste"] + sorted(set(anos)):
                sel = np.ones(len(yo), bool) if rec == "teste" else anos == rec
                reg.append({"versao": versao, "h": h, "recorte": str(rec), "modelo": m,
                            "n": int(sel.sum()), "RMSE": rmse(yo[sel], p[sel]), "MAE": mae(yo[sel], p[sel])})
        ev = (b["casos_est"].shift(-h).astype(float) > L_LIMIAR).astype(float)
        o = ev[te].to_numpy()
        pr_v1 = media("clf", XV[B.CASOS + B.SAZ], ev, i_tr & ok_v, te)
        pp = {"Persistência": (yt > L_LIMIAR).astype(float),
              "Floresta (atual)": media("clf", Xs, ev, i_tr & ok_s, te),
              "Floresta (V1)": pr_v1}
        pp["Combinação"] = 0.5 * pr_v1 + 0.5 * pp["Persistência"]
        cruz = (yt <= L_LIMIAR) & (o == 1)
        for m, p in pp.items():
            al = p >= 0.5
            risco.append({"versao": versao, "h": h, "modelo": m, "eventos": int(o.sum()),
                          "brier": float(np.mean((p - o) ** 2)), "detectados": int((al & (o == 1)).sum()),
                          "alarmes_falsos": int((al & (o == 0)).sum()), "cruzamentos": int(cruz.sum()),
                          "cruz_antecipados": int((al & cruz).sum())})
    return reg, risco


def main():
    # SIR ajustado em 2014–2023 (idêntico nas duas versões: o treino não muda)
    bA = carregar("A")
    i_tr = (bA["ano"] <= FIM_TREINO).to_numpy()
    y = bA["casos_est"].to_numpy(dtype=float)
    N = float(bA.loc[i_tr, "pop"].mean())
    melhor = S7.ajustar_sir(y[i_tr], N)[0]
    sir = pd.Series(S7.incidencia(melhor["x"], len(bA), N), index=bA.index)
    mascaras = {}
    reg, risco = [], []
    for v in ("A", "B"):
        r, k = avaliar(v, mascaras, sir)
        reg += r; risco += k
        print(f"versão {v} concluída", flush=True)
    T = pd.DataFrame(reg); Rk = pd.DataFrame(risco)
    T.to_csv(RAIZ / "tabela_sensibilidade.csv", index=False, float_format="%.4f")
    Rk.to_csv(RAIZ / "risco_sensibilidade.csv", index=False, float_format="%.5f")
    relatorio(T, Rk)


def relatorio(T, Rk):
    L = ["SENSIBILIDADE DO TESTE À REVISÃO DO INFODENGUE — A (2/9) × B (23/10). Modelos idênticos.", "",
         "CONFERÊNCIA (versão A)"]
    ok = True
    for (m, h), v in CONFERE.items():
        r = float(T[(T.versao == "A") & (T.h == h) & (T.recorte == "teste") & (T.modelo == m)].RMSE.iloc[0])
        bate = round(r, 2) == v
        ok &= bate
        L.append(f"  {m:18s} h={h}: {r:6.2f} (esperado {v:6.2f}) {'OK' if bate else 'DIFERENTE'}")
    for h, v in ((1, 0.062), (4, 0.117)):
        r = float(Rk[(Rk.versao == "A") & (Rk.h == h) & (Rk.modelo == "Floresta (V1)")].brier.iloc[0])
        bate = round(r, 3) == v
        ok &= bate
        L.append(f"  Brier V1 h={h}: {r:.3f} (esperado {v:.3f}) {'OK' if bate else 'DIFERENTE'}")
    L.append("  -> " + ("CONFIRMADA" if ok else "FALHOU"))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou.")

    t = T[T.recorte == "teste"].pivot_table(index=["modelo"], columns=["versao", "h"], values="RMSE")
    tm = T[T.recorte == "teste"].pivot_table(index=["modelo"], columns=["versao", "h"], values="MAE")
    L += ["", "RMSE NO TESTE INTEIRO: A → B (diferença)"]
    R = []
    for m in MODELOS:
        cel = []
        txt = []
        for h in HORIZONTES:
            a, b_ = t.loc[m, ("A", h)], t.loc[m, ("B", h)]
            txt.append(f"h={h}: {a:6.2f} → {b_:6.2f} ({b_ - a:+.2f})")
            cel += [br(a), br(b_)]
        L.append(f"  {m:18s} " + "   ".join(txt))
        R.append(f"{m} & " + " & ".join(cel) + r" \\")
    (RAIZ / "tab_sens_rmse.tex").write_text("\n".join(R), encoding="utf-8")
    L += ["", "MAE NO TESTE INTEIRO: A → B"]
    for m in MODELOS:
        L.append(f"  {m:18s} " + "   ".join(f"h={h}: {tm.loc[m, ('A', h)]:6.2f} → {tm.loc[m, ('B', h)]:6.2f}"
                                           for h in HORIZONTES))

    g26 = T[T.recorte == "2026"].pivot_table(index="modelo", columns=["versao", "h"], values="RMSE")
    L += ["", "RMSE EM 2026 (ano da semana de origem): A → B"]
    for m in MODELOS:
        L.append(f"  {m:18s} " + "   ".join(f"h={h}: {g26.loc[m, ('A', h)]:6.2f} → {g26.loc[m, ('B', h)]:6.2f}"
                                           for h in HORIZONTES))

    L += ["", "COMPARAÇÕES NO TESTE INTEIRO (RMSE): o primeiro vence? A / B"]
    C = []
    pares = [("Persistência", "Floresta atual"), ("Persistência", "V1"), ("Persistência", "Atual com clima"),
             ("Persistência", "V1 com clima"), ("V1 + persistência", "Persistência"), ("V1", "Floresta atual"),
             ("Floresta atual", "Atual com clima"), ("V1", "V1 com clima"), ("V1 com clima", "Atual com clima"),
             ("Climatologia", "SIR sazonal"), ("V1", "V1 + persistência")]
    for a, b_ in pares:
        cel = []
        txt = []
        for h in HORIZONTES:
            va = t.loc[a, ("A", h)] < t.loc[b_, ("A", h)]
            vb = t.loc[a, ("B", h)] < t.loc[b_, ("B", h)]
            txt.append(f"h={h}: {'sim' if va else 'não'} / {'sim' if vb else 'não'}"
                       + ("  ← MUDA" if va != vb else ""))
            cel.append(f"{'sim' if va else 'não'} / {'sim' if vb else 'não'}" + (r" $\leftarrow$" if va != vb else ""))
        L.append(f"  {a} × {b_}: " + "   ".join(txt))
        C.append(f"{a} × {b_} & " + " & ".join(cel) + r" \\")
    (RAIZ / "tab_sens_comp.tex").write_text("\n".join(C), encoding="utf-8")

    L += ["", "RISCO DE LIMIAR (L = 46): A → B"]
    K = []
    for m in ("Persistência", "Floresta (atual)", "Floresta (V1)", "Combinação"):
        cel = []
        for h in HORIZONTES:
            a = Rk[(Rk.versao == "A") & (Rk.h == h) & (Rk.modelo == m)].iloc[0]
            b_ = Rk[(Rk.versao == "B") & (Rk.h == h) & (Rk.modelo == m)].iloc[0]
            L.append(f"  h={h} {m:18s} Brier {a.brier:.3f} → {b_.brier:.3f}; eventos {a.eventos} → {b_.eventos}; "
                     f"detectados {a.detectados} → {b_.detectados}; falsos {a.alarmes_falsos} → {b_.alarmes_falsos}; "
                     f"cruz. antec. {a.cruz_antecipados}/{a.cruzamentos} → {b_.cruz_antecipados}/{b_.cruzamentos}")
            cel += [br(a.brier, 3), br(b_.brier, 3)]
        K.append(f"{m} & " + " & ".join(cel) + r" \\")
    (RAIZ / "tab_sens_risco.tex").write_text("\n".join(K), encoding="utf-8")

    txt = "\n".join(L)
    (RAIZ / "resumo-sensibilidade-revisao.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

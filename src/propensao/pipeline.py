"""Roda o projeto inteiro: python -m propensao.pipeline [--sem-teste]

Ordem: candidatos -> variáveis sensíveis -> calibração -> corte (tudo na
validação) -> teste, uma vez -> registro do campeão.
--sem-teste para antes de abrir o período de teste.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import graficos as g
from . import registro
from .avaliacao import metricas, roc_auc_dentro_do_mes
from .config import RAIZ, carregar_config
from .dados import carregar_limpo, separar_por_tempo
from .decisao import (bootstrap_lucro, comparar, corte_teorico, lucro, melhor_corte, sensibilidade)
from .features import CONJUNTOS, colunas
from .treino import ajustar, calibrar, candidatos, prob, retreino_mensal

SAIDA = RAIZ / "reports"
FIG = SAIDA / "figures"


def salvar(fig, nome):
    fig.savefig(FIG / f"{nome}.png")
    return fig


def avaliar_na_validacao(nome, params, cols, tr, va, cfg):
    c, m = cfg["custos"]["custo_ligacao"], cfg["custos"]["margem_contratacao"]
    modelo = ajustar(nome, params, cols, tr, cfg["semente"])
    p = prob(modelo, va, cols)
    corte = melhor_corte(va["alvo"], p, c, m)
    r = {**metricas(va["alvo"], p), "corte": corte, "ligacoes": int((p >= corte).sum()),
         "lucro": lucro(va["alvo"], p >= corte, c, m)}
    return modelo, p, r


def taxa_por_grupo(df, liga):
    """Que fatia de cada grupo o modelo manda chamar, e quanto o grupo de fato contrata."""
    grupos = {"faixa de idade": pd.cut(df["age"], [0, 29, 39, 49, 59, 120],
                                       labels=["até 29", "30 a 39", "40 a 49", "50 a 59", "60 ou mais"]).astype(str),
              "estado civil": df["marital"], "profissão": df["job"]}
    partes = [pd.DataFrame({"atributo": k, "grupo": g_, "chamado": liga, "contratou": df["alvo"]}) for k, g_ in grupos.items()]
    return pd.concat(partes).groupby(["atributo", "grupo"]).agg(
        clientes=("chamado", "size"), fatia_chamada=("chamado", "mean"), conversao=("contratou", "mean")).reset_index()


def executar(com_teste: bool = True) -> dict:
    cfg = carregar_config()
    s, c, m = cfg["semente"], cfg["custos"]["custo_ligacao"], cfg["custos"]["margem_contratacao"]
    FIG.mkdir(parents=True, exist_ok=True)
    df = carregar_limpo(cfg)
    partes = separar_por_tempo(df, **cfg["separacao"])
    tr, va = partes["treino"], partes["validacao"]
    registro.conectar(cfg)
    R = {"linhas": {k: len(v) for k, v in partes.items()}}

    # ---------- 1. referências e candidatos, na validação ----------
    todos_val = lucro(va["alvo"], np.ones(len(va), bool), c, m)
    for nome, valor in {"ligar para todos": todos_val, "ligar para ninguém": 0.0,
                        "ao acaso (metade dos clientes)": todos_val / 2}.items():
        registro.registrar(nome, cfg, {"modelo": "referencia"}, {"val_lucro": valor}, {}, tags={"etapa": "referencia"})

    print("[1/6] Treinando os candidatos...", flush=True)
    linhas = []
    for conjunto in CONJUNTOS:
        cols = colunas(conjunto)
        for nome, params in candidatos(cfg):
            modelo, p, r = avaliar_na_validacao(nome, params, cols, tr, va, cfg)
            linhas.append({"modelo": nome, "conjunto": conjunto, "params": params, **r})
            registro.registrar(
                f"{nome} | {conjunto}", cfg, {"modelo": nome, "conjunto": conjunto, **params},
                {f"val_{k}": v for k, v in r.items()},
                {"lucro_validacao": g.curva_de_lucro(va["alvo"], p, c, m, r["corte"], "Lucro na validação"),
                 "calibracao_validacao": g.calibracao(va["alvo"], {"modelo": p}, "Calibração na validação")},
                modelo, va[cols].head(3), {"etapa": "candidato"})
    tab = pd.DataFrame(linhas).sort_values(["lucro", "pr_auc"], ascending=False).reset_index(drop=True)
    tab.to_csv(SAIDA / "candidatos_validacao.csv", index=False)
    esc = tab.iloc[0]
    nome, params, conjunto = esc["modelo"], esc["params"], esc["conjunto"]

    # ---------- 2. vale a pena usar idade, estado civil e profissão? ----------
    print("[2/6] Testando sem idade, estado civil e profissão...", flush=True)
    cols = colunas(conjunto)
    cols_sem = colunas(conjunto, sem_sensiveis=True)
    _, _, r_sem = avaliar_na_validacao(nome, params, cols_sem, tr, va, cfg)
    perda = 1 - r_sem["lucro"] / esc["lucro"]
    retirar = perda <= cfg["tolerancia_sem_sensiveis"]
    R["sensiveis"] = {"lucro_com": esc["lucro"], "lucro_sem": r_sem["lucro"], "pr_auc_com": esc["pr_auc"],
                      "pr_auc_sem": r_sem["pr_auc"], "perda_lucro": perda, "retiradas": bool(retirar)}
    cols = cols_sem if retirar else cols

    # ---------- 3. calibração e corte ----------
    print("[3/6] Calibrando e escolhendo o corte...", flush=True)
    base, p_bruto, _ = avaliar_na_validacao(nome, params, cols, tr, va, cfg)
    final = calibrar(base, va, cols)
    p_val = prob(final, va, cols)
    corte = melhor_corte(va["alvo"], p_val, c, m)
    cortes = {"corte escolhido": corte, "corte 0,50": 0.5, "corte teórico": corte_teorico(c, m)}
    R["escolhido"] = {"modelo": nome, "params": params, "conjunto": conjunto, "colunas": cols, "corte": corte}
    R["validacao"] = {"sem_calibrar": metricas(va["alvo"], p_bruto), "calibrado": metricas(va["alvo"], p_val),
                      "decisao_sem_calibrar": comparar(va["alvo"], p_bruto, {
                          "corte 0,50": .5, "corte teórico": c / m}, c, m).to_dict("records"),
                      "decisao": comparar(va["alvo"], p_val, cortes, c, m).to_dict("records"),
                      "bootstrap": bootstrap_lucro(va["alvo"], p_val >= corte, c, m, cfg["bootstrap_repeticoes"], s)}
    fig_cal = salvar(g.calibracao(va["alvo"], {"antes de calibrar": p_bruto, "calibrado": p_val},
                                  "Calibração na validação"), "calibracao_validacao")
    fig_luc = salvar(g.curva_de_lucro(va["alvo"], p_val, c, m, corte, "Lucro na validação"), "lucro_validacao")

    # ---------- 4. importância e experimento com duration (ainda na validação) ----------
    print("[4/6] Importância das variáveis e experimento com duration...", flush=True)
    pi = permutation_importance(final, va[cols], va["alvo"], scoring="average_precision",
                                n_repeats=10, random_state=s)
    imp = pd.DataFrame({"variavel": cols, "importancia": pi.importances_mean, "desvio": pi.importances_std})
    imp.sort_values("importancia", ascending=False).to_csv(SAIDA / "importancia_validacao.csv", index=False)
    fig_imp = salvar(g.importancia(imp, "O que o modelo usa para ordenar"), "importancia")
    _, _, sem = avaliar_na_validacao(nome, params, cols, tr, va, cfg)
    md, pd_, com = avaliar_na_validacao(nome, params, cols + ["duration"], tr, va, cfg)
    R["duration"] = {"sem": sem, "com": com}
    fig_dur = salvar(g.duration(pd.DataFrame([sem, com]), "duration infla o resultado (validação)"), "duration")
    registro.registrar("EXPERIMENTO duration (vazamento)", cfg, {"modelo": nome, **params},
                       {f"val_{k}": v for k, v in com.items()}, {"duration": fig_dur}, md,
                       va[cols + ["duration"]].head(3), {"etapa": "experimento", "aviso": "vazamento, não usar"})

    R["sensibilidade_validacao"] = sensibilidade(
        va["alvo"], p_val, va["alvo"], p_val, **cfg["sensibilidade"]).to_dict("records")

    if not com_teste:
        _gravar(R, "resultados_sem_teste.json")
        return R

    # ---------- 5. teste: uma única vez, com tudo congelado ----------
    print("[5/6] Avaliando no teste...", flush=True)
    te = partes["teste"]
    y, p_te = te["alvo"], prob(final, te, cols)
    liga = p_te >= corte
    R["teste"] = {
        "metricas": {**metricas(y, p_te), "roc_auc_dentro_do_mes": roc_auc_dentro_do_mes(y, p_te, te["mes_ref"])},
        "decisao": comparar(y, p_te, cortes, c, m).to_dict("records"),
        "decisao_tentativas_reais": comparar(y, p_te, cortes, c, m, te["campaign"]).to_dict("records"),
        "bootstrap": bootstrap_lucro(y, liga, c, m, cfg["bootstrap_repeticoes"], s),
        "bootstrap_tentativas_reais": bootstrap_lucro(y, liga, c, m, cfg["bootstrap_repeticoes"], s, te["campaign"]),
        "teto": float(y.sum() * (m - c)),
    }
    sens = sensibilidade(va["alvo"], p_val, y, p_te, **cfg["sensibilidade"])
    sens.to_csv(SAIDA / "sensibilidade_teste.csv", index=False)
    taxa_por_grupo(te, liga).to_csv(SAIDA / "taxa_por_grupo_teste.csv", index=False)
    figs = {"lucro_teste": g.curva_de_lucro(y, p_te, c, m, corte, "Lucro no teste (maio/2009 a nov/2010)"),
            "calibracao_teste": g.calibracao(y, {"modelo calibrado": p_te}, "Calibração no teste"),
            "sensibilidade": g.mapa_sensibilidade(sens, "Ganho do modelo sobre a melhor referência (teste)")}

    # Experimento à parte: retreino mensal, sem calibração, com o corte teórico.
    print("[6/6] Simulando o retreino mensal...", flush=True)
    p_re = retreino_mensal(nome, params, cols, df, sorted(te["mes_ref"].unique()), s).loc[te.index].to_numpy()
    liga_re = p_re >= corte_teorico(c, m)
    R["retreino"] = {"metricas": {**metricas(y, p_re), "roc_auc_dentro_do_mes": roc_auc_dentro_do_mes(y, p_re, te["mes_ref"])},
                     "decisao": comparar(y, p_re, {"corte teórico": c / m}, c, m).to_dict("records"),
                     "decisao_tentativas_reais": comparar(y, p_re, {"corte teórico": c / m}, c, m, te["campaign"]).to_dict("records"),
                     "bootstrap": bootstrap_lucro(y, liga_re, c, m, cfg["bootstrap_repeticoes"], s)}
    v = y * m - c
    mensal = pd.DataFrame({"mes": te["mes_ref"], "clientes": 1, "todos": v, "fixo": v * liga, "retreinado": v * liga_re,
                           "ligacoes_fixo": liga.astype(int), "ligacoes_retreinado": liga_re.astype(int)}).groupby("mes").sum()
    mensal.to_csv(SAIDA / "lucro_por_mes_teste.csv")
    figs["lucro_por_mes"] = g.lucro_por_mes(mensal, "Lucro em relação a ligar para todos (teste)")
    for k, f in figs.items():
        salvar(f, k)

    # ---------- registro do campeão ----------
    met = {f"val_{k}": x for k, x in R["validacao"]["calibrado"].items()}
    met |= {f"teste_{k}": x for k, x in R["teste"]["metricas"].items()}
    met |= {"corte": corte, "val_lucro": lucro(va["alvo"], p_val >= corte, c, m),
            "teste_lucro": lucro(y, liga, c, m), "teste_lucro_todos": lucro(y, np.ones(len(y), bool), c, m),
            "teste_ligacoes": int(liga.sum())}
    uri = registro.registrar("CAMPEÃO calibrado", cfg,
                             {"modelo": nome, "conjunto": conjunto, "sem_sensiveis": retirar, **params}, met,
                             {"calibracao_validacao": fig_cal, "lucro_validacao": fig_luc, "importancia": fig_imp, **figs},
                             final, va[cols].head(3), {"etapa": "campeao"})
    R["versao_registrada"] = registro.promover(uri, corte, cols, cfg)
    registro.registrar("EXPERIMENTO retreino mensal", cfg, {"modelo": nome, "conjunto": conjunto, **params},
                       {**{f"teste_{k}": x for k, x in R["retreino"]["metricas"].items()},
                        "teste_lucro": lucro(y, liga_re, c, m)}, {}, tags={"etapa": "experimento"})

    # Probabilidades guardadas para o app, sem precisar treinar de novo.
    pd.concat([
        pd.DataFrame({"periodo": "validacao", "alvo": va["alvo"], "prob": p_val}),
        pd.DataFrame({"periodo": "teste", "alvo": y, "prob": p_te}),
    ]).to_csv(SAIDA / "probabilidades.csv", index=False)
    _gravar(R, "resultados.json")
    plt.close("all")
    return R


def _sem_nan(o):
    if isinstance(o, dict):
        return {k: _sem_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_sem_nan(v) for v in o]
    o = o.item() if isinstance(o, np.generic) else o
    return None if isinstance(o, float) and np.isnan(o) else o


def _gravar(R, nome):
    texto = json.dumps(_sem_nan(R), ensure_ascii=False, indent=2)
    (SAIDA / nome).write_text(texto, encoding="utf-8")


def resumo(R):
    e = R["escolhido"]
    print(f"\nModelo: {e['modelo']} {e['params']} ({e['conjunto']}), corte {e['corte']:.4f}")
    for bloco in ("validacao", "teste"):
        if bloco in R:
            print(f"\n{bloco.upper()}\n" + pd.DataFrame(R[bloco]["decisao"]).to_string(index=False))
    if "teste" in R:
        print("IC 95% da diferença para ligar para todos:", R["teste"]["bootstrap"]["diferenca_vs_todos_ic95"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sem-teste", action="store_true", help="para antes de abrir o teste")
    resumo(executar(not a.parse_args().sem_teste))

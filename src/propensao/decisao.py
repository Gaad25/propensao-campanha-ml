"""Da probabilidade para a decisão de ligar, usando lucro."""
import numpy as np
import pandas as pd


def lucro(y, ligar, custo: float, margem: float, ligacoes=None) -> float:
    """Contratações obtidas x margem - ligações feitas x custo.

    `ligacoes`: ligações por cliente. Sem ele, conta uma por cliente.
    """
    y, ligar = np.asarray(y), np.asarray(ligar, dtype=bool)
    n_ligacoes = ligar.sum() if ligacoes is None else np.asarray(ligacoes)[ligar].sum()
    return float(y[ligar].sum() * margem - n_ligacoes * custo)


def curva_lucro(y, p, custo: float, margem: float) -> pd.DataFrame:
    """Lucro para todos os cortes possíveis. Regra: liga se probabilidade >= corte.

    Inclui "ligar para ninguém" (corte acima de 1).
    """
    y, p = np.asarray(y), np.asarray(p)
    ordem = np.argsort(-p, kind="stable")
    ps, acertos = p[ordem], np.cumsum(y[ordem])
    ultimo = np.r_[ps[1:] != ps[:-1], True]  # empates entram juntos
    n = np.arange(1, len(p) + 1)
    t = pd.DataFrame({"corte": ps[ultimo], "ligacoes": n[ultimo], "contratacoes": acertos[ultimo]})
    t["lucro"] = t["contratacoes"] * margem - t["ligacoes"] * custo
    ninguem = pd.DataFrame({"corte": [1.01], "ligacoes": [0], "contratacoes": [0], "lucro": [0.0]})
    return pd.concat([ninguem, t], ignore_index=True)


def melhor_corte(y, p, custo: float, margem: float) -> float:
    """Corte de maior lucro; em empate, o que faz menos ligações."""
    t = curva_lucro(y, p, custo, margem)
    return float(t.loc[t["lucro"].idxmax(), "corte"])


def corte_teorico(custo: float, margem: float) -> float:
    """Liga quando prob x margem >= custo. Só vale se a probabilidade for bem calibrada."""
    return custo / margem


def comparar(y, p, cortes: dict[str, float], custo, margem, ligacoes=None) -> pd.DataFrame:
    """Referências e cortes lado a lado. 'Ao acaso' é o lucro esperado com o mesmo nº de ligações."""
    y, p = np.asarray(y), np.asarray(p)
    regras = {"ligar para ninguém": np.zeros(len(y), bool), "ligar para todos": np.ones(len(y), bool)}
    regras |= {nome: p >= c for nome, c in cortes.items()}
    linhas = []
    for nome, liga in regras.items():
        linhas.append({
            "regra": nome, "corte": cortes.get(nome), "ligacoes": int(liga.sum()),
            "contratacoes": int(y[liga].sum()), "lucro": lucro(y, liga, custo, margem, ligacoes),
            "lucro_ao_acaso": float(liga.mean() * lucro(y, np.ones(len(y), bool), custo, margem, ligacoes)),
        })
    return pd.DataFrame(linhas)


def bootstrap_lucro(y, ligar, custo, margem, repeticoes: int, semente: int, ligacoes=None) -> dict:
    """IC de 95% do lucro e da diferença para 'ligar para todos', reamostrando clientes."""
    y, ligar = np.asarray(y), np.asarray(ligar, dtype=bool)
    por_cliente = y * margem - custo * (1 if ligacoes is None else np.asarray(ligacoes))
    rng = np.random.default_rng(semente)
    L, D = np.empty(repeticoes), np.empty(repeticoes)
    for i in range(repeticoes):
        k = rng.integers(0, len(y), len(y))
        L[i] = (por_cliente[k] * ligar[k]).sum()
        D[i] = L[i] - por_cliente[k].sum()
    ic = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"lucro_ic95": ic(L), "diferenca_vs_todos_ic95": ic(D)}


def sensibilidade(y_val, p_val, y_av, p_av, custos, margens) -> pd.DataFrame:
    """Para cada par custo/margem: corte escolhido na validação, lucro medido em outro período."""
    linhas = []
    for c in custos:
        for m in margens:
            corte = melhor_corte(y_val, p_val, c, m)
            liga = np.asarray(p_av) >= corte
            todos = lucro(y_av, np.ones(len(y_av), bool), c, m)
            linhas.append({"custo": c, "margem": m, "corte": corte, "ligacoes": int(liga.sum()),
                           "lucro_modelo": lucro(y_av, liga, c, m), "lucro_todos": todos})
    t = pd.DataFrame(linhas)
    t["ganho_vs_melhor_referencia"] = t["lucro_modelo"] - t["lucro_todos"].clip(lower=0)
    return t

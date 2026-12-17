"""As tabelas pequenas daqui só exercitam o código. Nenhum resultado do projeto vem delas."""
import numpy as np
import pandas as pd
import pytest

from propensao.features import CONJUNTOS, SENSIVEIS, colunas, tratar_pdays
from propensao.predicao import pontuar
from propensao.treino import ajustar, calibrar, prob, retreino_mensal

COLS = colunas("perfil")


def tabela(n=200, semente=0):
    r = np.random.default_rng(semente)
    df = pd.DataFrame({
        "age": r.integers(18, 80, n), "job": r.choice(["admin.", "student"], n), "marital": "single",
        "education": "unknown", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
        "day_of_week": r.choice(["mon", "fri"], n), "pdays": r.choice([999, 3], n),
        "previous": r.integers(0, 3, n), "poutcome": r.choice(["nonexistent", "success"], n)})
    return df.assign(alvo=(df["age"] + r.normal(0, 10, n) > 50).astype(int),
                     mes_ref=np.repeat(["2008-05", "2008-06", "2008-07", "2008-08"], n // 4))


@pytest.mark.parametrize("conjunto", CONJUNTOS)
def test_sem_vazamento_nas_colunas(conjunto):
    assert not {"duration", "campaign", "y", "alvo", "mes_ref"} & set(colunas(conjunto))
    assert not set(SENSIVEIS) & set(colunas(conjunto, sem_sensiveis=True))


def test_pdays_999_nao_vira_numero():
    t = tratar_pdays(pd.DataFrame({"pdays": [999, 5]}))
    assert np.isnan(t["pdays"][0]) and t["pdays"][1] == 5
    assert t["tem_pdays"].tolist() == [0, 1]


def test_categoria_nova_nao_quebra_a_predicao():
    m = ajustar("regressao_logistica", {"alpha": 1}, COLS, tabela(), 0)
    novo = tabela(4).drop(columns=["alvo", "mes_ref"]).assign(job="astronauta", poutcome="inédito")
    s = pontuar(novo, m, 0.5, COLS)
    assert s["probabilidade"].between(0, 1).all()
    assert set(s["decisao"]) <= {"ligar", "não ligar"}


def test_coluna_faltando_da_erro_claro():
    with pytest.raises(ValueError, match="poutcome"):
        pontuar(tabela(4).drop(columns="poutcome"), None, 0.5, COLS)


def test_preprocessamento_aprende_so_com_o_treino():
    tr = tabela()
    m = ajustar("regressao_logistica", {"alpha": 1}, COLS, tr, 0)
    antes = m.named_steps["prep"].named_transformers_["num"].named_steps["escala"].mean_.copy()
    prob(m, tabela(semente=1).assign(age=500), COLS)
    depois = m.named_steps["prep"].named_transformers_["num"].named_steps["escala"].mean_
    assert np.array_equal(antes, depois)
    assert antes[0] == pytest.approx(tr["age"].mean())


def test_calibracao_mantem_a_ordem():
    m = ajustar("random_forest", {"max_depth": 3}, COLS, tabela(), 0)
    va = tabela(semente=2)
    bruto, cal = prob(m, va, COLS), prob(calibrar(m, va, COLS), va, COLS)
    ordem = np.argsort(bruto)
    assert (np.diff(cal[ordem]) >= -1e-12).all()


def test_retreino_so_usa_meses_anteriores():
    df = tabela()
    original = retreino_mensal("regressao_logistica", {"alpha": 1}, COLS, df, ["2008-07"], 0)
    # Trocar os resultados do próprio mês e do futuro não pode mudar a previsão.
    mexido = df.assign(alvo=np.where(df["mes_ref"] >= "2008-07", 1 - df["alvo"], df["alvo"]))
    novo = retreino_mensal("regressao_logistica", {"alpha": 1}, COLS, mexido, ["2008-07"], 0)
    assert np.allclose(original, novo)

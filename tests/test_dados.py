import pandas as pd
import pytest

from propensao.config import RAIZ, carregar_config
from propensao.dados import adicionar_mes_referencia, carregar_limpo, limpar, separar_por_tempo


def test_ano_vira_quando_o_mes_diminui():
    df = pd.DataFrame({"month": ["may", "may", "dec", "mar", "nov", "mar"]})
    assert adicionar_mes_referencia(df)["mes_ref"].tolist() == [
        "2008-05", "2008-05", "2008-12", "2009-03", "2009-11", "2010-03"]


def test_remove_so_repeticao_exata():
    bruto = pd.DataFrame({
        "age": [30, 30, 30], "month": ["may"] * 3,
        "duration": [10, 10, 99], "y": ["yes", "yes", "no"]})
    limpo = limpar(bruto)
    assert limpo["duration"].tolist() == [10, 99]
    assert limpo["alvo"].tolist() == [1, 0]


def test_separacao_recusa_limites_invertidos():
    with pytest.raises(ValueError):
        separar_por_tempo(pd.DataFrame({"mes_ref": ["2008-05"]}), "2009-04", "2008-12")


cfg = carregar_config()
tem_base = (RAIZ / cfg["dados"]["pasta"] / cfg["dados"]["arquivo"]).exists()


@pytest.mark.skipif(not tem_base, reason="base ainda não baixada")
def test_separacao_real_sem_sobreposicao():
    df = carregar_limpo(cfg)
    p = separar_por_tempo(df, **cfg["separacao"])
    # Ordem no tempo, sem mês compartilhado.
    assert p["treino"]["mes_ref"].max() < p["validacao"]["mes_ref"].min()
    assert p["validacao"]["mes_ref"].max() < p["teste"]["mes_ref"].min()
    # Ordem das linhas e nenhuma linha perdida ou repetida.
    assert p["treino"].index.max() < p["validacao"].index.min()
    assert p["validacao"].index.max() < p["teste"].index.min()
    assert sum(map(len, p.values())) == len(df)
    # O ano reconstruído bate com o período documentado pela UCI.
    assert (df["mes_ref"].min(), df["mes_ref"].max()) == ("2008-05", "2010-11")

import numpy as np
import pytest

from propensao.decisao import comparar, corte_teorico, curva_lucro, lucro, melhor_corte

Y = np.array([1, 0, 1, 0, 0])
P = np.array([0.9, 0.8, 0.6, 0.3, 0.1])


def test_lucro_conferido_a_mao():
    # Ligar para os 3 primeiros: 2 contratações x 100 - 3 ligações x 10 = 170.
    assert lucro(Y, P >= 0.5, custo=10, margem=100) == 170
    # Ligar para todos: 2 x 100 - 5 x 10 = 150.
    assert lucro(Y, np.ones(5, bool), 10, 100) == 150
    # Ligar para ninguém.
    assert lucro(Y, np.zeros(5, bool), 10, 100) == 0


def test_lucro_com_tentativas_reais():
    # Clientes 1 a 3 receberam 1, 4 e 2 ligações: 200 - 7 x 10 = 130.
    assert lucro(Y, P >= 0.5, 10, 100, ligacoes=[1, 4, 2, 9, 9]) == 130


def test_melhor_corte_para_no_ultimo_que_compensa():
    assert melhor_corte(Y, P, 10, 100) == 0.6


def test_ninguem_quando_ligar_nunca_compensa():
    assert melhor_corte(Y, P, custo=500, margem=100) > 1


def test_empates_entram_juntos():
    t = curva_lucro(np.array([1, 0, 1]), np.array([0.5, 0.5, 0.2]), 10, 100)
    assert t["ligacoes"].tolist() == [0, 2, 3]


def test_curva_bate_com_calculo_direto():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 300), rng.random(300).round(2)
    for linha in curva_lucro(y, p, 7, 31).itertuples():
        assert linha.lucro == pytest.approx(lucro(y, p >= linha.corte, 7, 31))


def test_corte_teorico():
    assert corte_teorico(10, 100) == 0.10


def test_ao_acaso_usa_o_mesmo_numero_de_ligacoes():
    t = comparar(Y, P, {"modelo": 0.5}, 10, 100).set_index("regra")
    assert t.loc["modelo", "lucro_ao_acaso"] == pytest.approx(3 / 5 * 150)

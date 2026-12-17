"""Pontua um CSV novo com o modelo campeão.

Uso: python -m propensao.predicao entrada.csv saida.csv
"""
import argparse

import pandas as pd

from .config import carregar_config
from .registro import carregar_campeao
from .treino import prob


def pontuar(df: pd.DataFrame, modelo, corte: float, colunas: list[str]) -> pd.DataFrame:
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        raise ValueError(f"Faltam colunas no arquivo: {', '.join(faltando)}")
    p = prob(modelo, df, colunas)
    return df.assign(probabilidade=p.round(4), decisao=["ligar" if x >= corte else "não ligar" for x in p])


def main():
    a = argparse.ArgumentParser(description="Pontua clientes com o modelo campeão.")
    a.add_argument("entrada"); a.add_argument("saida")
    a = a.parse_args()
    modelo, corte, colunas, versao = carregar_campeao(carregar_config())
    # sep=None descobre sozinho se o arquivo usa vírgula ou ponto e vírgula.
    df = pd.read_csv(a.entrada, sep=None, engine="python", keep_default_na=False)
    saida = pontuar(df, modelo, corte, colunas)
    saida.to_csv(a.saida, index=False, encoding="utf-8")
    n = (saida["decisao"] == "ligar").sum()
    print(f"Modelo versão {versao}, corte {corte:.4f}: ligar para {n} de {len(saida)} clientes. Salvo em {a.saida}")


if __name__ == "__main__":
    main()

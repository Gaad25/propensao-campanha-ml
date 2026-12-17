"""App: mude custo e margem e veja corte, ligações e lucro. Rode: streamlit run app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))
from propensao.config import carregar_config  # noqa: E402
from propensao.decisao import curva_lucro, lucro, melhor_corte  # noqa: E402

st.set_page_config(page_title="Para quem ligar?", layout="centered")
reais = lambda v: ("-" if v < 0 else "") + f"R$ {abs(v):,.0f}".replace(",", ".")
milhar = lambda v: f"{v:,.0f}".replace(",", ".")


@st.cache_data
def carregar():
    return pd.read_csv(RAIZ / "reports" / "probabilidades.csv")


cfg = carregar_config()["custos"]
st.title("Para quem o banco deve ligar?")
st.caption("Corte escolhido na validação (mar e abr/2009) e lucro medido no teste (mai/2009 a nov/2010). "
           "Custo e margem são hipotéticos.")

a, b = st.columns(2)
custo = a.slider("Custo por ligação (R$)", 1, 50, int(cfg["custo_ligacao"]))
margem = b.slider("Margem por contratação (R$)", 20, 300, int(cfg["margem_contratacao"]), step=10)

t = carregar()
va, te = t[t["periodo"] == "validacao"], t[t["periodo"] == "teste"]
corte = melhor_corte(va["alvo"], va["prob"], custo, margem)
liga = (te["prob"] >= corte).to_numpy()
l_modelo = lucro(te["alvo"], liga, custo, margem)
l_todos = lucro(te["alvo"], np.ones(len(te), bool), custo, margem)
referencia, l_ref = ("ligar para todos", l_todos) if l_todos > 0 else ("não ligar", 0.0)

a, b, c = st.columns(3)
a.metric("Corte", "ninguém" if corte > 1 else f"{corte:.1%}".replace(".", ","))
b.metric(f"Ligações (de {milhar(len(te))})", milhar(liga.sum()))
c.metric("Lucro do modelo", reais(l_modelo))

dif = l_modelo - l_ref
texto = f"A melhor regra simples é **{referencia}**, com {reais(l_ref)}. "
if dif > 0:
    st.success(texto + f"O modelo rende {reais(dif)} a mais.")
else:
    st.warning(texto + (f"O modelo rende {reais(-dif)} a menos." if dif < 0 else "O modelo empata."))

curva = curva_lucro(te["alvo"], te["prob"], custo, margem)
curva["Clientes chamados (%)"] = (100 * curva["ligacoes"] / len(te)).round(1)
curva = curva.groupby("Clientes chamados (%)", as_index=False).agg(modelo=("lucro", "last"))
curva["ao acaso"] = curva["Clientes chamados (%)"] / 100 * l_todos
st.subheader("Lucro no teste conforme se liga para mais gente")
st.line_chart(curva, x="Clientes chamados (%)", y=["modelo", "ao acaso"], color=["#257de0", "#999999"],
              y_label="Lucro (R$)")
st.caption("A curva usa o resultado real do teste e serve para entender, não para escolher o corte.")

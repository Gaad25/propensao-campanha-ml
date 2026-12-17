import pytest

from propensao.config import RAIZ


@pytest.mark.skipif(not (RAIZ / "reports" / "probabilidades.csv").exists(), reason="pipeline ainda não rodou")
def test_app_abre_e_reage_ao_custo():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60).run()
    assert not app.exception
    antes = [m.value for m in app.metric]
    app.slider[0].set_value(30).run()
    assert not app.exception
    assert [m.value for m in app.metric] != antes

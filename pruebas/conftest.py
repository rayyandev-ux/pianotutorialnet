import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def particion():
    from util import ruta_datos
    import pandas as pd
    f = ruta_datos() / 'particion.csv'
    if not f.exists():
        pytest.skip('falta correr python -m datos.preparar')
    return pd.read_csv(f)

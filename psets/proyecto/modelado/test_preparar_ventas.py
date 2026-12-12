"""Comprueba que el objetivo agregado coincide con la unidad del servicio."""

import pandas as pd

from modelado.preparar_ventas import preparar


def test_agrega_productos_por_fecha_tienda_categoria(tmp_path):
    origen = tmp_path / "productos.csv"
    destino = tmp_path / "categorias.csv"
    pd.DataFrame([
        {"DATE": "2016-04-01", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 2},
        {"DATE": "2016-04-01", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 3},
        {"DATE": "2016-04-01", "STORE_ID": "CA_1", "CAT_ID": "HOBBIES", "UNITS": 1},
    ]).to_csv(origen, index=False)
    salida = preparar(origen, destino)
    assert len(salida) == 2
    assert salida.loc[salida.CAT_ID.eq("FOODS"), "UNITS"].iloc[0] == 5
    assert destino.is_file()

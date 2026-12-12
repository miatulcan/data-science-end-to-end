"""Pruebas de los resúmenes de monitoreo del pronóstico Walmart."""

import pandas as pd
import pytest

from monitoreo.desempeno import (
    mae_por_categoria,
    mae_por_categoria_y_semana,
    mae_por_semana,
    metricas_tempranas,
    preparar_predicciones,
)


# Aplana dos predicciones de versiones distintas para verificar claves y semanas.
def crear_predicciones():
    registros = pd.DataFrame(
        [
            {
                "id_prediccion": "p1",
                "momento": "2016-04-04T00:00:00+00:00",
                "version_modelo": "1",
                "entrada": {
                    "DATE": "2016-04-04",
                    "STORE_ID": "CA_1",
                    "CAT_ID": "FOODS",
                },
                "salida": {"unidades_estimadas": 1.0},
            },
            {
                "id_prediccion": "p2",
                "momento": "2016-04-05T00:00:00+00:00",
                "version_modelo": "2",
                "entrada": {
                    "DATE": "2016-04-05",
                    "STORE_ID": "CA_1",
                    "CAT_ID": "FOODS",
                },
                "salida": {"unidades_estimadas": 0.0},
            },
            {
                "id_prediccion": "p3",
                "momento": "2016-04-11T00:00:00+00:00",
                "version_modelo": "1",
                "entrada": {
                    "DATE": "2016-04-11",
                    "STORE_ID": "CA_1",
                    "CAT_ID": "FOODS",
                },
                "salida": {"unidades_estimadas": 3.0},
            },
        ]
    )
    return preparar_predicciones(registros)


# Comprueba que las señales tempranas agrupan por semana y por versión.
def test_metricas_tempranas_resumen_pronosticos():
    predicciones = crear_predicciones()
    resumen = metricas_tempranas(predicciones)
    assert resumen.loc[(pd.Timestamp("2016-04-04").date(), "1"), "predicciones"] == 1
    assert resumen.loc[(pd.Timestamp("2016-04-04").date(), "2"), "porcentaje_ceros"] == 100
    assert resumen.loc[
        (pd.Timestamp("2016-04-04").date(), "1"), "porcentaje_combinaciones_nuevas"
    ] == 100
    assert resumen.loc[
        (pd.Timestamp("2016-04-11").date(), "1"), "porcentaje_combinaciones_nuevas"
    ] == 0


# Comprueba que la verdad se une por fecha, tienda y categoría al calcular MAE.
def test_mae_se_calcula_por_semana_y_version():
    predicciones = crear_predicciones()
    verdad = pd.DataFrame(
        [
            {"DATE": "2016-04-04", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 2.0},
            {"DATE": "2016-04-05", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 3.0},
            {"DATE": "2016-04-11", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 4.0},
        ]
    )
    resumen = mae_por_semana(predicciones, verdad)
    assert resumen.loc[(pd.Timestamp("2016-04-04").date(), "1"), "mae"] == 1.0
    assert resumen.loc[(pd.Timestamp("2016-04-04").date(), "2"), "mae"] == 3.0
    grupos = mae_por_categoria(predicciones, verdad, minimo=1)
    assert grupos.loc[("1", "FOODS"), "casos"] == 2
    assert grupos.loc[("1", "FOODS"), "mae"] == 1.0
    semanal = mae_por_categoria_y_semana(predicciones, verdad, minimo=1)
    assert semanal.loc[(pd.Timestamp("2016-04-04").date(), "1", "FOODS"), "casos"] == 1
    assert semanal.loc[(pd.Timestamp("2016-04-11").date(), "1", "FOODS"), "mae"] == 1.0
    assert mae_por_categoria_y_semana(predicciones, verdad, minimo=2).empty


def test_mae_rechaza_ventas_sin_agregar():
    predicciones = crear_predicciones()
    verdad = pd.DataFrame([
        {"DATE": "2016-04-04", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 1},
        {"DATE": "2016-04-04", "STORE_ID": "CA_1", "CAT_ID": "FOODS", "UNITS": 2},
    ])
    with pytest.raises(pd.errors.MergeError):
        mae_por_semana(predicciones, verdad)

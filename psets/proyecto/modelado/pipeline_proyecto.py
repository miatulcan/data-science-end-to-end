"""Features y preparación del pronóstico Walmart para entrenamiento y servicio."""

from datetime import date

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OBJETIVO = "UNITS"
NUMERICAS = ["YEAR", "D_NUM"]
CATEGORICAS = ["tienda_categoria"]
YA_LISTAS = ["es_fin_de_semana", "dia_sin", "dia_cos"]
COLUMNAS_MODELO = NUMERICAS + CATEGORICAS + YA_LISTAS
FECHA_INICIAL_D_NUM = pd.Timestamp("2011-01-28")


# Calcula las mismas columnas temporales y categóricas usadas por el modelo Walmart.
def crear_features_prediccion(fecha: date, id_tienda: str, id_categoria: str) -> pd.DataFrame:
    fecha_dia = pd.Timestamp(fecha).normalize()
    dia_semana = fecha_dia.dayofweek

    return pd.DataFrame(
        [
            {
                "YEAR": fecha_dia.year,
                "D_NUM": (fecha_dia - FECHA_INICIAL_D_NUM).days,
                "tienda_categoria": f"{id_tienda}__{id_categoria}",
                "es_fin_de_semana": int(dia_semana >= 5),
                "dia_sin": np.sin(2 * np.pi * dia_semana / 7),
                "dia_cos": np.cos(2 * np.pi * dia_semana / 7),
            }
        ],
        columns=COLUMNAS_MODELO,
    )


# Construye el preprocesamiento idéntico al pipeline de la Semana 9.
def construir_preparacion() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numericas",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="median")),
                        ("escalar", StandardScaler()),
                    ]
                ),
                NUMERICAS,
            ),
            (
                "categoricas",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        (
                            "codificar",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                CATEGORICAS,
            ),
            ("ya_listas", "passthrough", YA_LISTAS),
        ],
        remainder="drop",
    )

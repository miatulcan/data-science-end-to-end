"""Simula deriva para calibrar una referencia provisional del proyecto Walmart.

El proyecto no conserva el conjunto de entrenamiento ni datos de ventas de
prueba. Por eso las ventanas de este ejercicio son sintéticas y se generan
con las estadísticas y categorías que quedaron dentro del pipeline guardado.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import crear_features_prediccion
from monitoreo.deriva import (
    MonitorDeriva,
    proporciones_categoricas,
    proporciones_numericas,
)

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ_PROYECTO / "servicio" / "modelo.joblib"
RUTA_REFERENCIA = Path(__file__).resolve().parent / "referencia_deriva.json"
FECHA_INICIAL_D_NUM = pd.Timestamp("2011-01-28")
TAMANO_VENTANA = 300
TAMANO_REFERENCIA = 6000
NUMERO_VENTANAS = 200
MAE_REFERENCIA = 1.3956


# Genera entradas sintéticas con el centro y escala del pipeline entrenado.
def crear_ventana_sintetica(
    semilla: int,
    categorias: list[str],
    media_d_num: float,
    escala_d_num: float,
    cantidad: int = TAMANO_VENTANA,
) -> pd.DataFrame:
    generador = np.random.default_rng(semilla)
    d_num = np.rint(
        generador.normal(media_d_num, escala_d_num, size=cantidad)
    ).astype(int)
    d_num = np.maximum(d_num, 0)
    combinaciones = generador.choice(categorias, size=cantidad, replace=True)
    return pd.DataFrame(
        {"D_NUM": d_num, "tienda_categoria": combinaciones}
    )


# Ajusta distribuciones de referencia a una muestra sintética de mayor tamaño.
def crear_referencia(
    datos: pd.DataFrame, categorias: list[str]
) -> dict:
    cortes = np.quantile(datos["D_NUM"], np.linspace(0, 1, 11))[1:-1]
    return {
        "D_NUM": {
            "cortes": [float(corte) for corte in cortes],
            "proporciones": proporciones_numericas(
                datos["D_NUM"].tolist(), cortes
            ).tolist(),
        },
        "tienda_categoria": {
            "categorias": categorias,
            "proporciones": proporciones_categoricas(
                datos["tienda_categoria"].tolist(), categorias
            ).tolist(),
        },
    }


# Calcula el PSI de una ventana sin activar el monitor del servicio.
def medir_ventana(datos: pd.DataFrame, referencia: dict, umbral: float) -> dict:
    monitor = MonitorDeriva(
        referencia, ventana=len(datos), umbral=umbral
    )
    for d_num, combinacion in datos[
        ["D_NUM", "tienda_categoria"]
    ].itertuples(index=False, name=None):
        monitor.registrar(float(d_num), str(combinacion))
    return monitor.estado()


# Calcula MAE sintético con predicciones reales y un desplazamiento de verdad controlado.
def calcular_mae_sintetico(
    datos: pd.DataFrame, modelo: Pipeline, desplazamiento: float
) -> float:
    caracteristicas = []
    for d_num, combinacion in datos[
        ["D_NUM", "tienda_categoria"]
    ].itertuples(index=False, name=None):
        tienda, categoria = str(combinacion).split("__", maxsplit=1)
        fecha = FECHA_INICIAL_D_NUM + pd.Timedelta(days=int(d_num))
        caracteristicas.append(
            crear_features_prediccion(fecha.date(), tienda, categoria)
        )
    entradas = pd.concat(caracteristicas, ignore_index=True)
    predicciones = modelo.predict(entradas)
    ventas_sinteticas = predicciones + desplazamiento
    return float(mean_absolute_error(ventas_sinteticas, predicciones))


# Calibra el umbral y escribe la tabla de escenarios y la referencia del servicio.
def main() -> None:
    modelo = joblib.load(RUTA_MODELO)
    preparador = modelo.named_steps["preparar"]
    escalador = preparador.named_transformers_["numericas"].named_steps[
        "escalar"
    ]
    codificador = preparador.named_transformers_["categoricas"].named_steps[
        "codificar"
    ]
    categorias = codificador.categories_[0].tolist()
    media_d_num = float(escalador.mean_[1])
    escala_d_num = float(escalador.scale_[1])

    historial_sintetico = crear_ventana_sintetica(
        14,
        categorias,
        media_d_num,
        escala_d_num,
        cantidad=TAMANO_REFERENCIA,
    )
    referencia = crear_referencia(historial_sintetico, categorias)
    ventanas_normales = [
        crear_ventana_sintetica(
            semilla,
            categorias,
            media_d_num,
            escala_d_num,
        )
        for semilla in range(NUMERO_VENTANAS)
    ]
    medidas_normales = [
        medir_ventana(datos, referencia, umbral=0.0)
        for datos in ventanas_normales
    ]
    psi_maximos_normales = [
        max(medida["psi"].values()) for medida in medidas_normales
    ]
    umbral = round(
        float(np.percentile(psi_maximos_normales, 95)), 4
    )

    ventanas_feriado = []
    for semilla in range(NUMERO_VENTANAS):
        datos = crear_ventana_sintetica(
            1000 + semilla,
            categorias,
            media_d_num,
            escala_d_num,
        )
        datos["D_NUM"] += 365
        datos.loc[datos.index % 3 == 0, "tienda_categoria"] = (
            "CA_99__NEW_CATEGORY"
        )
        ventanas_feriado.append(datos)
    medidas_feriado = [
        medir_ventana(datos, referencia, umbral)
        for datos in ventanas_feriado
    ]

    ventana_normal = ventanas_normales[0]
    ventana_datos = ventanas_feriado[0]
    ventana_conceptual = ventana_normal.copy()
    escenarios = [
        (
            "Normal",
            ventana_normal,
            MAE_REFERENCIA,
        ),
        (
            "Deriva de datos",
            ventana_datos,
            MAE_REFERENCIA,
        ),
        (
            "Deriva conceptual",
            ventana_conceptual,
            2.0,
        ),
    ]
    filas = []
    for nombre, datos, desplazamiento in escenarios:
        medida = medir_ventana(datos, referencia, umbral)
        filas.append(
            {
                "escenario": nombre,
                "psi_D_NUM": medida["psi"]["D_NUM"],
                "psi_tienda_categoria": medida["psi"]["tienda_categoria"],
                "mae_sintetico": round(
                    calcular_mae_sintetico(datos, modelo, desplazamiento), 4
                ),
                "alerta": medida["alerta"],
            }
        )

    tasa_falsas_alarmas = float(
        np.mean(np.array(psi_maximos_normales) > umbral)
    )
    tasa_deteccion = float(
        np.mean(
            [
                max(medida["psi"].values()) > umbral
                for medida in medidas_feriado
            ]
        )
    )
    referencia["ventana"] = TAMANO_VENTANA
    referencia["umbral"] = umbral
    referencia["calibracion_sintetica"] = {
        "ventanas_normales": NUMERO_VENTANAS,
        "percentil_95_psi_maximo_normal": umbral,
        "tasa_falsas_alarmas_normal": round(tasa_falsas_alarmas, 4),
        "tasa_deteccion_deriva_datos": round(tasa_deteccion, 4),
        "advertencia": "Referencia sintética; no sustituye datos de entrenamiento.",
    }
    RUTA_REFERENCIA.write_text(
        json.dumps(referencia, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Escenarios de deriva (entradas y etiquetas sintéticas):")
    print(pd.DataFrame(filas).to_string(index=False))
    print(
        f"Umbral PSI: {umbral:.4f}; falsas alarmas normales: "
        f"{tasa_falsas_alarmas:.1%}; detección de deriva de datos: "
        f"{tasa_deteccion:.1%}"
    )
    print(f"Referencia guardada en: {RUTA_REFERENCIA}")


if __name__ == "__main__":
    main()

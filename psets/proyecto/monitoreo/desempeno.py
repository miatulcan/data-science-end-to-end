"""Resume pronósticos por semana y versión, y calcula MAE cuando hay verdad."""

import argparse
from pathlib import Path

import pandas as pd

RUTA_REGISTRO = Path(__file__).resolve().parent / "predicciones.jsonl"
CLAVES_UNION = ["DATE", "STORE_ID", "CAT_ID"]


# Aplana el registro JSONL y deriva la semana de cada pronóstico.
def preparar_predicciones(registros: pd.DataFrame) -> pd.DataFrame:
    columnas_requeridas = {"id_prediccion", "momento", "version_modelo", "entrada", "salida"}
    faltantes = columnas_requeridas - set(registros.columns)
    if faltantes:
        raise ValueError(f"Faltan campos en el registro: {sorted(faltantes)}")

    entradas = pd.json_normalize(registros["entrada"])
    salidas = pd.json_normalize(registros["salida"])
    columnas = registros[["id_prediccion", "momento", "version_modelo"]].reset_index(drop=True)
    datos = pd.concat([columnas, entradas, salidas], axis=1)
    datos["DATE"] = pd.to_datetime(datos["DATE"]).dt.strftime("%Y-%m-%d")
    datos["fecha"] = pd.to_datetime(datos["DATE"])
    datos["semana"] = datos["fecha"].dt.to_period("W").dt.start_time.dt.date
    datos["version_modelo"] = datos["version_modelo"].astype(str)
    return datos


# Calcula señales tempranas a partir de la distribución de los pronósticos.
def metricas_tempranas(predicciones: pd.DataFrame) -> pd.DataFrame:
    datos = predicciones.copy()
    datos["es_cero"] = datos["unidades_estimadas"].eq(0)
    datos["es_negativa"] = datos["unidades_estimadas"].lt(0)
    datos["combinacion_nueva"] = False
    datos["tienda_categoria"] = (
        datos["STORE_ID"].astype(str) + "|" + datos["CAT_ID"].astype(str)
    )
    combinaciones_previas: set[str] = set()
    for _, grupo_semana in datos.groupby("semana", sort=True):
        indices = grupo_semana.index
        datos.loc[indices, "combinacion_nueva"] = ~grupo_semana[
            "tienda_categoria"
        ].isin(combinaciones_previas)
        combinaciones_previas.update(grupo_semana["tienda_categoria"].astype(str))

    return (
        datos.groupby(["semana", "version_modelo"])
        .agg(
            predicciones=("id_prediccion", "size"),
            media_pronosticada=("unidades_estimadas", "mean"),
            porcentaje_ceros=("es_cero", "mean"),
            porcentaje_negativos=("es_negativa", "mean"),
            porcentaje_combinaciones_nuevas=("combinacion_nueva", "mean"),
        )
        .assign(
            porcentaje_ceros=lambda tabla: (tabla["porcentaje_ceros"] * 100).round(2),
            porcentaje_negativos=lambda tabla: (
                tabla["porcentaje_negativos"] * 100
            ).round(2),
            porcentaje_combinaciones_nuevas=lambda tabla: (
                tabla["porcentaje_combinaciones_nuevas"] * 100
            ).round(2),
            media_pronosticada=lambda tabla: tabla["media_pronosticada"].round(3),
        )
    )


# Une la verdad del negocio por fecha/tienda/categoría y calcula el MAE.
def mae_por_semana(
    predicciones: pd.DataFrame, verdad: pd.DataFrame
) -> pd.DataFrame:
    columnas_verdad = set(CLAVES_UNION + ["UNITS"])
    faltantes = columnas_verdad - set(verdad.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en la verdad: {sorted(faltantes)}")

    datos_verdad = verdad[CLAVES_UNION + ["UNITS"]].copy()
    datos_verdad["DATE"] = pd.to_datetime(datos_verdad["DATE"]).dt.strftime("%Y-%m-%d")
    datos_verdad = datos_verdad.rename(columns={"UNITS": "unidades_reales"})
    unidos = predicciones.merge(
        datos_verdad,
        on=CLAVES_UNION,
        how="inner",
        validate="many_to_one",
    )
    if unidos.empty:
        raise ValueError("No hay pronósticos que coincidan con las filas de verdad.")

    unidos["error_absoluto"] = (
        unidos["unidades_estimadas"] - unidos["unidades_reales"]
    ).abs()
    return (
        unidos.groupby(["semana", "version_modelo"])
        .agg(
            predicciones_evaluadas=("error_absoluto", "size"),
            mae=("error_absoluto", "mean"),
        )
        .assign(mae=lambda tabla: tabla["mae"].round(4))
    )


def mae_por_categoria(
    predicciones: pd.DataFrame, verdad: pd.DataFrame, minimo: int = 30
) -> pd.DataFrame:
    """MAE por categoría, con un mínimo explícito de observaciones evaluadas."""
    columnas = CLAVES_UNION + ["UNITS"]
    if not set(columnas).issubset(verdad.columns):
        raise ValueError(f"La verdad requiere {columnas}")
    datos_verdad = verdad[columnas].copy()
    datos_verdad["DATE"] = pd.to_datetime(datos_verdad["DATE"]).dt.strftime("%Y-%m-%d")
    unidos = predicciones.merge(datos_verdad, on=CLAVES_UNION, validate="many_to_one")
    unidos["error_absoluto"] = (unidos["unidades_estimadas"] - unidos["UNITS"]).abs()
    resumen = unidos.groupby(["version_modelo", "CAT_ID"]).agg(
        casos=("error_absoluto", "size"), mae=("error_absoluto", "mean")
    )
    return resumen[resumen.casos >= minimo].assign(mae=lambda t: t.mae.round(4))


def mae_por_categoria_y_semana(
    predicciones: pd.DataFrame, verdad: pd.DataFrame, minimo: int = 30
) -> pd.DataFrame:
    """Calcula el MAE semanal por categoría cuando hay suficientes casos."""
    columnas = CLAVES_UNION + ["UNITS"]
    if not set(columnas).issubset(verdad.columns):
        raise ValueError(f"La verdad requiere {columnas}")
    datos_verdad = verdad[columnas].copy()
    datos_verdad["DATE"] = pd.to_datetime(datos_verdad["DATE"]).dt.strftime("%Y-%m-%d")
    unidos = predicciones.merge(datos_verdad, on=CLAVES_UNION, validate="many_to_one")
    unidos["error_absoluto"] = (unidos["unidades_estimadas"] - unidos["UNITS"]).abs()
    resumen = unidos.groupby(["semana", "version_modelo", "CAT_ID"]).agg(
        casos=("error_absoluto", "size"), mae=("error_absoluto", "mean")
    )
    return resumen[resumen.casos >= minimo].assign(mae=lambda t: t.mae.round(4))


# Lee el registro y muestra métricas tempranas y, opcionalmente, MAE observado.
def main() -> None:
    analizador = argparse.ArgumentParser()
    analizador.add_argument(
        "--predicciones",
        type=Path,
        default=RUTA_REGISTRO,
        help="Ruta al archivo JSONL de predicciones",
    )
    analizador.add_argument(
        "--verdad",
        type=Path,
        help="CSV con DATE, STORE_ID, CAT_ID y UNITS ya observados",
    )
    argumentos = analizador.parse_args()
    if not argumentos.predicciones.is_file():
        analizador.error(f"No existe el registro: {argumentos.predicciones}")

    registros = pd.read_json(argumentos.predicciones, lines=True)
    predicciones = preparar_predicciones(registros)
    print("Métricas tempranas por semana y versión:")
    print(metricas_tempranas(predicciones).to_string())

    if argumentos.verdad is None:
        print(
            "\nAún no se calculó MAE: proporciona --verdad cuando las ventas reales "
            "estén disponibles."
        )
        return

    verdad = pd.read_csv(argumentos.verdad)
    print("\nMAE por semana y versión:")
    print(mae_por_semana(predicciones, verdad).to_string())
    print("\nMAE por categoría (mínimo 30 casos):")
    print(mae_por_categoria(predicciones, verdad).to_string())
    print("\nMAE por categoría y semana (mínimo 30 casos):")
    print(mae_por_categoria_y_semana(predicciones, verdad).to_string())


if __name__ == "__main__":
    main()

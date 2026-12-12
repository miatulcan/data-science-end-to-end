"""Agrega ventas por fecha, tienda y categoría para el objetivo del servicio.

Ejecutar desde la raíz: python -m psets.proyecto.modelado.preparar_ventas
El CSV resultante se guarda bajo data/processed y no se sube a Git.
"""

from pathlib import Path

import pandas as pd


RAIZ = Path(__file__).resolve().parents[3]
ORIGEN = RAIZ / "data" / "processed" / "obt_sales.csv"
DESTINO = RAIZ / "data" / "processed" / "ventas_categoria_diaria.csv"
CLAVES = ["DATE", "STORE_ID", "CAT_ID"]


def preparar(origen: Path = ORIGEN, destino: Path = DESTINO) -> pd.DataFrame:
    if not origen.is_file():
        raise FileNotFoundError(f"Faltan las ventas históricas: {origen}")

    parciales = []
    for bloque in pd.read_csv(
        origen,
        usecols=CLAVES + ["UNITS"],
        dtype={"DATE": "string", "STORE_ID": "string", "CAT_ID": "string", "UNITS": "float64"},
        chunksize=300_000,
    ):
        if bloque[CLAVES + ["UNITS"]].isna().any().any():
            raise ValueError("Hay claves o unidades faltantes en las ventas")
        parciales.append(bloque.groupby(CLAVES, sort=False, observed=True)["UNITS"].sum())

    if not parciales:
        raise ValueError("El archivo de ventas está vacío")
    ventas = pd.concat(parciales).groupby(level=CLAVES, sort=False).sum().reset_index()
    ventas = ventas.sort_values(CLAVES).reset_index(drop=True)
    if ventas.duplicated(CLAVES).any():
        raise AssertionError("La verdad debe tener una fila por fecha, tienda y categoría")
    destino.parent.mkdir(parents=True, exist_ok=True)
    ventas.to_csv(destino, index=False)
    print(f"{len(ventas)} filas; {ventas.DATE.min()} a {ventas.DATE.max()}; {destino}")
    return ventas


if __name__ == "__main__":
    preparar()

"""Compara la ventana de solicitudes con una referencia de entrada."""

import threading
from collections.abc import Sequence

import numpy as np

MINIMO = 0.0001


# Calcula las proporciones numéricas usando los cortes de la referencia.
def proporciones_numericas(
    valores: Sequence[float | None], cortes: Sequence[float]
) -> np.ndarray:
    valores_validos = [
        float(valor)
        for valor in valores
        if valor is not None and not np.isnan(valor)
    ]
    if not valores_validos:
        return np.zeros(len(cortes) + 1)

    limites = [-np.inf, *cortes, np.inf]
    conteos, _ = np.histogram(valores_validos, bins=limites)
    return conteos / len(valores_validos)


# Calcula la proporción de cada combinación, incluyendo desconocidas en el total.
def proporciones_categoricas(
    valores: Sequence[str], categorias: Sequence[str]
) -> np.ndarray:
    if len(valores) == 0:
        return np.zeros(len(categorias))

    return np.array(
        [
            sum(valor == categoria for valor in valores) / len(valores)
            for categoria in categorias
        ],
        dtype=float,
    )


# Calcula el PSI y limita las proporciones para evitar logaritmos de cero.
def calcular_psi(
    referencia: Sequence[float], actual: Sequence[float]
) -> float:
    referencia_segura = np.clip(referencia, MINIMO, None)
    actual_segura = np.clip(actual, MINIMO, None)
    return float(
        np.sum(
            (actual_segura - referencia_segura)
            * np.log(actual_segura / referencia_segura)
        )
    )


class MonitorDeriva:
    """Guarda una ventana de solicitudes y reporta cambios en dos features."""

    # Valida el tamaño de ventana y conserva la referencia y el umbral.
    def __init__(
        self, referencia: dict, ventana: int = 300, umbral: float = 0.15
    ) -> None:
        if ventana < 1:
            raise ValueError("La ventana debe contener al menos una solicitud.")
        if umbral < 0:
            raise ValueError("El umbral no puede ser negativo.")
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.dia_semana: list[float] = []
        self.tienda_categoria: list[str] = []
        self.bloqueo = threading.Lock()

    # Añade una predicción y conserva solo las observaciones más recientes.
    def registrar(self, dia_semana: float, tienda_categoria: str) -> None:
        with self.bloqueo:
            self.dia_semana.append(dia_semana)
            self.tienda_categoria.append(tienda_categoria)
            self.dia_semana = self.dia_semana[-self.ventana :]
            self.tienda_categoria = self.tienda_categoria[-self.ventana :]

    # Calcula ambos PSI e informa si la ventana completa supera el umbral.
    def estado(self) -> dict:
        with self.bloqueo:
            valores_dia_semana = list(self.dia_semana)
            valores_combinacion = list(self.tienda_categoria)

        if not valores_dia_semana:
            return {
                "observaciones": 0,
                "psi": {},
                "alerta": False,
                "umbral": self.umbral,
            }

        referencia_dia_semana = self.referencia["dia_semana"]
        referencia_combinacion = self.referencia["tienda_categoria"]
        resultados = {
            "dia_semana": round(
                calcular_psi(
                    referencia_dia_semana["proporciones"],
                    proporciones_numericas(
                        valores_dia_semana, referencia_dia_semana["cortes"]
                    ),
                ),
                4,
            ),
            "tienda_categoria": round(
                calcular_psi(
                    referencia_combinacion["proporciones"],
                    proporciones_categoricas(
                        valores_combinacion,
                        referencia_combinacion["categorias"],
                    ),
                ),
                4,
            ),
        }
        alerta = len(valores_dia_semana) == self.ventana and any(
            valor > self.umbral for valor in resultados.values()
        )
        return {
            "observaciones": len(valores_dia_semana),
            "psi": resultados,
            "alerta": alerta,
            "umbral": self.umbral,
        }

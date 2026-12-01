"""El monitor de deriva de datos del servicio.

Guarda los ultimos `ventana` viajes que recibio el servicio y compara la
distribucion de distancia_km y de zona_origen con la de entrenamiento
(referencia_deriva.json), con el PSI del notebook del Ejercicio 1.

Despues de resolver, corre python comprobar.py hasta que los cinco pasos
digan OK, y despues python simular_semanas.py.
"""

import numpy as np

MINIMO = 0.0001


# Calcula las proporciones numéricas y conserva casillas vacías cuando no hay datos.
def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla. `cortes` son los limites
    interiores: con 9 cortes hay 10 casillas, la primera hasta el primer
    corte y la ultima desde el ultimo, abiertas. Los None no cuentan."""
    valores_validos = [valor for valor in valores if valor is not None]
    cantidad_casillas = len(cortes) + 1
    if not valores_validos:
        return np.zeros(cantidad_casillas)

    limites = [-np.inf, *cortes, np.inf]
    conteos, _ = np.histogram(valores_validos, bins=limites)
    return conteos / len(valores_validos)


# Calcula la proporción de cada categoría usando todos los valores como denominador.
def proporciones_categoricas(valores, categorias):
    """Proporcion de los valores en cada categoria, en el orden de
    `categorias`. Un valor que no esta en `categorias` no cuenta en ninguna
    casilla, pero si en el total."""
    if len(valores) == 0:
        return np.zeros(len(categorias))

    cantidad_total = len(valores)
    return np.array(
        [sum(valor == categoria for valor in valores) / cantidad_total
         for categoria in categorias]
    )


# Compara dos distribuciones con el índice PSI y evita logaritmos de cero.
def psi(referencia, actual):
    """El PSI entre dos listas de proporciones, con MINIMO en las casillas
    vacias, como en el notebook."""
    referencia_segura = np.clip(referencia, MINIMO, None)
    actual_segura = np.clip(actual, MINIMO, None)
    return float(
        np.sum(
            (actual_segura - referencia_segura)
            * np.log(actual_segura / referencia_segura)
        )
    )


class MonitorDeDeriva:
    # Conserva la referencia, el tamaño de ventana y el umbral de alerta.
    def __init__(self, referencia, ventana=300, umbral=0.15):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.distancias = []
        self.zonas = []

    # Añade un viaje y descarta las observaciones que exceden la ventana.
    def registrar(self, viaje):
        """Agrega un viaje (un diccionario con distancia_km y zona_origen) y
        deja solo los ultimos `ventana`."""
        self.distancias.append(viaje.get("distancia_km"))
        self.zonas.append(viaje.get("zona_origen"))
        if len(self.distancias) > self.ventana:
            if self.ventana <= 0:
                self.distancias.clear()
                self.zonas.clear()
            else:
                self.distancias = self.distancias[-self.ventana:]
                self.zonas = self.zonas[-self.ventana:]

    # Calcula PSI para la ventana actual y alerta solo cuando está completa.
    def estado(self):
        """Un diccionario con "viajes_en_ventana", "psi" (un diccionario con
        el PSI de distancia_km y de zona_origen, redondeado a 4 decimales) y
        "alerta": True solo si la ventana esta llena y alguno de los dos PSI
        es mayor que el umbral. Con la ventana vacia, "psi" es un diccionario
        vacio."""
        if not self.zonas:
            return {"viajes_en_ventana": 0, "psi": {}, "alerta": False}

        referencia_distancia = self.referencia["distancia_km"]
        referencia_zona = self.referencia["zona_origen"]
        psi_distancia = psi(
            referencia_distancia["proporciones"],
            proporciones_numericas(
                self.distancias, referencia_distancia["cortes"]
            ),
        )
        psi_zona = psi(
            referencia_zona["proporciones"],
            proporciones_categoricas(
                self.zonas, referencia_zona["categorias"]
            ),
        )
        resultados = {
            "distancia_km": round(psi_distancia, 4),
            "zona_origen": round(psi_zona, 4),
        }
        alerta = len(self.zonas) >= self.ventana and any(
            valor > self.umbral for valor in resultados.values()
        )
        return {
            "viajes_en_ventana": len(self.zonas),
            "psi": resultados,
            "alerta": alerta,
        }

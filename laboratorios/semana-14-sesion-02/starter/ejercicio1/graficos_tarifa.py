"""Ejercicio 1: los resultados de noviembre, para dos audiencias.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, y si el viaje tenia tarifa fija. Este script calcula el resumen por
semana y dibuja dos graficos con los mismos datos: uno para el equipo de
datos (grafico_tecnico.png) y otro para la gerencia (grafico_ejecutivo.png).

    python graficos_tarifa.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAE_PRUEBA = 1.17

viajes = pd.read_csv("tarifas_noviembre.csv")
viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
viajes["diferencia"] = viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]
viajes["pago_supera_20"] = viajes["tarifa_cobrada"] > 1.2 * viajes["tarifa_estimada"]

resumen = viajes.groupby("semana").agg(
    viajes=("error", "size"),
    mae=("error", "mean"),
    pagan_20_mas=("pago_supera_20", "mean"),
    diferencia=("diferencia", "mean"),
).round(3)
print(resumen.to_string())

# El grafico tecnico: el MAE por semana, separado por tipo de tarifa, con
# el MAE de prueba como referencia.
por_tipo = viajes.groupby(["semana", "es_tarifa_fija"])["error"].mean().unstack()
por_tipo.columns = ["Taximetro", "Tarifa fija"]
figura, eje = plt.subplots(figsize=(7, 4))
por_tipo.plot(kind="bar", ax=eje)
eje.axhline(
    MAE_PRUEBA,
    linestyle="--",
    color="black",
    label=f"MAE de prueba ({MAE_PRUEBA:.2f} dólares)",
)
eje.legend(title="Tipo de tarifa")
eje.set_title("Error absoluto medio por semana y tipo de tarifa")
eje.set_xlabel("Semana de noviembre")
eje.set_ylabel("MAE (dólares)")
figura.tight_layout()
figura.savefig("grafico_tecnico.png", dpi=150)

# El grafico ejecutivo: una sola serie, con el mensaje en el titulo.
figura, eje = plt.subplots(figsize=(7, 4))
colores = ["#4c78a8"] * len(resumen)
colores[-2:] = ["#f58518", "#e45756"]
barras = eje.bar(
    resumen.index,
    resumen["pagan_20_mas"] * 100,
    color=colores,
)
eje.bar_label(barras, fmt="%.1f%%", padding=3)
eje.set_title("Casi la mitad de los viajes superó la tarifa estimada")
eje.set_xlabel("Semana de noviembre")
eje.set_ylabel("Viajes que pagaron >20% extra (%)")
figura.tight_layout()
figura.savefig("grafico_ejecutivo.png", dpi=150)
print("Graficos guardados: grafico_tecnico.png y grafico_ejecutivo.png")

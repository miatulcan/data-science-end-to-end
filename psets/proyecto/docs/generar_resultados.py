"""Genera las dos diapositivas PDF de la Semana 14, Sesión 2."""

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas


CARPETA = Path(__file__).resolve().parent
ANCHO, ALTO = 960, 540
AZUL = HexColor("#12263A")
TURQUESA = HexColor("#087F8C")
NARANJA = HexColor("#D9792D")
GRIS = HexColor("#576879")
FONDO = HexColor("#F4F7FA")


def texto(c, x, y, contenido, tamano=16, color=AZUL, negrita=False):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if negrita else "Helvetica", tamano)
    c.drawString(x, y, contenido)


def base(destino, etiqueta):
    c = canvas.Canvas(str(destino), pagesize=(ANCHO, ALTO))
    c.setFillColor(FONDO)
    c.rect(0, 0, ANCHO, ALTO, fill=1, stroke=0)
    c.setFillColor(AZUL)
    c.rect(0, ALTO - 12, ANCHO, 12, fill=1, stroke=0)
    texto(c, 44, 505, etiqueta.upper(), 11, TURQUESA, True)
    return c


def tarjeta(c, x, y, w, titulo, valor, detalle, color=TURQUESA):
    c.setFillColor(white)
    c.roundRect(x, y, w, 112, 12, fill=1, stroke=0)
    texto(c, x + 20, y + 84, titulo, 12, GRIS, True)
    texto(c, x + 20, y + 46, valor, 29, color, True)
    texto(c, x + 20, y + 22, detalle, 11, GRIS)


def tecnica():
    c = base(CARPETA / "resultados_tecnico.pdf", "Resultados técnicos | Walmart")
    texto(c, 44, 463, "El modelo Ridge mejora la referencia por categoría", 26, AZUL, True)
    texto(c, 44, 437, "Objetivo: suma diaria de UNITS por fecha, tienda y categoría", 14, GRIS)
    tarjeta(c, 44, 298, 265, "MAE en prueba - Ridge", "315.48", "unidades / categoría / día")
    tarjeta(c, 326, 298, 265, "MAE en prueba - mediana", "881.54", "mismo corte temporal", NARANJA)
    tarjeta(c, 608, 298, 308, "Monitoreo retrospectivo", "1 de 42", "semanas > 473.22; ninguna seguida")

    texto(c, 44, 260, "Validación", 15, AZUL, True)
    texto(c, 44, 237, "58 230 filas agregadas; 40 740 train, 8 730 validación, 8 760 prueba.", 12, GRIS)
    texto(c, 44, 216, "Fechas: 2011-01-29 a 2014-10-17 / 2014-10-18 a 2015-08-04 / 2015-08-05 a 2016-05-22.", 11, GRIS)
    texto(c, 44, 195, "Selección por MAE de validación: Ridge 280.59; mediana 786.45.", 12, GRIS)

    c.setFillColor(HexColor("#E6F2F3"))
    c.roundRect(44, 89, 872, 81, 10, fill=1, stroke=0)
    texto(c, 60, 145, "Brecha por grupo", 14, TURQUESA, True)
    texto(c, 60, 122, "FOODS: MAE 513.00 (2 920 casos) frente al total 315.48; investigar subestimaciones.", 12, AZUL)
    texto(c, 60, 102, "PSI de validación 0.1188: solo FOODS alerta; demanda hipotética +800 no.", 11, AZUL)

    texto(c, 44, 58, "Límite: backtest histórico, sin tráfico ni ventas observadas de producción en 2026.", 11, GRIS)
    texto(c, 44, 40, "Fuente: ventas históricas agregadas y modelado/evaluacion_temporal.json; 13 y 14 del proyecto.", 10, GRIS)
    c.save()


def ejecutiva():
    c = base(CARPETA / "resultados_ejecutivo.pdf", "Decisión de inventario | Walmart")
    texto(c, 44, 463, "El nuevo pronóstico reduce el costo estimado", 28, AZUL, True)
    texto(c, 44, 436, "por tienda y categoría en la prueba histórica", 19, AZUL)
    tarjeta(c, 44, 288, 415, "MODELO ELEGIDO", "$306", "por categoría y día evaluado")
    tarjeta(c, 477, 288, 439, "REGLA ANTERIOR", "$1,626", "por categoría y día evaluado", NARANJA)

    texto(c, 44, 252, "Recomendación", 16, TURQUESA, True)
    texto(c, 44, 227, "Usar el nuevo pronóstico en un piloto supervisado; mantener decisión humana de compra.", 13, AZUL)
    texto(c, 44, 191, "Qué necesitamos", 16, TURQUESA, True)
    texto(c, 44, 166, "Ventas cerradas y un registro de cada pronóstico para comprobar el resultado semana a semana.", 13, AZUL)
    texto(c, 44, 130, "Riesgo pendiente", 16, NARANJA, True)
    texto(c, 44, 105, "Alimentos tiene errores mayores; una predicción baja puede provocar faltantes.", 13, AZUL)

    c.setStrokeColor(HexColor("#C7D5DF"))
    c.line(44, 79, 916, 79)
    texto(c, 44, 59, "Costos ilustrativos: $2 por unidad no prevista y $0.50 por unidad excedente.", 11, GRIS)
    texto(c, 44, 40, "No son gastos observados ni una promesa de ahorro; resultados de 8 760 casos históricos.", 10, GRIS)
    c.save()


if __name__ == "__main__":
    tecnica()
    ejecutiva()
    print(CARPETA / "resultados_tecnico.pdf")
    print(CARPETA / "resultados_ejecutivo.pdf")

# Monitoreo del pronóstico Walmart

El endpoint `/metricas` informa sobre el proceso actual. Cada llamada a
`/predecir` se guarda en `monitoreo/predicciones.jsonl` con identificador,
momento, versión, fecha, tienda, categoría y pronóstico. La fecha/tienda/
categoría permite unirlo después con `UNITS`, la verdad observada.

| Métrica | Tipo | Fuente | Cuándo se conoce | Umbral de alerta |
|---|---|---|---|---|
| Disponibilidad | Sistema | `/salud` y monitor HTTP externo | Inmediato | Cualquier fallo del endpoint o `modelo_cargado: false` |
| Latencia p50/p95 | Sistema | Middleware y `/metricas` | Inmediato | p95 superior a 500 ms durante 5 minutos |
| Errores de validación (422) | Sistema/contrato | Middleware y `/metricas` | Inmediato | Más del 1% de las peticiones durante 15 minutos |
| Errores del servidor (5xx) | Sistema | Middleware y `/metricas` | Inmediato | Cualquier error sostenido; alerta si supera el 0.1% en 5 minutos |
| Combinaciones tienda-categoría nuevas | Datos/modelo, señal indirecta | Entradas del JSONL, agrupadas por semana y versión | Inmediato | Cualquier combinación no observada en el historial reciente; revisar impacto porque el codificador puede ignorar categorías nuevas |
| Porcentaje de pronósticos cero y negativos | Modelo, señal indirecta | `monitoreo/desempeno.py` desde el JSONL | Inmediato, agrupado por semana y versión | Negativos por encima de 0%; porcentaje de ceros cambia más de 10 puntos porcentuales respecto de las últimas 4 semanas |
| MAE de unidades | Modelo | Unir el JSONL con un CSV de verdad (`DATE`, `STORE_ID`, `CAT_ID`, `UNITS`) | Cuando se registran las ventas reales; no necesariamente al servir el pronóstico | Más de 1.5 veces el MAE de referencia 1.3956 (MAE > 2.0934), por semana y versión |

Las señales de combinaciones y predicciones describen entradas/salidas del
modelo, pero no prueban que sus pronósticos sean correctos. La disponibilidad,
la latencia y los errores HTTP tampoco detectan una caída de precisión si el
servicio sigue funcionando normalmente.

Para consultar las señales tempranas:

```bash
python -m monitoreo.desempeno
```

Cuando estén disponibles las ventas reales en un CSV con las columnas
indicadas, añade la ruta para calcular el MAE:

```bash
python -m monitoreo.desempeno --verdad datos/ventas_reales.csv
```

## Deriva de datos

`/deriva` compara las últimas 300 solicitudes con dos distribuciones: `D_NUM`
(día relativo al inicio del calendario) y `tienda_categoria`. El PSI se calcula
con cortes deciles para `D_NUM` y con el vocabulario de combinaciones del
codificador para la feature categórica. Una categoría nueva cuenta en el
denominador, aunque no coincida con ninguna categoría de referencia.

| Escenario sintético | PSI `D_NUM` | PSI `tienda_categoria` | MAE simulado (unidades) | Alerta |
|---|---:|---:|---:|---|
| Ventana normal | 0.0294 | 0.1263 | 1.3956 | No |
| Deriva de datos: fechas posteriores y combinaciones nuevas | 0.5226 | 0.2378 | 1.3956 | Sí |
| Deriva conceptual: mismas entradas y cambio de ventas | 0.0294 | 0.1263 | 2.0000 | No |

El umbral provisional es PSI `0.1570`: corresponde al percentil 95 del PSI
máximo de 200 ventanas normales simuladas. En esa simulación hubo 5% de falsas
alarmas; el umbral detectó el 100% de 200 ventanas de deriva de datos
simuladas. La tabla demuestra que la alerta de entrada puede encenderse sin que
cambie el MAE y que no detecta por sí sola la deriva conceptual.

**Limitación importante:** el repositorio no incluye el conjunto original de
entrenamiento ni ventas reales de prueba. `monitoreo/simular_deriva.py` crea
features sintéticas usando la media, escala y categorías que conserva el
pipeline serializado; las categorías se muestrean uniformemente, no según sus
frecuencias reales. Los MAE de las filas de escenarios también son sintéticos:
se fija el error normal en el MAE histórico `1.3956` y se simula el cambio
conceptual con un desplazamiento de 2 unidades. No son mediciones de ventas
Walmart ni calibración apta para una alerta de producción. Hay que regenerar
la referencia con datos reales antes de usar `/deriva` para tomar decisiones.

La referencia se guarda en `monitoreo/referencia_deriva.json` y se incluye en
la imagen. Para repetir la simulación desde `psets/proyecto/`:

```bash
python -m monitoreo.simular_deriva
```

La alerta más probable es un cambio en el calendario cubierto o en la mezcla de
tiendas y categorías; una combinación nueva puede ser ignorada por el
codificador y producir un pronóstico poco fiable. Un cambio en promociones,
preferencias o disponibilidad puede modificar las ventas manteniendo iguales
las features, es decir, deriva conceptual: solo se confirma comparando las
predicciones con `UNITS` observadas. Si `/deriva` alerta pero el MAE se
mantiene, se investiga el origen del cambio y se espera la verdad antes de
reentrenar o mover el alias.

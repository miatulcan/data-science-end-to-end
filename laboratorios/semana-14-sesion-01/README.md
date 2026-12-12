# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos ocurre cuando cambia la distribución de las entradas, por ejemplo, cuando en los viajes de taxi aparecen muchos más trayectos al aeropuerto. La deriva conceptual ocurre cuando cambia la relación entre las entradas y lo que se quiere predecir, como cuando sube la tarifa por taxímetro aunque los viajes sean del mismo tipo.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Un cambio en las entradas puede anticipar problemas, aunque no siempre aumente el error; y la relación entre entradas y resultado puede cambiar sin que se muevan las entradas. El PSI ayuda a detectar cambios de distribución, mientras que el MAE contra tarifas cobradas confirma si la calidad empeoró cuando llega la verdad.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

El cambio fue la tarifa cobrada por los viajes, no las características de esos viajes: es deriva conceptual. Mirar solo las entradas no lo habría revelado; habría que comparar las predicciones con las tarifas cobradas.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI cercano a cero, pero no exactamente cero, porque una muestra de 300 viajes varía por azar. En las 200 semanas normales, el PSI máximo fue `0.1214` para distancia y `0.1091` para zona de origen.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

Esperaba que el feriado cambiara las features de aeropuerto y elevara el PSI; el MAE podía subir o bajar según si esos viajes eran más fáciles de predecir. Para el aumento de tarifa esperaba un MAE mayor, pero PSI parecido al normal, porque los viajes no cambiaban.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No. Con peso 8, el PSI subió a `0.5422` en distancia y `0.4193` en zona, pero el MAE fue `0.9440`, menor que el promedio normal `1.1639`. En esta simulación, más viajes de tarifa fija al aeropuerto hicieron el conjunto más fácil de predecir; el PSI detecta cambio en entradas, no demuestra deterioro.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría `0.15`: en la tabla produce `0%` de falsas alarmas en las 200 semanas normales y detecta `97.5%` de las 200 semanas de feriado con peso 4. Con `0.10` aparecen `4%` de falsas alarmas, y con `0.20` la detección baja a `71.5%`.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 (promedio de 10) | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% (promedio de 10) | 0.0456 | 0.0426 | 4.0505 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

El servicio no alertó después de la semana normal (PSI `0.0534` en distancia y `0.0546` en zona), sí alertó tras el feriado (`0.2580` y `0.2211`) y no alertó tras el aumento (`0.0578` y `0.0477`). No me sorprendió que no detectara el aumento: los viajes se parecían a los de referencia, aunque cambiara la tarifa cobrada.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta de MAE de la sesión pasada habría detectado el empeoramiento, porque el error observado subió a más de cuatro veces la referencia en las semanas finales. Tarda más porque necesita esperar a que se cobre la tarifa y asociarla con la predicción; el PSI se calcula al recibir los viajes.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Si el PSI alerta y el MAE aún no cambia, lo trataría como deriva de datos: investigaría la fuente y el cambio de mezcla, sin reentrenar automáticamente. Si el MAE empeora sin PSI, sospecharía deriva conceptual y revisaría la relación entre las features y la tarifa. Si ambos alertan, validaría los datos y el modelo antes de cambiarlo; si ninguno alerta, seguiría monitoreando.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

El monitor solo mira distancia y zona de origen. Una semana podría mantenerlas parecidas, pero cambiar mucho el número de pasajeros o las zonas de destino; esas features sí las usa el modelo. El PSI de este monitor no lo detectaría y el error podría empeorar, aunque habría que comprobarlo con las tarifas cobradas.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

En Walmart, una deriva de datos probable sería una mezcla distinta de tiendas y categorías. Con 300 casos reales de prueba seleccionados solo de FOODS, el PSI de tienda-categoría llegó a 4.6082 (umbral 0.1188) y el MAE fue 515.7212, frente a 284.0232 de una ventana normal consecutiva; la selección del escenario es artificial, pero las ventas son observadas. Una deriva conceptual sería un cambio de demanda para las mismas entradas: al sumar hipotéticamente 800 unidades a la verdad, el MAE subió a 702.3713 sin cambiar el PSI. Esa segunda cifra es simulada, no un hecho observado en Walmart.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Investigo si cambió el proceso de datos, la mezcla de productos o el calendario y verifico la señal en ventanas posteriores. No cambio el modelo solo por el PSI; espero ventas reales y reviso el MAE antes de decidir si corresponde reentrenar o actualizar la referencia.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Al equipo de datos: «En prueba histórica agregada por fecha, tienda y categoría, Ridge obtuvo MAE 315.4819; el PSI calibrado con 200 ventanas consecutivas de validación tiene umbral 0.1188 y debe verificarse con lotes operativos actuales». A quien paga: «La prueba histórica favorece el nuevo pronóstico para planificar inventario, pero necesitamos un piloto con ventas cerradas y revisión especial de alimentos antes de automatizar compras».

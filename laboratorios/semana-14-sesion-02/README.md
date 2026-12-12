# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que conocer quiénes escuchan, qué saben, qué necesitan decidir y qué les importa. Ajustaría el detalle y el orden a esas necesidades; evitaría la jerga o la explicaría en lenguaje claro cuando sea necesaria.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Hay que presentarlas de forma explícita, junto con los supuestos, el alcance de los datos y la incertidumbre. Así la audiencia puede interpretar el resultado sin confundir una estimación con una garantía ni una asociación con una causa.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Al equipo de datos: «En 1,156 viajes de noviembre, el MAE semanal de la tarifa pasó de `1.179` a `4.304` dólares, y separaré el resultado por tipo de tarifa para investigar la causa».

A quien paga: «En las últimas dos semanas, casi uno de cada dos viajes costó más de 20% por encima de la tarifa estimada».

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Antes del cálculo, le diría que aproximadamente 47 de cada 100 pasajeros de las últimas semanas pagaron más de 20% sobre lo estimado, una proporción más fácil de interpretar que el MAE. Los resultados fueron `47.1%` la semana del 16 y `46.4%` la del 23, frente a `2.7%` y `6.0%` en las dos primeras.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

El técnico muestra el MAE semanal, separado entre taxímetro y tarifa fija, con una línea de referencia de `1.17` dólares; tiene dos series y un eje en dólares. El ejecutivo muestra una sola serie: el porcentaje que pagó más de 20% sobre lo estimado; resalta las dos últimas semanas, pone los valores sobre las barras y usa un título con la conclusión, no el nombre de la métrica.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

El error de las tarifas se disparó en la segunda mitad de noviembre.

Se evaluaron 1,156 viajes y se calculó MAE semanal por tipo de tarifa.<br>
El MAE total pasó de `1.179` y `1.340` a `4.292` y `4.304` dólares; la referencia de prueba fue `1.17`.<br>
La separación por taxímetro y tarifa fija permite investigar qué segmentos cambiaron.<br>
El resumen no demuestra la causa ni mide viajes perdidos.

**Diapositiva ejecutiva** (para la gerente de operaciones):

En la segunda mitad de noviembre, casi la mitad de los viajes superó en 20% la tarifa estimada.

La proporción subió de `2.7–6.0%` al inicio del mes a `47.1%` y `46.4%`.<br>
En esas dos semanas, el cobro promedio fue aproximadamente `$4.23` y `$4.19` mayor que la estimación.<br>
Recomendamos revisar si cambiaron las reglas tarifarias antes de usar el pronóstico para informar precios.<br>
Necesitamos que Operaciones confirme esos cambios y apruebe la validación del ajuste.

Gráficos generados: [técnico](./starter/ejercicio1/grafico_tecnico.png) y [ejecutivo](./starter/ejercicio1/grafico_ejecutivo.png). En el técnico, taxímetro es azul, tarifa fija naranja y la referencia es una línea negra discontinua; en el ejecutivo, las primeras semanas son azules y las dos últimas se resaltan en naranja y rojo.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

La oración del paso 4 dice que la semana del 16 de noviembre el fraude no detectado y las revisiones costaron `$2,359`, `2.7` veces una semana normal. Para decidir, le faltan la recomendación, el supuesto de `$40` por fraude no detectado y la advertencia de que la semana del 23 aún no estaba madura.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

En la semana del 16 de noviembre, el fraude no detectado y las revisiones costaron `$2,359`, frente a `$867` de una semana normal. El reporte contó `55` fraudes no detectados y estimó un costo `2.7` veces mayor. Recomendamos revisar los cambios del modelo y validar un ajuste con los casos confirmados antes de promoverlo. Necesitamos que Fraude y Operaciones aprueben esa revisión prioritaria. El cálculo usa costos supuestos y no incluye la semana del 23, que todavía no estaba madura.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Lo diría en ambos: en el mensaje ejecutivo, junto al total, para que se entienda que es una estimación; en el técnico, explicaría cómo se aplicó. Si el fraude no detectado costara `$20` y no `$40`, la semana del 16 costaría `$1,259` (`55 × $20 + 53 × $3`), frente a `$507` normal: seguiría siendo unas `2.5` veces más cara. El costo incremental de cuatro semanas bajaría a `$3,008`, sin cambiar la necesidad de investigar.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: [`docs/resultados_tecnico.pdf`](../../psets/proyecto/docs/resultados_tecnico.pdf)

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: [`docs/resultados_ejecutivo.pdf`](../../psets/proyecto/docs/resultados_ejecutivo.pdf)

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

La diapositiva ejecutiva usa **$306 por categoría y día evaluado** para Ridge, frente a **$1,626** de la mediana, en los 8 760 casos del período de prueba histórico. Para traducir el error a una unidad de decisión apliqué los supuestos de $2 por unidad subestimada y $0.50 por unidad sobreestimada. Son costos ilustrativos; no son gastos observados ni una promesa de ahorro.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Ambas versiones aclaran que los resultados provienen de un **backtest histórico**, sin tráfico ni ventas observadas del servicio en producción. La técnica describe el corte temporal, el tamaño de prueba y las métricas; la ejecutiva advierte que el costo es hipotético y propone un piloto supervisado, no compras automáticas.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Apagaría la recomendación automática si el MAE por fecha, tienda y categoría superara **473.2229** (1.5 veces el MAE de prueba 315.4819) durante dos semanas con ventas cerradas seguidas, o de inmediato ante errores de datos que hagan inseguro el pronóstico. Volvería a la planificación manual mientras se investiga. Avisaría a la persona responsable del modelo, al equipo de datos y a Operaciones/Inventario. En el backtest solo una semana superó ese umbral, sin repetición consecutiva; esto no equivale a monitoreo de producción.

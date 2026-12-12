# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

El artículo distingue cinco fases: desarrollo y entrenamiento; evaluación y pruebas; despliegue y monitoreo; mantenimiento y mejora continua; y retirada. Propone retirar un modelo cuando queda obsoleto o incumple requisitos, documentar el motivo, planificar su salida de operación, tratar los datos y registros según la política de conservación y dejar evidencia para auditoría. No da un umbral operativo universal: ese criterio debe fijarse para cada uso.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. Para el pronóstico de Walmart necesito señales observables, un umbral, un período de evaluación y una respuesta predefinida. Revisaría el MAE semanal de unidades por fecha, tienda y categoría, y retiraría la recomendación automática si supera 473.2229 durante dos semanas con ventas cerradas; un fallo de datos que haga insegura la predicción justificaría detenerla de inmediato. También debo saber quién autoriza el cambio y qué proceso sustituye al modelo. El backtest histórico ya permite probar el criterio, pero todavía no hay mediciones de producción para declarar un incidente real.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

Apagaría la recomendación automática si el MAE por fecha, tienda y categoría superara 473.2229 (1.5 veces la referencia de prueba 315.4819) durante dos semanas maduras seguidas, o de inmediato ante errores de datos que vuelvan inseguro el pronóstico. Volvería a la planificación manual mientras se investiga y valida una alternativa. Avisaría a la persona responsable del modelo, al equipo de datos y a Operaciones/Inventario, que usan la predicción.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Según el criterio escrito antes de observar noviembre, esa semana corresponde **ajustar**: el MAE fue 4.292, superior al umbral de 1.755, pero solo hubo una semana sobre el umbral de daño del 25%. Apagarlo de inmediato protegería a los pasajeros de otra semana de estimaciones engañosas, aunque renunciaría a la confirmación de que el problema persiste y al servicio del modelo mientras se investiga. Esperar la segunda semana evita una retirada por una anomalía aislada, pero expone a más pasajeros al daño; por eso comunicaría la incertidumbre, vigilaría a diario y prepararía el reemplazo. La semana del 23 confirma el daño (46.4%) y activa **retirar**.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No. Al desagregar las 609 observaciones anteriores al 16, **Harlem** tiene la mayor proporción que cumple el mínimo de 30 viajes: 4 de 39 pasajeros, o 10.3%, pagaron más de 20% sobre lo estimado. Es más del doble del 4.4% total; el promedio oculta ese perjuicio concentrado. La muestra es pequeña, así que revisaría más semanas antes de atribuirle una causa o concluir que el problema es estable.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

La persona responsable debe confirmar la alerta, desactivar esa versión para nuevas estimaciones, registrar la decisión y avisar a producto, operaciones y soporte. La app debe dejar de presentar como fiable una cifra producida por ese modelo: mostrar una tarifa calculada con una regla o versión alternativa validada, claramente identificada, o indicar que no hay estimación disponible antes de solicitar el viaje. Los cobros y viajes ya iniciados requieren tratamiento aparte; el script no efectúa por sí mismo el apagado ni cambia la app.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

Al 14 de diciembre la decisión visible es **esperar**. El recall provisional de esa semana es 0.394, pero los contracargos pueden confirmarse hasta 21 días después del domingo 29 de noviembre. La semana madura el 20 de diciembre; antes de esa fecha faltan fraudes por confirmar y tanto el recall como el costo pueden cambiar. No corresponde usar esos valores provisionales para una decisión definitiva.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las tarjetas **extranjeras**: entre sus 244 pagos legítimos anteriores al cambio, aproximadamente 9.8 de cada 100 fueron enviados a revisión por error. En el total de pagos legítimos de ese período fueron aproximadamente 3.5 de cada 100. La tasa del grupo supera dos veces la total, aun cuando el desempeño agregado parezca aceptable.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

**Ajustar y revisar el proceso para tarjetas extranjeras**, sin esperar a que caiga el recall global. La tasa de falsas alarmas del grupo implica fricción y posibles rechazos injustificados para compradores legítimos; por sí sola no demuestra que retirar todo el detector sea la mejor opción. La persona responsable de fraude, junto con producto, atención al cliente y el equipo de datos, debería comparar el costo de esas revisiones con los fraudes evitados, el tamaño y estabilidad del grupo y las opciones de umbral o revisión humana. Si el perjuicio resulta inaceptable y no hay mitigación inmediata, suspendería la decisión automática para ese grupo.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Al simular el 21 de diciembre, la semana del 23 ya es madura: aparecen 82 fraudes confirmados, su recall queda en 0.402 y el costo sube de 1717 a 2056. Como supera 2 × 867 = 1734 por segunda semana consecutiva (la del 16 costó 2359), la decisión pasa de **esperar** a **retirar**. El tiempo no reparó el modelo; permitió confirmar contracargos que faltaban para juzgar el daño con datos completos.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

En la semana iniciada el 21 de diciembre de 2015, el MAE general fue 478.8084 unidades en 210 casos, por encima del límite de 473.22285 que fijé para revisar. En FOODS, el MAE de esa semana fue 845.6776 en 70 casos, también por encima del límite de revisión de 769.5021. Las dos señales justifican investigar esa semana, pero no retirar el modelo: no hubo dos semanas maduras consecutivas que cumplieran la condición de retirada. Estos datos proceden de una evaluación retrospectiva, no de la operación actual. El criterio completo está en psets/proyecto/docs/criterio_retirada.md.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

El grupo que priorizaría es FOODS. Su MAE histórico fue 513.0014 unidades, frente a 271.6781 en HOBBIES y 161.7664 en HOUSEHOLD, con 2920 casos evaluados por categoría. Si se cuentan los errores de subestimación y se asigna cero a los demás casos, el promedio en FOODS es 256.71 unidades por caso. Un pronóstico bajo de alimentos puede llevar a planificar menos inventario y afectar a clientes que buscan esos productos. No tenemos datos de existencias ni de reclamos para afirmar que hayan ocurrido faltantes; por eso la medida es revisar este grupo primero y comprobar el efecto real.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.

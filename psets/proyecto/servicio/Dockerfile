FROM python:3.11-slim

WORKDIR /app
COPY servicio/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY modelado ./modelado
COPY servicio/api.py ./servicio/api.py
COPY servicio/modelo.joblib ./servicio/modelo.joblib
COPY servicio/modelo_version.txt ./servicio/modelo_version.txt
COPY monitoreo/__init__.py ./monitoreo/__init__.py
COPY monitoreo/deriva.py ./monitoreo/deriva.py
COPY monitoreo/referencia_deriva.json ./monitoreo/referencia_deriva.json

EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]

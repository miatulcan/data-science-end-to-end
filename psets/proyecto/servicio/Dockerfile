FROM python:3.11-slim

WORKDIR /app
COPY servicio/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY modelado ./modelado
COPY servicio/api.py ./servicio/api.py
COPY servicio/modelo.joblib ./servicio/modelo.joblib

EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]

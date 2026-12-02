# One image, two services: the FastAPI scoring API and the Streamlit dashboard.
# docker-compose.yml starts one container of each from this image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install -r requirements.txt

# application code + trained model artefacts
COPY pyproject.toml .
COPY fraud_detection/ fraud_detection/
COPY api/ api/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY models/ models/
COPY reports/ reports/
COPY data/sample_transactions.csv data/
RUN pip install --no-deps . && useradd --create-home appuser
USER appuser

EXPOSE 8000 8501

# default: run the API. docker-compose overrides this for the dashboard.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

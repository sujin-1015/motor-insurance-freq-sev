# Streamlit app image. It needs only the committed reports/ files (no raw data, no model files).
#   docker build -t motor-insurance-freq-sev .
#   docker run -p 8501:8501 motor-insurance-freq-sev
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src/__init__.py src/config.py src/scenario.py src/
COPY app/streamlit_app.py app/
COPY reports/tables reports/tables
COPY reports/figures reports/figures

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health').status == 200 else 1)"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

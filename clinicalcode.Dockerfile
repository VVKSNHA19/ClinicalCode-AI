FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /workspace
COPY requirements-clinicalcode-app.txt requirements-clinicalcode-container.txt ./
RUN pip install --no-cache-dir "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-clinicalcode-container.txt
# Source is mounted read-only; no model, dataset or archive is baked into the image.
CMD ["python","-m","uvicorn","app.cc_api:app","--host","0.0.0.0","--port","8001"]

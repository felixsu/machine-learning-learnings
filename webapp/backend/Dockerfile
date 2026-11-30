FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONTENT_ROOT=/content

WORKDIR /srv
# PyTorch for Lesson 06c, from the CPU-only index: the default PyPI wheel pulls ~2 GB of CUDA.
# Its own layer, so changing requirements.txt doesn't re-download it.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app

# The lessons themselves (markdown, data, perceptron.py, mlp.py) are mounted
# read-only at /content by docker-compose.yml, so edits show up without a rebuild.
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

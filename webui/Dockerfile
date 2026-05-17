FROM python:3.11-slim

WORKDIR /app

# System deps for unstructured / langchain-community loaders
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libmagic1 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY webui/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the pipeline module (parent directory)
COPY pipeline.py ./pipeline.py

# Copy webui source
COPY webui/ ./webui/

WORKDIR /app/webui

# Persistent DB lives here
RUN mkdir -p data

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

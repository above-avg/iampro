FROM python:3.10-slim

WORKDIR /app

# Install system dependencies (build-essential for numpy/scipy if needed, though wheels exist)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default command will run ingestion followed by augmentation
CMD ["sh", "-c", "python ingest_denoise.py && python augment_dataset.py"]

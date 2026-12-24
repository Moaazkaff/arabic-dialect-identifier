FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV HF_HOME=/app/hf_cache

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

RUN python -c "from transformers import WhisperFeatureExtractor, WhisperModel; \
WhisperFeatureExtractor.from_pretrained('openai/whisper-small'); \
WhisperModel.from_pretrained('openai/whisper-small')"

COPY app.py .
COPY models/ models/

EXPOSE 7860
CMD ["python", "app.py"]
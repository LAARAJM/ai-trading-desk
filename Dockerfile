FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DATA_DIR=/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot ./bot
COPY config.yaml .

# Utilisateur sans privilèges (UID 1000 = en général ton utilisateur Ubuntu)
RUN useradd -u 1000 -m botuser && mkdir -p /data && chown botuser /data
USER botuser

CMD ["python", "-m", "bot.main"]

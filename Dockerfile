FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Train locally first (make train), then the model is baked into the image.
COPY models ./models

ENV MODEL_PATH=models/FD001_gbm.joblib
EXPOSE 8000
CMD ["uvicorn", "rul.api:app", "--host", "0.0.0.0", "--port", "8000"]

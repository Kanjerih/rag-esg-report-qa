# builds an image that already contains data/index/ (chunks.json +
# embeddings.npy) -- run `python -m src.build_index` locally BEFORE
# building this image, same pattern as baking a trained model into
# the fraud detection image.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/index/ data/index/

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

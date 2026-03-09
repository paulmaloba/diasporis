FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt

# Step 1: Install regular packages from PyPI
RUN pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn==0.24.0 \
    python-multipart==0.0.6 \
    pillow==10.1.0 \
    opencv-python-headless==4.8.1.78 \
    numpy==1.26.2 \
    transformers==4.35.2

# Step 2: Install PyTorch from CPU-only repo
RUN pip install --no-cache-dir \
    torch==2.1.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

COPY backend/ backend/

EXPOSE 8000

CMD ["sh", "-c", "cd backend && uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

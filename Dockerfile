FROM python:3.11-slim

WORKDIR /app

COPY . .

RUN cd backend && pip install --no-cache-dir -r requirements.txt

EXPOSE $PORT

CMD ["sh", "-c", "cd backend && uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

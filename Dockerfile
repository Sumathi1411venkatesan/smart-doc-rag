# One image for both services: the mock bank/hospital API and the agent service.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY agents/ agents/
COPY apis/ apis/
COPY data/ data/
COPY eval/ eval/
COPY service.py start.sh ./
RUN chmod +x start.sh && useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000 9000
CMD ["./start.sh"]

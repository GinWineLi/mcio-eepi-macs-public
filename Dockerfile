# Runtime image for the three public MCIO/travel environment APIs.
# EEPI+MACS itself runs from the host/uv environment and calls these APIs.
FROM python:3.11-slim

WORKDIR /app
COPY requirements-api.txt /tmp/requirements-api.txt
RUN pip install --no-cache-dir -r /tmp/requirements-api.txt
COPY . .

ENV PYTHONUNBUFFERED=1

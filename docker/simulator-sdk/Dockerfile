FROM python:3.11-slim
RUN pip install --no-cache-dir grpcio==1.78.0 protobuf==3.20.3 numpy==2.2.6 Pillow==11.3.0
ENV PYTHONPATH=/workspace/src:/proto PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace

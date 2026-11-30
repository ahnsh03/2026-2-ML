FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/context-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/context-requirements.txt
WORKDIR /repo
ENV PYTHONPATH=/repo/src:/repo/ros/src/data_collection/src:/repo \
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["python", "-B", "scripts/experiments/visibility_cycle_20261130/extract_RGB_environment.py", "--help"]

# syntax=docker/dockerfile:1
# YOLO inference API, built from the Ultralytics source at a release tag.
ARG BASE=pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime@sha256:e3daa7ec5ffce5a621b66c6276b8a8ba7fa408299ce11d0b48346e8b1fbbb8dd

FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS wheel
ARG YOLO_VERSION=v8.4.271
ADD https://github.com/ultralytics/ultralytics.git#${YOLO_VERSION} /src
WORKDIR /src
# The headless OpenCV build needs no X11 or GL libraries.
RUN sed -i 's/"opencv-python/"opencv-python-headless/' pyproject.toml \
 && pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM ${BASE}
ARG YOLO_VERSION=v8.4.271
LABEL org.opencontainers.image.source=https://github.com/sojoner/yolo-k8s \
      org.opencontainers.image.licenses=AGPL-3.0-only \
      org.opencontainers.image.description="Ultralytics YOLO ${YOLO_VERSION} inference API"
COPY --from=wheel /wheels /wheels
COPY app/requirements.txt /app/
RUN pip install --no-cache-dir --break-system-packages /wheels/*.whl -r /app/requirements.txt \
 && rm -rf /wheels

# Weights are part of the image, so a pod starts without a volume or a download.
# WORKDIR creates the directory first; ADD --chmod would make it unreadable.
WORKDIR /models
ADD --chmod=644 --checksum=sha256:9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt /models/
ADD --chmod=644 --checksum=sha256:646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt /models/
ADD --chmod=644 --checksum=sha256:401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7 \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt /models/

COPY app/main.py /app/
WORKDIR /app
# Offline: no telemetry, update checks or package installs at run time.
# All scratch files go to /tmp, so the root filesystem can be read-only.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    YOLO_OFFLINE=true YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp MPLCONFIGDIR=/tmp HOME=/tmp
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

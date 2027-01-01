"""HTTP API around one Ultralytics YOLO model."""

import os
import threading
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Response
from ultralytics import YOLO, __version__

MODEL = os.getenv("MODEL", "yolo26n")
DEVICE = os.getenv("DEVICE", "cpu")  # "0" is the first GPU
BASE_PATH = os.getenv("BASE_PATH", "").rstrip("/")
MAX_BYTES = 20 * 1024 * 1024

model = YOLO(f"/models/{MODEL}.pt")
# Load and warm up before serving. A missing GPU stops the pod here
# instead of silently falling back to the CPU.
model.predict(np.zeros((640, 640, 3), np.uint8), device=DEVICE, verbose=False)
lock = threading.Lock()  # a YOLO predictor is not thread-safe

app = FastAPI(
    title="YOLO",
    version=__version__,
    docs_url=f"{BASE_PATH}/docs",
    redoc_url=None,
    openapi_url=f"{BASE_PATH}/openapi.json",
)
api = APIRouter(prefix=BASE_PATH)


@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"status": "ok"}


@api.get("/info")
def info():
    return {"ultralytics": __version__, "model": MODEL, "device": str(model.predictor.device), "classes": model.names}


@api.post("/predict")
def predict(
    file: Annotated[bytes, File(description="JPEG, PNG or WebP image")],
    conf: Annotated[float, Query(ge=0, le=1)] = 0.25,
    output: Literal["json", "image"] = "json",
):
    """Detect objects. Returns boxes as JSON, or the annotated image as JPEG."""
    if len(file) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 20 MiB")
    image = cv2.imdecode(np.frombuffer(file, np.uint8), cv2.IMREAD_COLOR) if file else None
    if image is None:
        raise HTTPException(400, "File is not a readable image")
    with lock:
        result = model.predict(image, conf=conf, device=DEVICE, verbose=False)[0]
    if output == "image":
        return Response(cv2.imencode(".jpg", result.plot())[1].tobytes(), media_type="image/jpeg")
    return {"model": MODEL, "speed_ms": result.speed, "detections": result.summary()}


app.include_router(api)

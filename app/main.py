"""HTTP API around one Ultralytics YOLO model."""

import os
import threading
from typing import Annotated, Literal

import cv2
import numpy as np
import yaml
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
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
    summary="Object detection in images",
    description=(
        "Send an image to `predict` to get the objects in it, as JSON or drawn on the image. "
        "`info` lists the classes the model can detect. No authentication."
    ),
    version=__version__,
    docs_url=f"{BASE_PATH}/docs",
    redoc_url=None,
    openapi_url=f"{BASE_PATH}/openapi.json",
)
api = APIRouter(prefix=BASE_PATH)


class Info(BaseModel):
    ultralytics: str = Field(description="Ultralytics release")
    model: str = Field(description="Loaded weights", examples=["yolo26n"])
    device: str = Field(description="Device that runs inference", examples=["cuda:0", "cpu"])
    classes: dict[int, str] = Field(description="Every detectable class, name by id", examples=[{0: "person", 2: "car"}])


class Box(BaseModel):
    """Corners in pixels of the sent image, after EXIF rotation. The origin is top left."""

    x1: float = Field(description="Left")
    y1: float = Field(description="Top")
    x2: float = Field(description="Right")
    y2: float = Field(description="Bottom")


class Detection(BaseModel):
    name: str = Field(description="Class name", examples=["person"])
    class_id: int = Field(alias="class", description="Class id, a key of `classes` in `info`")
    confidence: float = Field(ge=0, le=1)
    box: Box


class Prediction(BaseModel):
    model: str = Field(description="Weights that made the prediction", examples=["yolo26n"])
    speed_ms: dict[str, float] = Field(
        description="Milliseconds per stage", examples=[{"preprocess": 1.2, "inference": 6.5, "postprocess": 0.4}]
    )
    detections: list[Detection] = Field(description="Empty if nothing was found")


class Error(BaseModel):
    detail: str


@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"status": "ok"}


@app.get(BASE_PATH or "/", include_in_schema=False)
def root():
    return RedirectResponse(f"{BASE_PATH}/openapi.yaml")


@api.get("/openapi.yaml", include_in_schema=False)
def openapi_yaml():
    return Response(yaml.safe_dump(app.openapi(), sort_keys=False, allow_unicode=True), media_type="application/yaml")


@api.get("/info", operation_id="info")
def info() -> Info:
    """Show the version, model, device and detectable classes."""
    return {"ultralytics": __version__, "model": MODEL, "device": str(model.predictor.device), "classes": model.names}


@api.post(
    "/predict",
    operation_id="predict",
    response_model=Prediction,
    response_description="Detections as JSON, or the annotated JPEG if `output` is `image`",
    responses={
        200: {"content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}}},
        400: {"model": Error, "description": "File is not a readable image"},
        413: {"model": Error, "description": "Image is larger than 20 MiB"},
    },
)
def predict(
    file: Annotated[bytes, File(description="JPEG, PNG or WebP image, at most 20 MiB")],
    conf: Annotated[float, Query(ge=0, le=1, description="Drop detections below this confidence")] = 0.25,
    output: Annotated[
        Literal["json", "image"], Query(description="`json` for boxes, `image` for the annotated JPEG")
    ] = "json",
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

"""HTTP API around the Ultralytics YOLO models for detection, segmentation and pose."""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

import cv2
import numpy as np
import torch
import yaml
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from ultralytics import YOLO, __version__

MODEL = os.getenv("MODEL", "yolo26n")
DEVICE = os.getenv("DEVICE", "cpu")  # "0" is the first GPU
BASE_PATH = os.getenv("BASE_PATH", "").rstrip("/")
VRAM_GIB = int(os.getenv("VRAM_GIB", "1"))  # GPU memory reserved for this pod
CUDA_MIB = 304  # used by CUDA itself, outside PyTorch's control
MAX_BYTES = 20 * 1024 * 1024

Task = Literal["detect", "segment", "pose"]
WEIGHTS: dict[Task, str] = {"detect": MODEL, "segment": f"{MODEL}-seg", "pose": f"{MODEL}-pose"}
# The order of the points in a pose result.
KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip

if DEVICE != "cpu":
    # Stay within the reservation: PyTorch then reuses its cache instead of growing.
    limit = (VRAM_GIB * 1024 - CUDA_MIB) * 1024**2
    torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
models = {task: YOLO(f"/models/{weights}.pt") for task, weights in WEIGHTS.items()}


def run(task: Task, image: np.ndarray, conf: float = 0.25):
    # Half precision on the GPU; the CPU always uses full precision.
    # The result moves to the CPU, so drawing it needs no GPU memory.
    return models[task].predict(image, conf=conf, device=DEVICE, quantize=16, verbose=False)[0].cpu()


# One thread for all inference: a YOLO predictor is not thread-safe, and every
# thread that uses the GPU keeps buffers of its own there.
worker = ThreadPoolExecutor(max_workers=1)
# Warm up before serving. A missing GPU stops the pod here
# instead of silently falling back to the CPU.
for warm_up in WEIGHTS:
    worker.submit(run, warm_up, np.zeros((640, 640, 3), np.uint8)).result()

app = FastAPI(
    title="YOLO",
    summary="Object detection, segmentation and human pose in images",
    description=(
        "Send an image to `predict` to get the objects in it, as JSON or drawn on the image. "
        "`task` adds the outline of each object, or the body keypoints of each person. "
        "`info` lists the classes the models can detect. No authentication."
    ),
    version=__version__,
    docs_url=f"{BASE_PATH}/docs",
    redoc_url=None,
    openapi_url=f"{BASE_PATH}/openapi.json",
)
api = APIRouter(prefix=BASE_PATH)


class Info(BaseModel):
    ultralytics: str = Field(description="Ultralytics release")
    model: str = Field(description="Model family and size", examples=["yolo26n"])
    device: str = Field(description="Device that runs inference", examples=["cuda:0", "cpu"])
    tasks: list[Task] = Field(description="Values of `task` in `predict`")
    classes: dict[int, str] = Field(
        description="Classes of `detect` and `segment`, name by id. `pose` finds only people",
        examples=[{0: "person", 2: "car"}],
    )


class Box(BaseModel):
    """Corners in pixels of the sent image, after EXIF rotation. The origin is top left."""

    x1: float = Field(description="Left")
    y1: float = Field(description="Top")
    x2: float = Field(description="Right")
    y2: float = Field(description="Bottom")


class Keypoint(BaseModel):
    """A body point in pixels, like `Box`. Left and right are the person's own."""

    name: Literal[KEYPOINTS]
    x: float
    y: float
    confidence: float = Field(ge=0, le=1, description="Low if the point is hidden or outside the image")


class Detection(BaseModel):
    name: str = Field(description="Class name", examples=["person"])
    class_id: int = Field(alias="class", description="Class id, a key of `classes` in `info`")
    confidence: float = Field(ge=0, le=1)
    box: Box
    outline: list[tuple[float, float]] | None = Field(
        None, description="Only for `segment`: polygon around the object as [x, y] points in pixels, like `Box`"
    )
    keypoints: list[Keypoint] | None = Field(None, description="Only for `pose`: the 17 body points")


class Prediction(BaseModel):
    model: str = Field(description="Weights that made the prediction", examples=["yolo26n", "yolo26n-seg"])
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
    """Show the version, model, device, tasks and detectable classes."""
    detector = models["detect"]
    return {
        "ultralytics": __version__,
        "model": MODEL,
        "device": str(detector.predictor.device),
        "tasks": list(models),
        "classes": detector.names,
    }


@api.post(
    "/predict",
    operation_id="predict",
    response_model=Prediction,
    response_model_exclude_none=True,
    response_description="Detections as JSON, or the annotated JPEG if `output` is `image`",
    responses={
        200: {"content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}}},
        400: {"model": Error, "description": "File is not a readable image"},
        413: {"model": Error, "description": "Image is larger than 20 MiB, or needs too much GPU memory"},
    },
)
def predict(
    file: Annotated[bytes, File(description="JPEG, PNG or WebP image, at most 20 MiB")],
    task: Annotated[
        Task,
        Query(description="`detect` for boxes, `segment` adds outlines, `pose` finds people and adds body keypoints"),
    ] = "detect",
    conf: Annotated[float, Query(ge=0, le=1, description="Drop detections below this confidence")] = 0.25,
    output: Annotated[
        Literal["json", "image"], Query(description="`json` for data, `image` for the annotated JPEG")
    ] = "json",
):
    """Find objects or people. Returns them as JSON, or drawn on the image as JPEG."""
    if len(file) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 20 MiB")
    image = cv2.imdecode(np.frombuffer(file, np.uint8), cv2.IMREAD_COLOR) if file else None
    if image is None:
        raise HTTPException(400, "File is not a readable image")
    try:
        result = worker.submit(run, task, image, conf).result()
    except torch.OutOfMemoryError:
        raise HTTPException(413, "Image needs too much GPU memory, send a smaller one") from None
    if output == "image":
        return Response(cv2.imencode(".jpg", result.plot())[1].tobytes(), media_type="image/jpeg")
    detections = result.summary()
    for detection in detections:
        if (segments := detection.pop("segments", None)) is not None:
            detection["outline"] = list(zip(segments["x"], segments["y"]))
        if (points := detection.pop("keypoints", None)) is not None:
            detection["keypoints"] = [
                {"name": name, "x": x, "y": y, "confidence": visible}
                for name, x, y, visible in zip(KEYPOINTS, points["x"], points["y"], points["visible"], strict=True)
            ]
    return {"model": WEIGHTS[task], "speed_ms": result.speed, "detections": detections}


app.include_router(api)

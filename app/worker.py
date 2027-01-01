"""Takes jobs from the API and runs them through YOLO, one at a time. The only part that uses the GPU."""

import os
import signal
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from schema import DEVICE, KEYPOINTS, WEIGHTS, Prediction, Task

API_URL = os.getenv("API_URL", "http://localhost:8000")
VRAM_GIB = int(os.getenv("VRAM_GIB", "1"))  # GPU memory reserved for this pod
CUDA_MIB = 304  # used by CUDA itself, outside PyTorch's control
ALIVE = Path("/tmp/alive")  # its age tells the liveness probe if the loop still turns


class JobError(Exception):
    """A failure that is the fault of the input. Carries the HTTP status for the client."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


if DEVICE != "cpu":
    # Stay within the reservation: PyTorch then reuses its cache instead of growing.
    limit = (VRAM_GIB * 1024 - CUDA_MIB) * 1024**2
    torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
models = {task: YOLO(f"/models/{weights}.pt") for task, weights in WEIGHTS.items()}


def run(task: Task, image: np.ndarray, conf: float = 0.25):
    # Half precision on the GPU; the CPU always uses full precision.
    # The result moves to the CPU, so drawing it needs no GPU memory.
    return models[task].predict(image, conf=conf, device=DEVICE, quantize=16, verbose=False)[0].cpu()


def process(data: bytes, task: Task, conf: float, output: str) -> tuple[bytes, str]:
    """Return the result of one job and its media type."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise JobError(400, "File is not a readable image")
    try:
        result = run(task, image, conf)
    except torch.OutOfMemoryError:
        raise JobError(413, "Image needs too much GPU memory, send a smaller one") from None
    if output == "image":
        return cv2.imencode(".jpg", result.plot())[1].tobytes(), "image/jpeg"
    detections = result.summary()
    for detection in detections:
        if (segments := detection.pop("segments", None)) is not None:
            detection["outline"] = list(zip(segments["x"], segments["y"]))
        if (points := detection.pop("keypoints", None)) is not None:
            detection["keypoints"] = [
                {"name": name, "x": x, "y": y, "confidence": visible}
                for name, x, y, visible in zip(KEYPOINTS, points["x"], points["y"], points["visible"], strict=True)
            ]
    prediction = Prediction(model=WEIGHTS[task], speed_ms=result.speed, detections=detections)
    return prediction.model_dump_json(by_alias=True, exclude_none=True).encode(), "application/json"


def call(path: str, body: bytes = b"", media_type: str = "application/octet-stream"):
    request = urllib.request.Request(API_URL + path, body, {"Content-Type": media_type})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status, response.headers, response.read()


def finish(job: str, attempt: str, status: int, body: bytes, media_type: str):
    """Deliver a result. The API may be restarting, so try for a while."""
    path = f"/internal/jobs/{job}?{urlencode({'attempt': attempt, 'status': status})}"
    for _ in range(30):
        try:
            call(path, body, media_type)
            return
        except urllib.error.HTTPError as error:
            print(f"job {job}: API refused the result: {error}")
            return
        except OSError:
            time.sleep(1)
    print(f"job {job}: API is unreachable, the job will run again")


def main():
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True  # the current job still finishes

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # Warm up first. A missing GPU stops the pod here
    # instead of silently falling back to the CPU.
    for task in WEIGHTS:
        run(task, np.zeros((640, 640, 3), np.uint8))
    print("ready", flush=True)
    while not stopping:
        ALIVE.touch()
        try:
            status, headers, data = call("/internal/claim")
        except OSError as error:
            print(f"cannot reach the API: {error}", flush=True)
            time.sleep(1)
            continue
        if status == 204:
            time.sleep(0.1)
            continue
        try:
            body, media_type = process(data, headers["X-Task"], float(headers["X-Conf"]), headers["X-Output"])
            code = 200
        except JobError as error:
            code, body, media_type = error.status, error.detail.encode(), "text/plain"
        except Exception:
            traceback.print_exc()
            code, body, media_type = 500, b"Inference failed", "text/plain"
        finish(headers["X-Job"], headers["X-Attempt"], code, body, media_type)


if __name__ == "__main__":
    main()

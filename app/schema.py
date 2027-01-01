"""What the API and the worker share: tasks, limits of the models and the result format."""

import os
from typing import Literal

from pydantic import BaseModel, Field

MODEL = os.getenv("MODEL", "yolo26n")
DEVICE = os.getenv("DEVICE", "cpu")  # "0" is the first GPU

Task = Literal["detect", "segment", "pose"]
Output = Literal["json", "image"]
WEIGHTS: dict[Task, str] = {"detect": MODEL, "segment": f"{MODEL}-seg", "pose": f"{MODEL}-pose"}
# The order of the points in a pose result.
KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip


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

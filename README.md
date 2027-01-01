# yolo-k8s

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) as an HTTP API on
Kubernetes. kro turns one `YoloService` into an always-on API with a job queue, and a
GPU worker that KEDA starts when there are jobs.
Flux on the Mac mini deploys it to bm4080.

| Path | Content |
|---|---|
| `Dockerfile`, `app/` | Image: YOLO built from its release tag, weights n/s/m for each task, FastAPI and worker |
| `deploy/rgd` | kro ResourceGraphDefinition `YoloService` |
| `deploy/app` | Namespace and the `yolo` instance |
| `deploy/flux` | Flux objects for the Mac mini cluster |

## API

Finds 80 kinds of everyday objects in one image. Base URL:
`http://bm4080.taildf7067.ts.net/yolo`

| Endpoint | Result |
|---|---|
| `POST /predict` | Detections as JSON, or drawn on the image; a job if that takes too long |
| `POST /jobs` | Queues an image and returns a job at once |
| `GET /jobs/{id}` | Status of the job, with the download link once it is done |
| `GET /jobs/{id}/result` | The download: what `/predict` would have returned |
| `GET /info` | Version, model, device, tasks and classes |
| `GET /openapi.yaml`, `/openapi.json` | The full contract; the base URL redirects to the YAML |
| `GET /docs` | Upload form |

`/predict` and `/jobs` take the image as form field `file` (JPEG, PNG or WebP, at most 20 MiB)
and these query parameters:

| Parameter | Values |
|---|---|
| `task` | `detect` (default): box, class and confidence of each object |
| | `segment`: the same, plus the outline of each object |
| | `pose`: people only, with 17 named body keypoints each |
| `output` | `json` (default) or `image` for an annotated JPEG |
| `conf` | Drop detections below this confidence, 0 to 1, default 0.25 |
| `wait` | `/predict` only: seconds to wait for the result, 0 to 300, default 60 |

    API=http://bm4080.taildf7067.ts.net/yolo
    curl -F file=@street.jpg $API/predict
    curl -F file=@street.jpg "$API/predict?task=segment&output=image" -o out.jpg

    {"model": "yolo26m", "speed_ms": {"inference": 4.4, ...}, "detections": [
      {"name": "person", "class": 0, "confidence": 0.94,
       "box": {"x1": 48.6, "y1": 397.6, "x2": 240.3, "y2": 902.4}}]}

- Coordinates are pixels from the top left, after EXIF rotation.
- `segment` adds `outline`, a list of `[x, y]` points. It can have over 1,000 of them.
- `pose` adds `keypoints` with `name`, `x`, `y` and `confidence`. Hidden points are
  returned too, as guesses with a low confidence.
- Errors: 400 unreadable image, 413 image too large, 422 invalid parameter, 503 queue full.
- There is no authentication: expose it on the tailnet only.

### Jobs

The GPU is shared, so a result can take minutes. A job needs no open connection:

    curl -F file=@street.jpg "$API/jobs?output=image"
    {"id": "0ee7...", "status": "queued", "ahead": 0, "status_url": "http://.../yolo/jobs/0ee7...", ...}

    curl "$API/jobs/0ee7...?wait=60"
    {"id": "0ee7...", "status": "done", "result_url": "http://.../yolo/jobs/0ee7.../result", ...}

    curl -o out.jpg "$API/jobs/0ee7.../result"

- `status` goes from `queued` to `running` to `done` or `failed`. A failed job has an `error`.
- `wait` on a job answers as soon as it is finished, which saves polling.
- `/predict` answers 200 with the result, or **202 with a job** after `wait` seconds.
  Clients must check the status code.
- Results can be downloaded for 24 hours, at most the newest 1,000. Uploaded images are
  deleted as soon as the job is finished. Whoever knows the id of a job can see its result.
- At most 200 jobs can wait. Jobs survive restarts and updates. One whose worker
  disappears runs again after 2 minutes, at most 3 times.

It does not read text, identify people, fetch image URLs or track objects in video.

## GPU memory

Each pod reserves 1 GiB of `homelab.dev/vram-gib` (`vramGib`), the budget defined
in homelab-gitops. The app limits itself to it and answers 413 if an image needs
more. 1 GiB is enough for all three model sizes, also with 12 MP photos and parallel
requests, because inference uses one thread and half precision and draws on the CPU.

Only the worker uses the GPU. KEDA checks the queue every 3 seconds, starts a worker if
there are jobs, and stops it 1 minute (`idleTimeout`) after the last one. If other services
fill the budget, the worker stays Pending and the jobs wait for as long as it takes.

Keep `idleTimeout` short: the other services give up after waiting 10 minutes for the
GPU, so a worker that idles for that long makes their requests fail.

## Release

Tags are the YOLO release plus a build number. Pushing one publishes
`ghcr.io/sojoner/yolo-k8s:<tag>`:

    git tag v8.4.271-1 && git push origin v8.4.271-1

Then set the same tag in `deploy/app/yolo.yaml` and push `main`, but only once the
image is published. Flux deploys `main` within a minute or so. The model size is set in the same file.

## Connect to Flux

homelab-gitops lists this repository in `clusters/mac-mini/services.yaml`, so Flux
connects it without a manual step. Flux then keeps `deploy/flux` in sync.

homelab-gitops also provides kro, KEDA, Traefik, the port 80 gateway on bm4080 and the
`bm4080-kubeconfig` secret. This repository and its GHCR package must be public, or
Flux and bm4080 need credentials for them.

## Test without a GPU

Use `gpus: 0` and an existing `runtimeClassName`. The CUDA base image is
amd64 only. For a small native CPU image:

    docker build --build-arg BASE=python:3.13-slim -t yolo-k8s:test .

Run the API and the worker from it:

    docker network create yolo
    docker run -d --name yolo-api --network yolo -p 127.0.0.1:8000:8000 yolo-k8s:test
    docker run -d --name yolo-worker --network yolo -e API_URL=http://yolo-api:8000 yolo-k8s:test python worker.py

YOLO is licensed under AGPL-3.0, and so is this image.

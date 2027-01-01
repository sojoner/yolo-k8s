# yolo-k8s

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) as an HTTP API on
Kubernetes. kro turns one `YoloService` into a Deployment, Service, Ingress and
KEDA scaler.
Flux on the Mac mini deploys it to bm4080.

| Path | Content |
|---|---|
| `Dockerfile`, `app/` | Image: YOLO built from its release tag, weights n/s/m for each task, FastAPI |
| `deploy/rgd` | kro ResourceGraphDefinition `YoloService` |
| `deploy/app` | Namespace and the `yolo` instance |
| `deploy/flux` | Flux objects for the Mac mini cluster, including Traefik for bm4080 |
| `scripts` | Gateway that publishes the ingress on bm4080's Tailscale IP |

## API

Finds 80 kinds of everyday objects in one image. Base URL:
`http://bm4080.taildf7067.ts.net/yolo`

| Endpoint | Result |
|---|---|
| `POST /predict` | Detections as JSON, or drawn on the image |
| `GET /info` | Version, model, device, tasks and classes |
| `GET /openapi.yaml`, `/openapi.json` | The full contract; the base URL redirects to the YAML |
| `GET /docs` | Upload form |

`/predict` takes the image as form field `file` (JPEG, PNG or WebP, at most 20 MiB)
and these query parameters:

| Parameter | Values |
|---|---|
| `task` | `detect` (default): box, class and confidence of each object |
| | `segment`: the same, plus the outline of each object |
| | `pose`: people only, with 17 named body keypoints each |
| `output` | `json` (default) or `image` for an annotated JPEG |
| `conf` | Drop detections below this confidence, 0 to 1, default 0.25 |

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
- Errors: 400 unreadable image, 413 image too large, 422 invalid parameter.
- The first request after 10 idle minutes waits for a start. Use a long timeout.
- There is no authentication: expose it on the tailnet only.

It does not read text, identify people, fetch image URLs or track objects in video.

## GPU memory

Each pod reserves 1 GiB of `homelab.dev/vram-gib` (`vramGib`), the budget defined
in homelab-gitops. The app limits itself to it and answers 413 if an image needs
more. 1 GiB is enough for all three model sizes, also with 12 MP photos and parallel
requests, because inference uses one thread and half precision and draws on the CPU.

YOLO runs on demand: a request starts it, and it stops 10 minutes (`idleTimeout`)
after the last one. The first request waits for the start, or longer if other
services fill the budget. An update stops the old pod before the new one starts.

## Release

Tags are the YOLO release plus a build number. Pushing one publishes
`ghcr.io/sojoner/yolo-k8s:<tag>`:

    git tag v8.4.271-1 && git push origin v8.4.271-1

Then set the same tag in `deploy/app/yolo.yaml` and push `main`, but only once the
image is published. Flux deploys `main` within a minute or so. The model size is set in the same file.

## Connect to Flux

Everything is in this repository; homelab-gitops needs no change. It provides
Flux, kro, KEDA and the `bm4080-kubeconfig` secret. This repository and its GHCR
package must be public, or Flux and bm4080 need credentials for them.

Once, on the Mac mini cluster. Flux keeps the folder in sync from then on:

    kubectl --context kind-ctrl apply -k deploy/flux

Once, on bm4080, to publish Traefik as port 80 on the tailnet:

    scripts/bm4080-ingress-gateway.sh

## Test without a GPU

Use `gpus: 0` and an existing `runtimeClassName`. The CUDA base image is
amd64 only. For a small native CPU image:

    docker build --build-arg BASE=python:3.13-slim -t yolo-k8s:test .

YOLO is licensed under AGPL-3.0, and so is this image.

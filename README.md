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

    curl -F file=@street.jpg http://bm4080.taildf7067.ts.net/yolo/predict
    curl -F file=@street.jpg 'http://bm4080.taildf7067.ts.net/yolo/predict?output=image' -o out.jpg
    curl -F file=@street.jpg 'http://bm4080.taildf7067.ts.net/yolo/predict?task=pose'

| `task` | Result |
|---|---|
| `detect` (default) | Box, class and confidence of each object |
| `segment` | The same, plus the outline of each object |
| `pose` | People only, with 17 body keypoints each |

`/yolo/info` shows version, model and device. `/yolo/docs` has an upload form.
Agents find the OpenAPI spec at `/yolo/openapi.yaml`; `/yolo` redirects to it.
There is no authentication: expose it on the tailnet only.

## GPU memory

Each pod reserves 1 GiB of `homelab.dev/vram-gib` (`vramGib`), the budget defined
in homelab-gitops. The app keeps to it and answers 413 if an image needs more.
YOLO runs on demand: a request starts it, and it stops
10 minutes (`idleTimeout`) after the last one. The first request waits for the
start, or longer if other services fill the budget. An update stops the old pod
before the new one starts.

## Release

Tags are the YOLO release plus a build number. Pushing one publishes
`ghcr.io/sojoner/yolo-k8s:<tag>`:

    git tag v8.4.271-1 && git push origin v8.4.271-1

Then set the same tag in `deploy/app/yolo.yaml`.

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

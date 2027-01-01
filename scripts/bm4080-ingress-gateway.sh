#!/usr/bin/env bash
# Publishes Traefik (NodePort 30080 of the kind cluster) as port 80 on bm4080's
# Tailscale IP. Run on bm4080. Needs Docker, not root. Safe to run again.
set -euo pipefail
IP=$(tailscale ip -4)
NODE=nvkind-rtx4080-control-plane
CONF=$HOME/.config/ingress-gateway.conf
mkdir -p "$(dirname "$CONF")"
cat > "$CONF" <<EOF
events {}
stream {
  server { listen 80; proxy_pass $NODE:30080; }
}
EOF
docker rm -f ingress-gateway >/dev/null 2>&1 || true
docker run -d --name ingress-gateway --restart unless-stopped --network kind \
  -p "$IP:80:80" -v "$CONF:/etc/nginx/nginx.conf:ro" nginx:stable-alpine

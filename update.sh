#!/usr/bin/env bash
set -euo pipefail

cd /opt/docker/wintermute
git pull
docker compose up -d --build
docker compose ps

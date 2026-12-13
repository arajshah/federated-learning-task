#!/usr/bin/env bash
# Launch the Flower FedAvg server against configs/server.yaml.
# Strict shell options stop execution on command errors or unset variables.
set -euo pipefail

python -m src.server.fl_server --config configs/server.yaml

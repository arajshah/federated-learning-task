#!/usr/bin/env bash
# Launch the Flower FedAvg server against configs/server.yaml.
set -euo pipefail

python -m src.server.fl_server --config configs/server.yaml

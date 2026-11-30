#!/usr/bin/env bash
# Launch Flower client 2 against configs/client2.yaml.
set -euo pipefail

python -m src.client.fl_client --config configs/client2.yaml

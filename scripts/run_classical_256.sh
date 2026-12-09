#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m breast_experiment.classical_gan \
  --baseline results/breakhis-classical-local-holdout-v1 \
  --gan-run results/breakhis-convnext-a10-256-parallel-v1 \
  --data results/source-data \
  --output results/breakhis-classical-gan-256-parallel-v1 \
  --image-size 224

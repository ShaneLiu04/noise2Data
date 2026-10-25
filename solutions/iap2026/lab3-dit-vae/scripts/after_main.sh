#!/bin/sh
# Wait for the main pixel DiT to finish, then run the post-hoc evaluations on the same GPU.
export PATH=/root/miniconda3/bin:$PATH
cd "$(dirname "$0")/.."
while [ ! -f artifacts/raw/main.json ]; do sleep 30; done
OMP_NUM_THREADS=4 python posthoc.py > logs/posthoc.log 2>&1

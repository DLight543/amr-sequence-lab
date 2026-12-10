#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec .venv/bin/python -m streamlit run streamlit_app.py \
    --server.address 127.0.0.1 --server.port "${AMR_APP_PORT:-8501}"

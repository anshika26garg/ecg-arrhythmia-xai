#!/usr/bin/env bash
# Production startup script for Linux / Container deployments
set -e

PORT=${PORT:-5000}
WORKERS=${WEB_CONCURRENCY:-2}
TIMEOUT=${TIMEOUT:-120}

echo "[*] Launching Gunicorn WSGI production server on port ${PORT} with ${WORKERS} workers..."
exec gunicorn \
    --bind 0.0.0.0:${PORT} \
    --workers ${WORKERS} \
    --timeout ${TIMEOUT} \
    --access-logfile - \
    --error-logfile - \
    backend.wsgi:app

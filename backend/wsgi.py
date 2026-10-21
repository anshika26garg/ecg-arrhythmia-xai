"""
WSGI Production Entrypoint for Gunicorn / Waitress / Cloud Platforms.
"""

import os
import sys

# Ensure root workspace directory is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.app import app, get_or_load_model, initialize_sample_library

# Pre-warm model and samples on worker initialization
get_or_load_model()
initialize_sample_library()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

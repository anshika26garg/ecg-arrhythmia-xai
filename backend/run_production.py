"""
Cross-Platform Production Server Runner
Runs Waitress on Windows or Gunicorn on Linux/macOS.
"""

import os
import sys

# Ensure root workspace is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.app import app, get_or_load_model, initialize_sample_library

def main():
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0")

    print(f"[*] Initializing model and sample library...")
    get_or_load_model()
    initialize_sample_library()

    if sys.platform.startswith("win"):
        try:
            from waitress import serve
            print(f"[+] Starting production Waitress WSGI server on http://{host}:{port}")
            serve(app, host=host, port=port, threads=4)
        except ImportError:
            print(f"[!] Waitress not found. Running with production Flask WSGI handler on http://{host}:{port}")
            app.run(host=host, port=port, debug=False, threaded=True)
    else:
        # On Linux / macOS / Cloud containers
        try:
            from gunicorn.app.base import BaseApplication

            class StandaloneApplication(BaseApplication):
                def __init__(self, application, options=None):
                    self.options = options or {}
                    self.application = application
                    super().__init__()

                def load_config(self):
                    for key, value in self.options.items():
                        if key in self.cfg.settings and value is not None:
                            self.cfg.set(key.lower(), value)

                def load(self):
                    return self.application

            options = {
                "bind": f"{host}:{port}",
                "workers": int(os.environ.get("WEB_CONCURRENCY", 2)),
                "timeout": 120,
            }
            print(f"[+] Starting Gunicorn WSGI server on http://{host}:{port}")
            StandaloneApplication(app, options).run()
        except ImportError:
            from waitress import serve
            serve(app, host=host, port=port, threads=4)

if __name__ == "__main__":
    main()

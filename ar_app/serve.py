"""Serve the AR app over http with the MIME types AR viewers actually require.

`python -m http.server` is enough for the desktop page, but it serves .usdz as
application/octet-stream -- and iPhone Safari will silently refuse to hand a
.usdz to AR Quick Look unless it arrives as `model/vnd.usdz+zip`. Android's
Scene Viewer is similarly picky about the GLB. This wrapper fixes both and
prints the LAN URLs so a phone on the same Wi-Fi can open the page directly.

Run:  python serve.py [port]        (default 8743)
Then: open the printed LAN URL on the phone.
  Android + Chrome  -> "View in your space" launches Scene Viewer (uses .glb)
  iPhone  + Safari  -> "View in your space" launches AR Quick Look (uses .usdz)
"""
from __future__ import annotations

import functools
import http.server
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

EXTRA_TYPES = {
    ".usdz": "model/vnd.usdz+zip",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".json": "application/json",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **EXTRA_TYPES}

    def end_headers(self):
        # The app is served from a plain http server on the LAN; keep the
        # browser from caching stale assets while iterating.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter, one line per request
        sys.stderr.write("%s\n" % (fmt % args))


def lan_ip() -> str:
    """Best-effort LAN address (no traffic is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8743
    handler = functools.partial(Handler, directory=HERE)
    ip = lan_ip()
    print(f"Serving {HERE}")
    print(f"  desktop : http://localhost:{port}/index.html")
    print(f"  phone   : http://{ip}:{port}/index.html   <- same Wi-Fi, open in Safari/Chrome")
    print("Press Ctrl-C to stop.")
    http.server.ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main()

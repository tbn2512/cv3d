"""Launch the local interactive CV3D Demo & 3D Gaussian Splatting WebGL2 Viewer."""
from __future__ import annotations

import argparse
import functools
import http.server
import socket
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_free_port(preferred: int = 8080) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not bind a local TCP port.")


def create_server(host: str = "127.0.0.1", port: int = 8080, root: Path = REPO_ROOT) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    return http.server.ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start local HTTP server for the CV3D interactive demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser")
    args = parser.parse_args()

    port = find_free_port(args.port)
    server = create_server(host=args.host, port=port, root=REPO_ROOT)
    url = f"http://{args.host}:{port}/demo/viewer/index.html"
    print(f"CV3D Interactive Demo serving {REPO_ROOT}")
    print(f"Open: {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

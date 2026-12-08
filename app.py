"""Launch the static browser app on localhost for webcam access."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer
import webbrowser


PROJECT_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = PROJECT_DIR / "site"


def main():
    if not (WEBSITE_DIR / "index.html").is_file():
        raise SystemExit(f"Website files are missing: {WEBSITE_DIR}")

    handler = partial(SimpleHTTPRequestHandler, directory=str(WEBSITE_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Gesture Interface is starting in your browser:", url, flush=True)
    print("Camera access is requested only after you click Start camera.", flush=True)
    Timer(0.5, lambda: webbrowser.open(url, new=2)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

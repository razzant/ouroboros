"""The qualification's entire web input: one ordinary page served on loopback."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


PAGE = (b"<!doctype html><html><head><meta charset='utf-8'><title>Smoke</title></head><body>"
        b"<h1>Browser smoke page</h1><button id='go'>Go</button><p id='out'>waiting</p>"
        b"<script>let clicks = 0; document.getElementById('go').addEventListener('click', () => {"
        b"document.getElementById('out').textContent = 'clicked:' + (++clicks); });</script></body></html>")


class SmokePage(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - stdlib callback name
        if self.path != "/":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *_args):
        pass


@contextmanager
def serve_smoke_page():
    """Stop the owned serving loop before closing its socket, also on failure."""
    with ThreadingHTTPServer(("127.0.0.1", 0), SmokePage) as page:
        thread = Thread(target=page.serve_forever, daemon=True)
        thread.start()
        try:
            yield page
        finally:
            page.shutdown()
            thread.join()

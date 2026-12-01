from http.server import BaseHTTPRequestHandler, HTTPServer

class ServoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Servo container ready (port 8002)")

if __name__ == "__main__":
    print("[SERVO] Nasluchuje na porcie 8002...", flush=True)
    HTTPServer(("0.0.0.0", 8002), ServoHandler).serve_forever()
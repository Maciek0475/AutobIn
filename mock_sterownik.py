import json
import os
from datetime import datetime
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.getenv("MOCK_PORT", "8002"))
SAVE_DIR = os.getenv("SAVE_DIR", "odebrane_zdjecia")
os.makedirs(SAVE_DIR, exist_ok=True)


class MockControllerHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/frames":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", 0))
        content_type = self.headers.get("Content-Type", "")
        body = self.rfile.read(content_length)

        # Parsowanie multipart/form-data za pomoca wbudowanego modulu email
        raw_msg = f"Content-Type: {content_type}\r\n\r\n".encode("utf-8") + body
        msg = BytesParser(policy=default).parsebytes(raw_msg)

        fields = {}
        saved_files = []
        batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        for part in msg.iter_parts():
            field_name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()

            if filename:
                img_bytes = part.get_payload(decode=True)
                out_name = f"{batch_stamp}_{filename}"
                out_path = os.path.join(SAVE_DIR, out_name)
                with open(out_path, "wb") as f:
                    f.write(img_bytes)
                saved_files.append((out_name, len(img_bytes)))
            elif field_name:
                fields[field_name] = part.get_content().strip()

        print(
            f"\n[STEROWNIK] Odebrano paczke | ruch={fields.get('change_pct')}% "
            f"| zadeklarowano={fields.get('count')} zdj.",
            flush=True,
        )
        for name, size_b in saved_files:
            print(f"  -> Zapisano: {SAVE_DIR}/{name} ({size_b / 1024:.1f} KB)", flush=True)

        resp = json.dumps({"status": "ok", "received": len(saved_files)}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), MockControllerHandler)
    print(f"[STEROWNIK] Nasluchuje na http://localhost:{PORT}/frames (zapis do ./{SAVE_DIR})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STEROWNIK] Zatrzymano.", flush=True)
        server.shutdown()
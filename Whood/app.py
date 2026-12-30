"""Whood • local genus identification server."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import logging
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import socket
from ipaddress import IPv4Address
from urllib.parse import urlsplit, parse_qs
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = REPO / "artifacts" / "experiment_genus_wide_augment_anacardium_0035"
sys.path.insert(0, str(REPO))
MODEL_LOCK = Lock()
# Limit the transmitted copy, not the original on the user's device.
MAX_BYTES = 64 * 1024 * 1024
LARGE_PHOTO_PIXELS = 32_000_000
WORKING_SIDE = 3072
MIN_SIDE = 8  # Leave room for the 4x4 grid after the orientation crop.


@lru_cache(maxsize=1)
def runtime():
    from maderas.predict import Predictor
    from maderas.classify import load_genus_rejector

    config = json.loads((RUN / "dataset/config_snapshot.json").read_text(encoding="utf-8-sig"))
    config["run_dir"] = str(RUN)
    model = Predictor(config)
    if model.selection["candidate"] != "dino_svm" or model.selection["target"] != "genus":
        raise RuntimeError("El experimento esperado debe seleccionar DINO-SVM por género.")
    thresholds = {}
    for mode in ("accuracy90", "reject90"):
        rule = load_genus_rejector(dict(config, genus_rejection_mode=mode), model.schema, "dino_svm")
        thresholds[mode] = rule.threshold_
    return model, thresholds


def prepare_photo(data, path):
    """Keep regular photos unchanged. Adapt extreme sizes before inference."""
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > LARGE_PHOTO_PIXELS or max(image.size) > 16384:
                # Pillow can use a reduced JPEG decode before correcting EXIF.
                image.thumbnail((WORKING_SIDE, WORKING_SIDE), Image.Resampling.LANCZOS)
            ImageOps.exif_transpose(image, in_place=True)
            rgb = image.convert("RGB")
            if min(rgb.size) < MIN_SIDE:
                scale = MIN_SIDE / min(rgb.size)
                rgb = rgb.resize(tuple(round(d * scale) for d in rgb.size))
            rgb.save(path)
    except Image.DecompressionBombError as exc:
        raise ValueError("No se pudo reducir la foto. Ábrela desde la interfaz de Whood.") from exc
    except (OSError, UnidentifiedImageError, SyntaxError) as exc:
        raise ValueError("No se puede leer esta fotografía. Usa JPG, PNG o WebP.") from exc


def identify(data):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "muestra.png"
        prepare_photo(data, path)
        model, thresholds = runtime()
        result = model.predict(path, top_k=5)
    return dict(confidence=result["confidence"], ranking=result["top_k"],
                modes={mode: dict(threshold=t, accepted=result["confidence"] >= t)
                       for mode, t in thresholds.items()})


def mobile_addresses():
    addresses = []
    # Windows chooses the preferred interface. UDP connect only selects a route.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            addresses.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        addresses.extend(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return [ip for ip in dict.fromkeys(addresses) if not IPv4Address(ip).is_loopback and ip != "0.0.0.0"]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path)
        if route.path in {"/conexion", "/qr"}:
            if self.client_address[0] != "127.0.0.1":
                return self.send_error(403)
            addresses = mobile_addresses()
            if route.path == "/conexion":
                return self.reply(200, "application/json", json.dumps(addresses).encode())
            ip = parse_qs(route.query).get("ip", [""])[0]
            if ip not in addresses:
                return self.send_error(404)
            import cv2
            code = cv2.QRCodeEncoder_create().encode(f"http://{ip}:{self.server.server_port}")
            code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            code = cv2.resize(code, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            return self.reply(200, "image/png", cv2.imencode(".png", code)[1].tobytes())
        assets = {"/": ("index.html", "text/html; charset=utf-8"), "/madera.jpg": ("madera.jpg", "image/jpeg")}
        if self.path not in assets:
            return self.send_error(404)
        name, mime = assets[self.path]
        self.reply(200, mime, (HERE / name).read_bytes())

    def do_POST(self):
        if self.path != "/identificar":
            return self.send_error(404)
        if self.headers.get("Content-Type") != "application/octet-stream":
            return self.send_error(415)
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or len(size) > 10 or not 0 < int(size) <= MAX_BYTES:
            self.close_connection = True
            return self.reply(413, "application/json", json.dumps({
                "error": "La copia enviada es demasiado grande. Vuelve a seleccionar la foto en Whood."
            }).encode())
        try:
            self.connection.settimeout(60)
            data = self.rfile.read(int(size))
            with MODEL_LOCK:
                result = identify(data)
            status = 200
        except ValueError as exc:
            status, result = 422, dict(error=str(exc))
        except Exception:
            logging.exception("Error al identificar la muestra")
            status, result = 500, dict(error="No se pudo cargar o ejecutar el modelo. Revisa la terminal de Whood.")
        self.reply(status, "application/json", json.dumps(result).encode())


def main():
    port = 18765
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Whood en el ordenador: http://localhost:{port}", flush=True)
    for ip in mobile_addresses():
        print(f"Whood desde la misma Wi-Fi: http://{ip}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

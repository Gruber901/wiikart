"""Label HUD crops by confirming groups of similar pictures.

    .venv-ml\\Scripts\\python tools\\label_hud.py extract
    .venv-ml\\Scripts\\python tools\\label_hud.py review

Review opens a page on this computer only. Pick a name for each group, click any picture that does
not belong to leave it out, and press Save. Saving again later keeps your earlier work.
"""
from __future__ import annotations

import argparse
import html
import http.server
import json
import pathlib
import sys
import urllib.parse
import webbrowser

import cv2
import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import find_sessions, session_view  # noqa: E402
from wiikart.ml.hud import CLASSES, crop  # noqa: E402

ROOT = HOST_DIR / "hud_labels"
GROUPS = {"item": 60, "place": 36, "lap": 14}
SHOWN = 32


def features(image: np.ndarray) -> np.ndarray:
    small = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).ravel()


def extract(data: pathlib.Path, step: int) -> int:
    found: dict[str, list[tuple[str, np.ndarray]]] = {field: [] for field in CLASSES}
    sessions = [s for s in find_sessions(data) if session_view(s) == "full"]    # HUD crops are full-TV positions
    for n, session in enumerate(sessions, 1):
        tag = f"{session.parent.name}__{session.name}"
        cap = cv2.VideoCapture(str(session / "video.avi"))
        index = 0
        while True:
            if not cap.grab():
                break
            if index % step == 0:
                ok, image = cap.retrieve()
                if ok:
                    for field in CLASSES:
                        part = crop(image, field)
                        name = f"{tag}__{index:06d}.jpg"
                        folder = ROOT / field
                        folder.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(folder / name), part, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        found[field].append((name, features(part)))
            index += 1
        cap.release()
        print(f"{n}/{len(sessions)} {session.name}", flush=True)
    groups: dict[str, dict[str, list[str]]] = {}
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    for field, rows in found.items():
        if not rows:
            continue
        x = np.stack([f for _, f in rows])
        k = min(GROUPS[field], len(rows))
        _, assigned, centers = cv2.kmeans(x, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        assigned = assigned.ravel()
        distance = np.linalg.norm(x - centers[assigned], axis=1)
        groups[field] = {}
        for g in range(k):
            members = np.flatnonzero(assigned == g)
            members = members[np.argsort(distance[members])]        # most typical first
            if len(members):
                groups[field][str(g)] = [rows[i][0] for i in members]
        print(f"{field}: {len(rows)} pictures in {len(groups[field])} groups")
    (ROOT / "groups.json").write_text(json.dumps(groups), encoding="utf-8")
    return 0


def load_labels() -> dict:
    path = ROOT / "labels.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"groups": {}, "excluded": {}}


def page(field: str, groups: dict, labels: dict) -> str:
    chosen = labels["groups"].get(field, {})
    excluded = set(labels["excluded"].get(field, []))
    tabs = " ".join(f'<a class="{"on" if f == field else ""}" href="/?field={f}">{f}</a>' for f in CLASSES)
    cards = []
    ordered = sorted(groups[field].items(), key=lambda kv: -len(kv[1]))
    for g, names in ordered:
        options = "".join(f'<option value="{c}"{" selected" if chosen.get(g) == c else ""}>{c}</option>'
                          for c in ("", *CLASSES[field]))
        step = max(1, len(names) // SHOWN)
        pictures = "".join(
            f'<img loading="lazy" data-name="{html.escape(n)}" class="{"out" if n in excluded else ""}" '
            f'src="/crop/{field}/{urllib.parse.quote(n)}">' for n in names[::step][:SHOWN])
        cards.append(f'<section><h3>Group {g} <small>{len(names)} pictures</small> '
                     f'<select data-group="{g}">{options}</select></h3><div>{pictures}</div></section>')
    return f"""<!doctype html><meta charset="utf-8"><title>HUD Labels</title><style>
body{{font:14px system-ui;margin:16px;background:#181a20;color:#e8e8e8}}a{{color:#9cf;margin-right:12px}}
a.on{{font-weight:700;color:#fff}}header{{position:sticky;top:0;background:#181a20;padding:8px 0;z-index:1}}
section{{border-top:1px solid #444;padding:6px 0}}h3{{margin:4px 0;font-size:14px}}small{{color:#999}}
img{{height:52px;margin:1px;cursor:pointer}}img.out{{opacity:.2;outline:2px solid #f55}}
button{{font-size:14px;padding:5px 14px;margin-left:12px}}select{{margin-left:10px}}</style>
<header>{tabs}<button id=save>Save</button> <span id=msg></span></header>{"".join(cards)}
<script>
document.addEventListener('click',e=>{{if(e.target.tagName==='IMG')e.target.classList.toggle('out')}});
document.getElementById('save').onclick=async()=>{{
 const groups={{}};document.querySelectorAll('select').forEach(s=>{{if(s.value)groups[s.dataset.group]=s.value}});
 const shown=[...document.querySelectorAll('img')];
 const body={{field:{json.dumps(field)},groups,out:shown.filter(i=>i.classList.contains('out')).map(i=>i.dataset.name),
  shown:shown.map(i=>i.dataset.name)}};
 const r=await fetch('/save',{{method:'POST',body:JSON.stringify(body)}});
 document.getElementById('msg').textContent=r.ok?'Saved':'Save failed';
}};
</script>"""


def review(port: int) -> int:
    groups_path = ROOT / "groups.json"
    if not groups_path.exists():
        print("Run the extract step first.", file=sys.stderr)
        return 1
    groups = json.loads(groups_path.read_text(encoding="utf-8"))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_) -> None:
            pass

        def _send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urllib.parse.urlparse(self.path)
            parts = url.path.strip("/").split("/")
            if url.path == "/":
                field = urllib.parse.parse_qs(url.query).get("field", ["item"])[0]
                if field not in groups:
                    return self._send(b"unknown field", "text/plain", 404)
                return self._send(page(field, groups, load_labels()).encode(), "text/html; charset=utf-8")
            if len(parts) == 3 and parts[0] == "crop" and parts[1] in CLASSES:
                name = pathlib.PurePath(urllib.parse.unquote(parts[2])).name
                path = ROOT / parts[1] / name
                if path.exists():
                    return self._send(path.read_bytes(), "image/jpeg")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            if self.path != "/save":
                return self._send(b"not found", "text/plain", 404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            field = body["field"]
            if field not in CLASSES or any(v not in CLASSES[field] for v in body["groups"].values()):
                return self._send(b"bad labels", "text/plain", 400)
            labels = load_labels()
            labels["groups"][field] = body["groups"]
            excluded = set(labels["excluded"].get(field, [])) - set(body["shown"])
            labels["excluded"][field] = sorted(excluded | set(body["out"]))
            tmp = ROOT / "labels.tmp"
            tmp.write_text(json.dumps(labels, indent=1), encoding="utf-8")
            tmp.replace(ROOT / "labels.json")
            self._send(b"ok", "text/plain")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Review at {url}  (Ctrl+C when finished)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("extract", "review"))
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--every", type=int, default=20, help="keep one frame out of this many")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    return extract(args.data, args.every) if args.step == "extract" else review(args.port)


if __name__ == "__main__":
    sys.exit(main())

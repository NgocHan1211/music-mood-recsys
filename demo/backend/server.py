"""Launch from the repository root with python -m demo.backend.server."""

import argparse
import hmac
import json
import math
import secrets
import sqlite3
import time
from pathlib import Path
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .db import connect, initialize, password_hash, token_hash
from .model import Recommender

DEMO = Path(__file__).resolve().parents[1]
ROOT = DEMO.parent
ASSETS = {
    "/": ("frontend/index.html", "text/html"),
    "/app.js": ("frontend/app.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
    "/web.css": ("frontend/web.css", "text/css"),
}
SESSION_SECONDS = 7 * 24 * 60 * 60
# Giới hạn số bước của hành trình cảm xúc. Trần đặt thấp hơn 180 bài rất nhiều vì đây
# là bản trình diễn: dài hơn thì danh sách hết ý nghĩa mà vẫn tốn 1 lần chấm/bước.
MIN_STEPS, MAX_STEPS = 2, 12


class RequestError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, payload, content_type, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src https:; style-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(payload)

    def respond(self, data, status=200, cookie=None):
        self.send_data(status, json.dumps(data).encode(), "application/json", cookie)

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "Yêu cầu phải có định dạng JSON.")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError()
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError()
            return data
        except (ValueError, UnicodeError):
            raise RequestError(400, "Dữ liệu gửi lên không hợp lệ.") from None

    def current_session(self, db):
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except CookieError:
            return None
        cookie = jar.get("moodwave")
        if not cookie:
            return None
        return db.execute("""
            SELECT users.id, users.email, sessions.token
            FROM sessions JOIN users ON users.id = sessions.user_id
            WHERE sessions.token = ? AND expires > ?
        """, (token_hash(cookie.value), int(time.time()))).fetchone()

    def authenticate(self, db, data, register):
        email = data.get("email")
        password = data.get("password")
        if not isinstance(email, str) or not isinstance(password, str):
            raise RequestError(400, "Nhập email và mật khẩu.")
        email = email.strip().lower()
        if not 3 <= len(email) <= 254 or email.count("@") != 1 or any(c.isspace() for c in email):
            raise RequestError(400, "Email không hợp lệ.")
        if not 8 <= len(password) <= 128:
            raise RequestError(400, "Mật khẩu cần từ 8 đến 128 ký tự.")
        if register:
            try:
                user_id = db.execute("INSERT INTO users(email,password) VALUES (?,?)",
                                     (email, password_hash(password))).lastrowid
            except sqlite3.IntegrityError:
                raise RequestError(409, "Email này đã được đăng ký.") from None
        else:
            user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            saved = user["password"] if user else ""
            hashed = password_hash(password, saved.split(":")[0] if saved else "00"*16)
            if not hmac.compare_digest(saved, hashed):
                raise RequestError(401, "Email hoặc mật khẩu không đúng.")
            user_id = user["id"]
        old = self.current_session(db)
        if old:
            db.execute("DELETE FROM sessions WHERE token=?", (old["token"],))
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE expires <= ?", (int(time.time()),))
        db.execute("INSERT INTO sessions VALUES (?,?,?)",
                   (token_hash(token), user_id, int(time.time()) + SESSION_SECONDS))
        return {"email": email}, f"moodwave={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_SECONDS}"

    def dispatch(self, post):
        url = urlsplit(self.path)
        path = url.path
        try:
            host = self.headers.get("Host", "")
            if host.split(":")[0] not in ("127.0.0.1", "localhost"):
                raise RequestError(403, "Demo chỉ phục vụ trên localhost.")
            if not post and path in ASSETS:
                filename, content_type = ASSETS[path]
                self.send_data(200, (DEMO / filename).read_bytes(), content_type)
                return
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + host:
                raise RequestError(403, "Nguồn truy cập không hợp lệ.")
            payload = self.read_json() if post else {}
            cookie = None
            with connect(self.server.database) as db:
                if post and path in ("/api/register", "/api/login"):
                    result, cookie = self.authenticate(db, payload, path == "/api/register")
                else:
                    user = self.current_session(db)
                    if not user:
                        raise RequestError(401, "Bạn cần đăng nhập.")
                    result, cookie = self.user_request(db, user, url, post, payload)
            self.respond(result, cookie=cookie)
        except RequestError as error:
            self.respond({"error": str(error)}, status=error.status)

    def user_request(self, db, user, url, post, payload):
        user_id = user["id"]
        model = self.server.model
        if not post and url.path == "/api/session":
            return {"email": user["email"], "presets": model.presets, "model": model.source,
                    "mood": model.mood_source}, None
        if post and url.path == "/api/logout":
            db.execute("DELETE FROM sessions WHERE token=?", (user["token"],))
            return {}, "moodwave=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"
        if post and url.path == "/api/plays":
            track = payload.get("track_id")
            if not isinstance(track, str) or track not in model.track_by_id:
                raise RequestError(404, "Không tìm thấy bài.")
            db.execute("INSERT INTO plays(user_id,track_id) VALUES (?,?)", (user_id, track))
            return {}, None
        if not post and url.path == "/api/tracks":
            return {"tracks": [dict(row) for row in db.execute("SELECT * FROM tracks ORDER BY title")]}, None
        if not post and url.path == "/api/discover":
            trending = db.execute("""
                SELECT tracks.*, COUNT(*) AS play_count
                FROM plays JOIN tracks ON tracks.id=plays.track_id
                WHERE plays.played_at >= datetime('now', '-7 days')
                GROUP BY tracks.id
                ORDER BY play_count DESC, MAX(plays.played_at) DESC, tracks.id LIMIT 6
            """)
            artists = db.execute("""
                SELECT artist, COUNT(*) AS track_count FROM tracks
                GROUP BY artist HAVING COUNT(*) >= 2
                ORDER BY track_count DESC, artist LIMIT 12
            """)
            playlists = dict(db.execute("SELECT mood, COUNT(*) FROM tracks GROUP BY mood"))
            return {
                "trending": [dict(row) for row in trending],
                "artists": [dict(row) for row in artists],
                "playlists": [
                    {**preset, "track_count": playlists.get(preset["id"], 0)}
                    for preset in model.presets
                ],
            }, None
        if not post and url.path == "/api/collection":
            query = parse_qs(url.query)
            key = "mood" if "mood" in query else "artist"
            value = query.get(key, [""])[0]
            sql = "SELECT * FROM tracks WHERE mood=? ORDER BY title" if key == "mood" else (
                "SELECT * FROM tracks WHERE artist=? ORDER BY title"
            )
            return {"tracks": [dict(row) for row in db.execute(sql, (value,))]}, None
        if not post and url.path == "/api/history":
            rows = db.execute("""
                SELECT tracks.*, plays.played_at FROM plays JOIN tracks ON tracks.id=plays.track_id
                WHERE plays.user_id=? ORDER BY plays.played_at DESC, plays.id DESC LIMIT 30
            """, (user_id,))
            return {"tracks": [dict(row) for row in rows]}, None
        if not post and url.path == "/api/journey":
            query = parse_qs(url.query)
            diem = {preset["id"]: (preset["v"], preset["e"]) for preset in model.presets}
            dau, cuoi = query.get("from", [""])[0], query.get("to", [""])[0]
            if dau not in diem or cuoi not in diem:
                raise RequestError(400, "Phải chọn nhóm bắt đầu và nhóm kết thúc.")
            try:
                steps = int(query.get("steps", ["8"])[0])
            except ValueError:
                raise RequestError(400, "Số bước phải là số nguyên.") from None
            if not MIN_STEPS <= steps <= MAX_STEPS:
                raise RequestError(400, f"Số bước phải từ {MIN_STEPS} đến {MAX_STEPS}.")
            return {**model.journey(diem[dau], diem[cuoi], steps),
                    "from": dau, "to": cuoi}, None
        if not post and url.path == "/api/recommend":
            query = parse_qs(url.query)
            try:
                v, e, alpha = [float(query[key][0]) for key in ("v", "e", "alpha")]
                if not all(math.isfinite(x) and 0 <= x <= 1 for x in (v, e, alpha)):
                    raise ValueError()
            except (KeyError, ValueError):
                raise RequestError(400, "Sắc thái, năng lượng và tỷ lệ gu phải nằm trong [0, 1].") from None
            counts = dict(db.execute("SELECT track_id, COUNT(*) FROM plays WHERE user_id=? GROUP BY track_id",
                                     (user_id,)))
            return model.recommend(v, e, alpha, counts), None
        raise RequestError(404, "Không tìm thấy chức năng.")

    def do_GET(self):
        self.dispatch(post=False)

    def do_POST(self):
        self.dispatch(post=True)


def create_server(database, port=8000, model_path=None, profiles_path=None, centroids_path=None):
    model = Recommender(model_path, profiles_path, centroids_path)
    initialize(database, [model.public_track(track) for track in model.tracks])
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.database, server.model = database, model
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "processed" / "moodwave.sqlite3")
    parser.add_argument("--als-model", type=Path)
    parser.add_argument("--mood-profiles", type=Path)
    parser.add_argument("--mood-centroids", type=Path)
    args = parser.parse_args()
    with create_server(args.db, args.port, args.als_model, args.mood_profiles, args.mood_centroids) as server:
        print(f"Moodwave: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

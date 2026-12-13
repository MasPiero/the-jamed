"""Band 3D local server.

Serves this folder (like `python -m http.server`) and adds one endpoint:

    GET /api/yt?url=<YouTube link>

which uses yt-dlp to fetch the audio of that video and sends it back, so the page can
load a song straight from a YouTube link. Listens on 127.0.0.1 only.

Run:  python serve.py            (port 5178)
      python serve.py 8000       (another port)
"""
import http.server
import os
import sys
import tempfile
import threading
import urllib.parse

try:
    import yt_dlp
except ImportError:  # the page still works, only the YouTube box will report the problem
    yt_dlp = None

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(tempfile.gettempdir(), 'band3d-yt')
MAX_SECONDS = 20 * 60          # refuse anything longer than 20 minutes
YT_HOSTS = ('youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com', 'youtu.be')
LOCK = threading.Lock()
MIME = {'.m4a': 'audio/mp4', '.webm': 'audio/webm', '.opus': 'audio/ogg', '.mp3': 'audio/mpeg', '.ogg': 'audio/ogg'}


def is_youtube(url):
    try:
        u = urllib.parse.urlparse(url)
    except ValueError:
        return False
    return u.scheme in ('http', 'https') and (u.hostname or '').lower() in YT_HOSTS


def fetch_audio(url):
    """Download the audio track (no re-encoding) into the cache; returns (path, title)."""
    os.makedirs(CACHE, exist_ok=True)

    def too_long(info, *, incomplete=False):
        d = info.get('duration')
        if d and d > MAX_SECONDS:
            return f'Video terlalu panjang ({int(d // 60)} menit). Maksimal {MAX_SECONDS // 60} menit.'
        return None

    opts = {
        'format': 'bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio',
        'outtmpl': os.path.join(CACHE, '%(id)s.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'noprogress': True,
        'no_warnings': True,
        'match_filter': too_long,
    }
    with LOCK, yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError('Video tidak bisa diambil.')
        if info.get('_type') == 'playlist':
            raise RuntimeError('Itu link playlist. Tempel link satu video saja.')
        path = ydl.prepare_filename(info)
    if not os.path.exists(path):
        raise RuntimeError(too_long(info) or 'Audio tidak berhasil diunduh.')
    return path, info.get('title') or info.get('id') or 'Lagu YouTube'


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def fail(self, code, msg):
        body = msg.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != '/api/yt':
            return super().do_GET()
        url = (urllib.parse.parse_qs(u.query).get('url') or [''])[0].strip()
        if yt_dlp is None:
            return self.fail(500, 'yt-dlp belum terpasang. Jalankan: pip install yt-dlp')
        if not is_youtube(url):
            return self.fail(400, 'Itu bukan link YouTube.')
        try:
            path, title = fetch_audio(url)
        except Exception as e:  # yt-dlp errors: private video, region lock, no network, too long ...
            msg = str(e).replace('ERROR: ', '').strip() or 'Gagal mengambil audio.'
            return self.fail(502, msg[:400])
        ext = os.path.splitext(path)[1].lower()
        with open(path, 'rb') as f:
            data = f.read()
        self.send_response(200)
        self.send_header('Content-Type', MIME.get(ext, 'application/octet-stream'))
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Title', urllib.parse.quote(title))
        self.end_headers()
        self.wfile.write(data)


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5178
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Band 3D: http://localhost:{port}  (Ctrl+C untuk berhenti)', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

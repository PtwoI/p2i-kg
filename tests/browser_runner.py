import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile(mode='w+') as log:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    server = subprocess.Popen([sys.executable,'-m','p2i_kg','--database',str(Path(directory)/'atlas.sqlite3'),'serve','--port',str(port)],stdout=log,stderr=log)
    try:
        for _ in range(300):
            if server.poll() is not None:raise RuntimeError('KG server exited before startup')
            try:
                with urlopen(url+'/api/kg',timeout=1) as response:
                    if response.status == 200:break
            except OSError:time.sleep(.2)
        else:raise RuntimeError('KG server did not become ready')
        subprocess.run(['node','tests/browser.mjs'],cwd=root,env={**os.environ,'P2I_KG_URL':url},check=True,timeout=180)
    except Exception:
        log.seek(0);print(log.read(),file=sys.stderr);raise
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait()


# Exercise the real Pages bundle at the same nested path as production.
from p2i_kg.publication import build_pages

with tempfile.TemporaryDirectory() as directory:
    base = Path(directory)
    output = base / 'apps' / 'p2imap'
    output.parent.mkdir()
    build_pages(output, source_revision='browser-acceptance')
    handler = partial(SimpleHTTPRequestHandler, directory=str(base))
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as static_server:
        thread = Thread(target=static_server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(['node', '--test', 'tests/trace-model.test.mjs'], cwd=root, check=True, timeout=60)
            trace_url = f'http://127.0.0.1:{static_server.server_port}/apps/p2imap/'
            subprocess.run(['node', 'tests/trace-browser.mjs'], cwd=root,
                           env={**os.environ, 'P2I_TRACE_VIEWER_URL': trace_url}, check=True, timeout=180)
        finally:
            static_server.shutdown()
            thread.join()

"""Serve static demo files on loopback only. No uploads or external calls."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
from functools import partial
import webbrowser
if __name__=='__main__':
    handler=partial(SimpleHTTPRequestHandler,directory=str(Path(__file__).resolve().parent))
    with ThreadingHTTPServer(('127.0.0.1',8000),handler) as server:
        url='http://127.0.0.1:8000/#mistakes'
        print('Serving',url,'— press Ctrl+C to stop.')
        webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

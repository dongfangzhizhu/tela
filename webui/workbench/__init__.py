"""Unified workbench backend.

One Python FastAPI process / one public port that hosts:
- the tela console page (assets under /ui, engine API proxied at /v1, /health, /free)
- the H3 director desk SPA at /desk/ (business logic runs in an internal Node worker over a Windows
  named pipe, no TCP port)
- Tela Studio at /studio (its own FastAPI app is reused in-process)

All three UIs are embedded as same-origin iframes in the shell page at /.
"""

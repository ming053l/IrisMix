# IrisMix - Copyright (c) 2026 The IrisMix Authors. SPDX-License-Identifier: CC-BY-NC-4.0
# Non-commercial research and education only; no unlawful or harmful use; cite arXiv 2611.35956. See irismix/terms.py.
"""IrisMix viewer: a browser app (standard library HTTP server + WebGL page) for composing, rendering and editing looks.

  engine   the look engine: cached decompositions, transfer, rendering, layer recovery, exact edits
  server   the HTTP API and static page
  cli      command line entry point (scripts/viewer.py, irismix-viewer)"""

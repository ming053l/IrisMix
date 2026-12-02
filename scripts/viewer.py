# IrisMix - Copyright (c) 2026 The IrisMix Authors. SPDX-License-Identifier: Apache-2.0
# The weights and LayerBeauty are CC BY-NC 4.0 (non-commercial); no unlawful or harmful use; please cite arXiv 2611.35956.
"""IrisMix viewer: an interactive web app for composing, rendering and editing makeup looks (see irismix/viewer/cli.py).

  python scripts/viewer.py                       # http://localhost:7007
  ssh -L 7007:localhost:7007 <user>@<host>       # from your computer, when the viewer runs on a remote GPU machine"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from irismix.viewer.cli import main                           # noqa: E402

if __name__ == '__main__':
    main()

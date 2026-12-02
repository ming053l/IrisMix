# IrisMix - Copyright (c) 2026 The IrisMix Authors. SPDX-License-Identifier: Apache-2.0
# The weights and LayerBeauty are CC BY-NC 4.0 (non-commercial); no unlawful or harmful use; please cite arXiv 2611.35956.
"""IrisMix inference from a checkout (the same as the installed command irismix-infer; see irismix/infer.py).

  python scripts/infer.py --src source.jpg --ref reference.jpg --out out/"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from irismix.infer import main                                 # noqa: E402

if __name__ == '__main__':
    main()

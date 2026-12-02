# IrisMix - Copyright (c) 2026 The IrisMix Authors. SPDX-License-Identifier: Apache-2.0
# The weights and LayerBeauty are CC BY-NC 4.0 (non-commercial); no unlawful or harmful use; please cite arXiv 2611.35956.
"""Licences and terms of use of IrisMix and LayerBeauty: the code is Apache-2.0 (see LICENSE); the weights and LayerBeauty
are CC BY-NC 4.0 (non-commercial). The terms are printed once per process when irismix is imported, written into every
PNG that IrisMix saves (the images are made with the non-commercial weights), and shown in IrisMix Studio."""
import sys

LICENSE = 'Apache-2.0'                      # the code
LICENSE_URL = 'https://www.apache.org/licenses/LICENSE-2.0'
WEIGHTS_LICENSE = 'CC BY-NC 4.0'            # the weights and LayerBeauty
WEIGHTS_LICENSE_URL = 'https://creativecommons.org/licenses/by-nc/4.0/'
PAPER = 'IrisMix: Compositional Makeup Transfer and Editing with Layered Diffusion (arXiv 2611.35956)'
PAPER_URL = 'https://arxiv.org/abs/2611.35956'

TERMS = f"""IrisMix terms of use. The code is licensed under {LICENSE}; the IrisMix weights and LayerBeauty under {WEIGHTS_LICENSE}.
- Weights and LayerBeauty: non-commercial research and education only. Commercial use is not allowed: no selling, no paid
  products or services, and no training of models for commercial use. The face parser used at inference is
  non-commercial as well.
- No unlawful or harmful use. Do not use IrisMix or LayerBeauty in ways that break the law or violate other people's
  rights, such as impersonation, deceptive face edits, harassment, or editing someone's photo without their consent.
  Label edited images where that matters.
- Please cite the IrisMix paper if you use the code, weights or LayerBeauty: {PAPER}, {PAPER_URL}.
- Commercial licensing of the weights or LayerBeauty: contact Chia-Ming Lee (zuw408421476@gmail.com)."""

CITATION = """@misc{lee2026irismix,
  title         = {{IrisMix}: Compositional Makeup Transfer and Editing with Layered Diffusion},
  author        = {Lee, Chia-Ming and Chang, Ming-Ching and Li, Xin and
                   Shuai, Hong-Han and Liu, Yu-Lun and Hsu, Chih-Chung},
  year          = {2026},
  eprint        = {2611.35956},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.35956}
}"""

_shown = False


def notice(stream=None):
    """Print the terms once per process (stderr, so piped outputs stay clean)."""
    global _shown
    if not _shown:
        _shown = True
        print(TERMS, file=stream or sys.stderr, flush=True)


def png_info():
    """PNG text chunks for every image IrisMix writes: software, licence, terms and the paper to cite. Pixels unchanged."""
    from PIL.PngImagePlugin import PngInfo
    p = PngInfo()
    p.add_text('Software', 'IrisMix (https://github.com/ming053l/IrisMix)')
    p.add_text('License', f'made with the IrisMix weights, {WEIGHTS_LICENSE} ({WEIGHTS_LICENSE_URL}); non-commercial use only')
    p.add_itxt('Terms', TERMS)
    p.add_text('Citation', f'{PAPER}, {PAPER_URL}')
    return p

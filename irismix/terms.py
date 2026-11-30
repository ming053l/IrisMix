# IrisMix - Copyright (c) 2026 The IrisMix Authors. SPDX-License-Identifier: CC-BY-NC-4.0
# Non-commercial research and education only; no unlawful or harmful use; cite arXiv 2611.35956. See irismix/terms.py.
"""Licence and terms of use of IrisMix (code, weights) and LayerBeauty. They are part of the software: the terms are
printed once per process when irismix is imported, written into every PNG that IrisMix saves, and shown in IrisMix Studio.
Removing or hiding them does not change the licence (CC BY-NC 4.0, see LICENSE)."""
import sys

LICENSE = 'CC BY-NC 4.0'
LICENSE_URL = 'https://creativecommons.org/licenses/by-nc/4.0/'
PAPER = 'IrisMix: Compositional Makeup Transfer and Editing with Layered Diffusion (arXiv 2611.35956)'
PAPER_URL = 'https://arxiv.org/abs/2611.35956'

TERMS = f"""IrisMix terms of use. By using the IrisMix code, weights or LayerBeauty you agree to the following.
- Non-commercial only. The code, the weights and LayerBeauty are licensed under {LICENSE} for non-commercial research and
  education. Commercial use is not allowed: no selling, no paid products or services, and no training of models for
  commercial use.
- No unlawful or harmful use. Do not use IrisMix or LayerBeauty in ways that break the law or violate other people's
  rights, such as impersonation, deceptive face edits, harassment, or editing someone's photo without their consent.
  Label edited images where that matters.
- Citation is required. Any paper, report, code, model or dataset that uses the IrisMix code, weights or LayerBeauty must
  cite the IrisMix paper: {PAPER}, {PAPER_URL}."""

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
    p.add_text('License', f'{LICENSE} ({LICENSE_URL}); non-commercial use only')
    p.add_itxt('Terms', TERMS)
    p.add_text('Citation', f'{PAPER}, {PAPER_URL}')
    return p

# qr-recover

Standalone [Agent Skill](https://agentskills.io) for recovering partially redacted, pixelated, blurred, or occluded QR codes (Versions 1–10, ECC L/M/Q/H) using projective geometry, linear-light PSF calibration, Reed–Solomon GF(2) parity equations, and Ordered Statistics Decoding (OSD).

## Requirements

- `python3` with `numpy`
- ImageMagick (`magick`)
- `clang` or `gcc` (to compile `scripts/solve_osd`)
- `qrencode` (optional, for matrix cross-verification)

## Installation

Copy or clone this directory into your agent's skills folder (e.g., `.agents/skills/qr-recover`, `~/.agents/skills/qr-recover`, or `~/.claude/skills/qr-recover`) and optionally pre-build the C solver:

```bash
make -C scripts
```

## CLI Usage

Inspect detected QR geometry, readable unredacted bytes, and padding bounds:

```bash
python3 scripts/recover_qr.py inspect <image_path>
```

Recover and verify a redacted QR code:

```bash
python3 scripts/recover_qr.py solve <image_path> \
  --prefix "https://example.com/" \
  -o recovered_qr.png \
  --json-out result.json
```

See `python3 scripts/recover_qr.py solve --help` for `--box`, `--corners`, `--margin`, `--suffix`, `--charset`, `--pad-from`, `--no-ascii-msb`, `--no-mosaic`, `--no-color-overlay`, and `--extra-image`.

## Structure

- `SKILL.md` — Agent Skill entrypoint, workflow, and verification gates
- `references/recovery-principles.md` — QR layout, GF(2) erasure bounds, priors, and OSD theory
- `references/redaction-playbook.md` — Tactics for defeating mosaic, blur, overlays/logos, solid bars, and JPEG ringing
- `scripts/` — Self-contained Python + C recovery pipeline (`recover_qr.py`, `qr_spec.py`, `vision.py`, `osd_solver.py`, `solve_osd.c`, `Makefile`)

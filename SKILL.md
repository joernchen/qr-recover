---
name: qr-recover
description: >-
  Standalone toolkit and methodology to recover partially redacted, pixelated,
  blurred, or occluded QR codes using projective geometry, linear-light PSF
  calibration, Reed-Solomon GF(2) parity equations, and Ordered Statistics
  Decoding (OSD). Use when asked to decode, unpixelate, deblur, or reconstruct
  a damaged, cropped, or redacted QR code, or to assess whether an erasure can
  be mathematically defeated.
compatibility: >-
  Requires python3 with numpy, ImageMagick (magick), clang or gcc to build
  scripts/solve_osd, and optionally qrencode for matrix cross-verification.
metadata:
  standard: https://agentskills.io
  version: "1.0"
---

# QR Redaction Recovery

Self-contained pipeline for recovering partially obscured QR codes (Versions 1–10, ECC L/M/Q/H) and proving mathematical bounds when erasures exceed Reed–Solomon + side-channel capacity.

For general QR cryptanalysis/coding theory, read [Recovery Principles](./references/recovery-principles.md). For attack vectors against specific visual redactions, read [Redaction Defeat Playbook](./references/redaction-playbook.md).

## 1. Setup

Compile the bundled C OSD/simulated-annealing solver once from this skill directory:

```bash
make -C ./scripts
```

(`scripts/osd_solver.py` will also auto-compile `scripts/solve_osd` next to itself on first run if `clang` or `gcc` is in `PATH`.)

## 2. General QR Recovery Workflow

### Step A — Geometry, Format & Erasure Triage
Inspect the image before guessing payloads or masks:

```bash
python3 ./scripts/recover_qr.py inspect <image_path>
```

Check:
1. **Alignment (`fp_acc` & `fmt_dist`)**: Confirm `fp_acc ≈ 1.000` and `fmt_dist == 0`. For heavy keystoning, occluded corners, or warm paper shadows, supply manual module-center landmarks `--corners tl_x,tl_y,tr_x,tr_y,bl_x,bl_y[,al_x,al_y]` and/or `--version`.
2. **Redaction Classification**: Note whether the occlusion leaks spatial/tonal signal (mosaic, blur, translucent overlay) or destroys it completely (opaque bar, cut-out logo, solid white-out/black-out). For solid fills or manual regions, pass `--box x0,y0,x1,y1 --no-mosaic`.
3. **Erasure Budget (`U` vs `RS parity`)**: Compare `Unknown data/EC bits U_raw` to `RS parity rows = 8 * M_ec`:
   - `U <= rank(H_rs)` (`K_free = 0`): Uniquely solvable via pure GF(2) algebra.
   - `U > rank(H_rs)` (`K_free = U - rank(H_rs) > 0`): Requires structural bitstream priors, physical PSF modeling inside the occlusion, or multi-image fusion.

### Step B — Defeating Redactions by Type

| Redaction Type | Residual Signal | Defeat Strategy |
| :--- | :--- | :--- |
| **Pixelation / Mosaic** | Linear-light block averages | Calibrate `(sig, ox, oy, gamma, iw, ib)` + joint GF(2) `OSD-0..4` + `z`-SA (`solve`). |
| **Gaussian / Lens Blur** | Continuous neighbor bleed | Local mean subtraction for sharp boundary extraction (`0` false hard bits) + blur PSF / soft-correlation scoring over `K_free` RS subspace. |
| **Colored Sticker / Hologram** | Saturated chroma (`S > 0.25`) or bright foil | Auto HSV chroma mask + morphological dilation + structural priors; exclude bright edge PSF halo (`~1–2 px`) or adjust border threshold upward where white sticker bleeds onto adjacent dark modules. |
| **Physical Object & Shadow** | Object opaque; cast shadow retains local contrast | Mask foreground object (`R - B` for metallic coins, circle/polygon); recover modules inside cast shadows via small-window (`3×3` module) local min/max contrast while excluding the steep shadow-rim gradient band. |
| **Black Marker Scribble** | Asymmetric Z-channel (`0 -> 1` only) | Black ink never turns a dark module light: keep all light modules (`val > thr_light`) as hard `0`s globally, and mark marker-core + 1-module halo as `-1` unknown. |
| **Center Logo / White Cutout** | None inside logo | Higher ECC (`M/Q/H`) + `ASCII MSB=0` + `0xEC/0x11` pad priors; exclude low-gradient logo modules so `0` logo-false-bits enter GF(2). |
| **Solid Black / White Bar** | None (`#000000` / `#fefefe`) | **JPEG trap**: dilate solid fills by `>= 6–7 px` to avoid false `0`s from `8×8` DCT ringing. Solve if `K_free` collapses under priors; otherwise report exact GF(2) degrees of freedom. |
| **Curved / Bowed Receipt** | Non-planar edge widening | Fit a 4-corner bilinear warp (instead of planar homography) when an occluded `AL` causes `BR` widening to bend `c = 6` timing dots, plus a planar illumination threshold `thr(x, y)` with `|val - thr|` margin exclusion. |
| **Multiple Crops / Paired QRs** | Complementary bits or cryptographic link | Pass `--extra-image <path>` to fuse frames, or use an unredacted paired QR (e.g., public Bitcoin address) to verify/disambiguate candidate private keys (`WIF` Base58Check + `secp256k1` P2PKH) and infer shared `ECC`/`mask`/URI priors (`bitcoin:<addr>`). |

### Step C — Run Solver with Verified Priors

```bash
python3 ./scripts/recover_qr.py solve <image_path> \
  --prefix "https://example.com/" \
  -o recovered_qr.png \
  --json-out result.json
```

Useful precision flags:
- `--prefix <STR>` / `--suffix <STR>` / `--charset {hex,HEX,digits,alnum,base58,ascii}`: constrain known Byte-segment plaintext structure (non-mosaic `--charset` supports echelon byte-pruned DFS up to `K_free <= 32`; for multi-block QR codes with `K_free > 32` globally, decompose per RS block first).
- `--pad-from <CW>` / `--no-auto-pad`: fix or disable `0xEC / 0x11` tail padding (disable or raise if a trailing Numeric/Alphanumeric sub-segment precedes the terminator).
- `--no-ascii-msb`: disable `MSB = 0` for non-ASCII UTF-8 payloads.
- `--no-color-overlay`: disable HSV saturation masking on warm/tinted paper photos without colored stickers.
- `--margin <px>`: safety border around `--box` (increase to `6+ px` near JPEG white-out or clipped bar rows).
- `--max-osd <k>` / `--sa-runs <n>`: widen OSD search (`k=4, n=48` default) when `K_free` is large (`20..60`).

## 3. Mandatory Verification & Honest Reporting

Never claim a unique recovery unless **all four checks pass**:
1. `RS_nonzero_syns = 0` across all Reed–Solomon blocks.
2. `primary_unredacted_diffs = 0` (and `0` diffs against any `--extra-image`).
3. `valid=True/True` (`valid_structure` and `valid_padding` in ISO/IEC 18004 segment decoding).
4. Either `K_free == 0`, or a clear RMSE/correlation/cryptographic margin separates `[0]` from `[1]` (e.g. Base58Check + paired `secp256k1` address match, plus `qrencode_match=True` or exact codeword parity—note `qrencode` may pick a different mask ID on identical data+EC codewords).

If solid redactions leave `K_free > 0` with no side-channel signal and multiple valid payloads match all constraints, report **only** what is mathematically invariant (version, ECC, mask, recovered prefix/bytes, exact `U`, `M_rs`, `K_free`, and surviving possibilities) rather than guessing ambiguous characters. Always distinguish solvable QR erasures from non-recoverable text-only redactions (e.g., `12` missing middle WIF characters with no QR code).

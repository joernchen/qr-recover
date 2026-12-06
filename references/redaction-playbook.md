# QR Redaction Defeat Playbook

Different redaction tools destroy fundamentally different amounts of physical information. Always classify the redaction mechanism before deciding your constraint and solver strategy.

---

## 1. Axis-Aligned Pixelation / Mosaic

**Why it fails as a redaction**: Each `C×C` mosaic block computes a deterministic spatial average of underlying QR modules. Even though individual modules shrink below block size, neighboring blocks overlap module boundaries (`cell_w, cell_h` misaligned with module pitch), creating linear constraints on combinations of adjacent hidden bits.

### Defeat Technique
1. **Detect exact mosaic grid**: Locate periodic horizontal/vertical step discontinuities via interior gradient autocorrelation (`detect_mosaic_box`, `refine_mosaic_grid`), keeping sub-pixel origin `(ox, oy)` and cell size `(cell_w, cell_h)` accurate to `< 0.5 px`.
2. **Calibrate physical response `(sigma, ox, oy, gamma, I_white, I_black)`**:
   - **Critical trap**: Most image editors and camera pipelines blur/downsample in **linear light** (`gamma ≈ 2.2`) rather than sRGB intensity (`gamma = 1.0`). Computing mosaic averages in sRGB space biases mixed `50/50` black-white cells by ~25–30 gray levels (`0.5^(1/2.2) ≈ 0.73`), throwing off soft bit likelihoods!
   - Calibrate `I_black, I_white, gamma`, pre-filter blur `sigma`, and sub-pixel shifts `(ox, oy)` directly on **partially unredacted boundary mosaic cells** whose underlying QR bits are already known (`cal_rmse ≈ 15–20` is typical on JPEG-compressed photos).
3. **Joint GF(2) OSD + Simulated Annealing**:
   - Compute continuous linear-light least squares `y_cont` using the calibrated PSF matrix $W$.
   - Score candidates across both interior cells (`int_rmse`) and mixed edge cells (`w_rmse`) over `OSD-0..4` + multi-restart `z`-SA.
   - Look for a decisive RMSE gap between rank `[0]` (often `< 20`) and rank `[1]` (`> 28–30`), plus `valid=True/True` segment decoding.

---

## 2. Gaussian Blur, Motion Blur, or Out-of-Focus Regions

**Why it fails as a redaction**: Convolution with a low-pass PSF preserves low-frequency linear combinations of modules and leaves strong intensity contrast around runs of identical modules (`2×2` or `3×3` blocks, finders, timing bars).

### Defeat Technique
1. **Keep 0% false hard bits**: Measure local gradient energy (`|∇I|`) across the symbol. **Never** feed soft/blurred modules into `mod_known` as hard `0`/`1` bits—a single misclassified blurred bit makes the `GF(2)` parity system inconsistent or selects the wrong RS coset!
2. **Illumination normalization for sharp regions**: Subtract a local box mean (`rad ≈ 2.2 × module_pitch`) so slanted photos or vignette shadows on the sharp side don't distort thresholding.
3. **Subspace collapse + Soft PSF correlation**:
   - First solve `H_U x_U = rhs` using ONLY crisp modules + structural priors (`ascii_msb=True`, `pad_from`). Often `K_free` is already very small (`K_free <= 15`).
   - Score all $2^{K_{\text{free}}}$ (or `OSD-0..4`) RS-valid matrices against the blurred region using normalized intensity sign/correlation (`∑ ±norm[y_i, x_i]`) or full `G_sigma * render(M)` convolution RMSE. Even heavy Gaussian blur separates the true payload by ~30–50% correlation margin over incorrect RS cosets.

---

## 3. Partial Graphic Overlays, Stickers, & Center Logos

**Why it succeeds or fails**: Colored icons, red warning triangles, emoji, or brand logos (`"ca"`, app badges) cover a contiguous patch without leaking intensity beneath the opaque sticker. Recovery relies entirely on ECC redundancy + structural priors + unoccluded modules elsewhere.

### Defeat Technique
1. **Colored Overlay Masking**:
   - Auto-detect non-gray ink via HSV saturation (`S > 0.25`) or RGB channel spread (`max-min`), and **dilate by 2–4 px** to cover anti-aliased sticker halos (`detect_color_overlay_mask`).
   - **Bright Sticker-Edge PSF Halo**: White or holographic security stickers (`I ≈ 240–255`) bleed `+20..30` gray levels onto immediately adjacent dark modules (`r`/`c` within `1–2 px` of the sticker rim). Using the global metal/paper threshold on that adjacent ring misclassifies dark `1` modules as `0`s—either raise the threshold locally along the rim or exclude border modules within `1.5 px` of the sticker until all visible fixed patterns reach `100%`.
   - **False-positive check**: Warm indoor paper photos can have subtle chroma tint—pass `--no-color-overlay` if no colored graphic actually covers the QR code.
2. **Achromatic / Logo Cutouts**:
   - White cutouts or monochrome logos lack saturation. Detect them via **near-zero local gradient energy** (`max(|∇I|) < thr`) across contiguous multi-module patches, and exclude both the cutout and its blurred text border before running `build_gf2_system`.
3. **Combine with Minimal Structural Priors**:
   - Try `--auto` (`ASCII MSB=0` + `pad_scan` + visible prefix). For CTFs/tokens (`flag{...}`, UUIDs, hex strings), supply `--prefix`, `--suffix`, and `--charset` to inject extra linear $GF(2)$ equations per character.

---

## 4. Solid Opaque Rectangles (Black-Out / White-Out Bars & Brush Strokes)

**Information-theoretic limit**: Solid `#000000` or `#fefefe` rectangles erase all pixel entropy underneath. Unlike mosaic or blur, no sensor forward model can recover bits inside a solid fill—only Reed–Solomon parity (`8 * M_ec` bits) + bitstream priors can reconstruct them.

### Defeat Technique & Critical Pitfalls
1. **White-Out Over JPEG (`8×8` DCT Ringing Trap)**:
   - When an editor draws solid white rectangles (`rgb(254,254,254)` or `255`) onto a JPEG QR image and re-saves (or re-compresses as JPEG), JPEG `8×8` DCT blocks spanning the cut line bleed `206..255` compression ringing up to **6–7 pixels** past the solid rectangle edge!
   - If you trust any non-`254` white pixel within `1–5 px` of a white-out patch as an unredacted `0`, **erased black `1` modules clipped near the edge will be mislabeled as hard `0`s**, breaking RS recovery!
   - **Fix**: Detect `3×3` solid-fill seeds (`== 254` or `== 255`) and dilate by `>= 6–7 px` (`--margin` equivalent), verifying **`0` false `0`s on all intact `fp == 1` fixed-pattern modules** before accepting un-erased `0`s.
2. **Black Bar Clipping on Boundary Rows**:
   - Solid horizontal/vertical bars frequently clip half of a row/column on entry and exit (`bar_y` bisecting module cores). Sample with `--margin` `>= 0.6 × module_pitch` (`4–6 px` on ~8 px modules) and verify `0` mismatches on intact trailing `0xEC / 0x11` pad codewords before running `solve`.
3. **Recognizing True Non-Recoverability**:
   - Example 1 (V8-L, solid `"Redacted"` bar covering `52%` of rows): `U = 966` unknown bits vs `384` RS parity bits (`K_free = 582`) $\rightarrow$ strictly impossible without external plaintext.
   - Example 2 (V2-M, heavy white-out boxes over shortlink): even recovering every un-erased `0` (`dil=6`) plus `https://`, `ASCII MSB=0`, `0xEC` leaves `U = 158` vs `128` (`K_free = 30`), and fixing `qrco.de/` still leaves `K_free = 13` (`40` valid alphanumeric slugs). Report exact bounds and constrained bytes rather than hallucinating a random slug.

---

## 5. Multi-Frame / Cropped Low-Res Photos

- Multiple screenshots, tilted video frames, or cropped corners can each cover different parts of a QR code. Pass `--extra-image <frame2>` (or intersect decoded `mod_raw` grids in canonical `(r, c)` coordinates) to drop `U` below `8 * M_ec` and verify `0` cross-frame conflicts.

---

## 6. Asymmetric Marker Scribbles (Z-Channel Occlusion)

**Why it fails as a redaction**: Dark pen or marker strokes over white paper can only turn light `0` modules dark (`0 -> 1`); they can **never** turn an underlying dark `1` module light.

### Defeat Technique
1. **Keep all light modules globally**: Every unshadowed light module (`val > thr_light`) is a guaranteed hard `0` everywhere in the matrix—even between narrow scribble loops.
2. **Mask only dark marker cores + halo**: Identify marker strokes (typically darker than printed toner, e.g. `val < 27`, or contiguous diagonal stroke clusters) and set only `(marker_core ∪ 1-module halo) & (val <= thr_light)` to `-1` unknown. Because half of all modules under a scribble remain `0` or sit outside the stroke, `U` typically drops well below `8 * M_ec` (`K_free = 0`).

---

## 7. Physical 3D Objects, Cast Shadows, & Curved Paper Receipts

**Common pitfalls**:
- **Foreground object vs cast shadow**: A metallic coin or finger completely occludes pixels underneath (`R - B > 20` on gold/bronze coins over neutral paper, or explicit circle/polygon mask), whereas its **cast shadow** on the paper only attenuates illumination while preserving printed QR contrast (`dark ≈ 10..70`, `shaded paper ≈ 140..190`).
- **Shadow-rim false bits**: A wide sliding-window threshold spanning the shadow rim mixes `230` (bright paper) with `90` (shaded white paper), flipping shadowed `0`s into false `1`s. Use a tight `3×3`-module local `(min, max)` threshold requiring `(local_w - local_b) >= 65` and `|val - local_thr| >= 25`, or conservatively expand the rim exclusion radius until `inconsistent = False`.
- **Curved / bowed paper**: When an alignment pattern (`AL`) is occluded and the receipt widens/curls at the bottom, extrapolating `BR` with a planar homography distorts `col 6` timing dots vertically. Use a 4-corner bilinear warp with planar illumination `thr(x, y)` and `|val - thr| >= 25..30` margin exclusion.
- **Quiet-zone blur on outer columns**: Low-resolution photos (`~3.5–4 px/module`) often brighten outer-edge `col N-1` dark modules toward the threshold; mark an uncertain outer column `-1` and let RS parity solve it (`K_free = 0`).

---

## 8. Paired-QR Cryptographic Cross-Verification (Crypto Wallets)

**How an unredacted paired QR helps decode a redacted one**:
1. **Shared encoder priors**: Paper/steel wallets typically generate both QR codes with the same encoder settings (identical `ECC` level, often identical `mask_id`, `BYTE` mode, and physical module pitch/perspective on the same substrate).
2. **Cryptographic oracle & collision breaking**:
   - When a redacted private-key QR (e.g., obscured by a tamper-evident hologram or coin) leaves `K_free > 0` across RS blocks, per-block echelon Base58 DFS + 32-bit WIF `SHA256(SHA256(...))` checksum filtering narrows billions of GF(2) solutions to `~1` candidate.
   - Deriving the `secp256k1` P2PKH address (`Base58Check(0x00 || RIPEMD160(SHA256(PubKey)))`, uncompressed for `5...` WIFs, compressed for `K.../L...` WIFs) against the unredacted public-address QR breaks any 32-bit checksum collision and proves exact recovery (`2^-160` false-positive rate).
   - Conversely, if the private-key QR is unredacted and the address QR is heavily obscured (`V3-L`, `K_free` large), deriving the address fixes the plaintext (`addr` or `bitcoin:<addr>`) and lets you verify `0` diffs against the visible address QR modules.
3. **Text-only redactions remain hard**: If the private key appears *only* as redacted text (no private-key QR on the receipt) with `m` middle Base58 characters hidden (e.g. `m = 12`), the search space is `58^m / 2^32` (`~3.3 × 10^11` elliptic-curve multiplications for `m = 12`), which is not solvable by RS algebra.

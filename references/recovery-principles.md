# General QR Code Recovery Principles

## 1. QR Anatomy & Projective Geometry

Every QR symbol (ISO/IEC 18004, Versions `V = 1..40`, grid size `N = 4V + 17`) separates into:
- **Fixed function patterns** (deterministic given `V` alone): `7×7` top-left (`TL`), top-right (`TR`), and bottom-left (`BL`) finder patterns, `1`-module white separators, row/column `6` timing lines, dark module `(4V + 9, 8)`, and `5×5` alignment patterns (`(N-7, N-7)` in V2–V6; multi-grid in V7+).
- **Format Information (`15` bits, `BCH(15, 5)` XOR `0b101010000010010`)**: Encodes `2`-bit ECC level (`L/M/Q/H`) and `3`-bit mask (`0..7`). Stored **twice**:
  - Copy 1 around `TL` (`row 8, cols 0..8` skipping col 6; `col 8, rows 7..0` skipping row 6).
  - Copy 2 split between `BL` vertical (`col 8, rows N-1..N-7`) and `TR` horizontal (`row 8, cols N-8..N-1`).
  - Even if one finder or quadrant is completely destroyed, intact bits from the other copy + minimum Hamming distance over all 32 valid format codewords uniquely identify `(ECC, Mask)` in most partial-redaction cases.
- **Data & EC Modules**: Zig-zag 2-column snaking upward/downward from `(N-1, N-1)` skipping fixed patterns, XORed with the mask predicate `M(r, c)`, then interleaved across `B = B1 + B2` Reed–Solomon blocks into logical order.

**Perspective, Curvature & Lighting Rule**: Always fit an `8`-DOF projective homography `H` mapping module coordinates to pixel coordinates using at least 4 landmarks (`TL, TR, BL` finder centers plus bottom-right `AL` center, or refined sharp fixed-pattern optimization). Two critical real-world failure modes:
- **Curved / bowed paper receipts** (with occluded `AL`): if the bottom edge widens relative to the top, extrapolating `BR` with a planar homography introduces a projective $h_{21}$ term that shifts `col 6` timing dots vertically. Switch to a **4-corner bilinear warp** $P(u, v) = (1-u)(1-v)P_{00} + u(1-v)P_{10} + (1-u)v P_{01} + u v P_{11}$ (keeping left-edge vertical spacing linear while widening `BR`) and drop modules within `|val - thr| < margin` (`20–30` gray levels) near bowed edges so RS parity resolves them cleanly.
- **Uneven lighting & cast shadows**: global thresholding misclassifies shaded white modules and glare-washed black modules. Fit a planar threshold surface `thr(x, y) = 0.5 * (w_plane(x, y) + b_plane(x, y))` across fixed modules for smooth shading, or use small-window (`3×3` module) local min/max contrast (`local_w - local_b >= 65`) inside cast shadows while excluding the steep shadow-rim transition band.

## 2. GF(2) Linear System & The Erasure Bound

Reed–Solomon parity over $GF(2^8)$ is linear over $GF(2)$ (`1` byte = `8` binary variables, generator polynomial multiplication = `8×8` binary matrix). Collecting all `M_ec` EC bytes across all interleaved blocks gives an `8*M_ec × N_bits` binary parity-check matrix $H_{\text{rs}}$ satisfying $H_{\text{rs}} \cdot x = 0 \pmod 2$.

Partition the codeword bits into:
- **Known unredacted bits ($x_K$)** from confident unoccluded modules (`mod_known != -1`),
- **Unknown bits ($x_U$)** of count `U`.

Moving known bits to the right-hand side yields the inhomogeneous $GF(2)$ system:
$$H_U \cdot x_U = rhs \pmod 2$$

By rank–nullity:
- If $\operatorname{rank}(H_U) = U$ (`K_free = 0`), Gaussian elimination over $GF(2)$ yields the **unique** solution purely algebraically—even with zero signal inside the redacted box.
- If `K_free = U - rank(H_U) > 0`, the valid RS codewords form an affine subspace:
  $$x_U = y_{\text{const}} \oplus G^T z, \quad z \in \{0,1\}^{K_{\text{free}}}$$
  Every vector $z$ produces a QR code with **zero Reed–Solomon syndrome errors**. When $K_{\text{free}} > 0$, you must supply extra linear equations (structural priors), decompose per RS block, and/or rank $z$ via an accurate physical or cryptographic side-channel objective.

### Per-Block RS Decomposition & Echelon Byte-Pruned DFS
In multi-block QR symbols (e.g., V6-H has 4 interleaved `(43, 15, 28)` RS blocks), $H_{\text{rs}}$ is strictly block-diagonal over each block's `(data + EC)` bits. Even when global `K_free` is huge (e.g. `82` bits across all 4 blocks), solving each block independently often reveals `K_free = 0` on one block (fixing a suffix/checksum directly) and `K_free = 12..32` on others. Putting a block's data-projected generator matrix $G_{\text{data}}$ into left-to-right RREF over segment bits guarantees that once the search crosses bit `p_{d+1}`, all earlier character bytes are finalized—allowing immediate charset pruning (e.g., Base58 survival `58/128 ≈ 0.453` per byte) to collapse `2^32` branches in milliseconds.

## 3. Structural Bitstream Priors (and Common Pitfalls)

1. **Header (`Mode + CCI`)**: Byte mode (`0100`) uses an 8-bit count in V1–V9 (16-bit in V10+). Even partial header bits often lock exact payload length (`len <= data_cw - 2`).
2. **ASCII `MSB = 0`**: Every ASCII Byte-segment character (`0x20..0x7E`) forces bit 7 = `0`, injecting `1` linear $GF(2)$ equation per unknown ASCII byte. Disable with `--no-ascii-msb` if UTF-8 bytes `>= 0x80` may occur.
3. **Prefixes, Suffixes & Charsets**:
   - Known protocol/domain hints (`http://`, `https://`, `bitcoin:<addr>`, `flag{...}`, partial readable bytes around a box) add `8` equations per fixed byte. Note that bare Bitcoin P2PKH addresses (`34` chars) fit in V3-L (`55` data CWs) or V4-H (`36` data CWs), whereas `bitcoin:<addr>` URIs (`42` chars) fill V3-L (`44` data CWs before `0xEC/0x11` tail).
   - Restricted charsets (`hex`: `0x20` bit `= 1`; `digits`: bits `[6,5,4] = [0,1,1]`; `base58`: excludes `0, O, I, l` and non-alphanumeric bytes) inject linear parity equations or prune echelon DFS mid-search.
   - **Bitcoin WIF Private Keys**: Uncompressed WIF (`51` chars, `BYTE` 51) always begins with `'5'` and its second character is restricted to `'H'`, `'J'`, or `'K'` (`0x80 || 32-byte key || 4-byte double-SHA256 checksum`); compressed WIF (`52` chars) begins with `'K'` or `'L'` (`0x80 || 32-byte key || 0x01 || 4-byte checksum`). The embedded 32-bit `SHA256(SHA256(...))` checksum plus any paired `secp256k1` P2PKH address provides a `32 + 160`-bit cryptographic oracle over surviving RS/Base58 candidates.
4. **Terminator & Padding (`0xEC, 0x11`) Pitfall**:
   - Standard encoding appends a `0000` terminator (0–4+ zero-pad bits to byte boundary), then alternates `0xEC` and `0x11` to capacity.
   - **Never blindly lock `pad_from` directly at the end of a Byte segment without checking `pad_scan`!** Encoders frequently optimize short trailing numeric IDs (e.g., `?id=49158`) by switching from `BYTE (0100)` to a `NUMERIC (0001)` or `ALPHANUMERIC (0010)` segment before the terminator. Inspect visible trailing codewords first (`pad_scan`) and only start `0xEC/0x11` where `0xEC/0x11` actually begins.

## 4. Linear-Light Forward Modeling & Ordered Statistics Decoding (OSD)

Naive per-bit guessing in $x_U$-space (`2^U` space) gets trapped in local minima caused by $GF(2)$ parity constraints once `U > 100`. OSD solves this by parameterizing **only valid RS codewords** $z \in \{0,1\}^{K_{\text{free}}}$:

1. Solve an unconstrained continuous relaxation ($y_{\text{cont}} \in [0, 1]^U$) against the observed occlusion pixels (`ridge`-regularized least squares $W^T M W$ where $W$ is the linear PSF Jacobian).
2. Measure per-bit Fisher reliability $R_i = (2 y_{\text{cont},i} - 1)^2 \cdot (W^T M W)_{ii}$.
3. Sort columns of $H_U$ in **ascending** order of $R_i$ before $GF(2)$ RREF so:
   - Dependent pivot columns (algebraically solved without error-prone rounding) hold the **least reliable** bits,
   - The `K_free` independent basis columns $z$ hold the **highest-confidence** bits (`z_0 = round(y_cont[free])`).
4. Search nearby `z` vectors via bounded-weight perturbations (`OSD-0..4` around `z_0`) followed by $GF(2)$ `2-opt` and simulated annealing in `z`-space, evaluating candidate matrices through the calibrated forward sensor model `||obs - forward(M)||^2`.

## 5. Verification & Non-Recoverability Discipline

Before reporting a recovered payload:
- Confirm `0` RS syndrome errors across every interleaved block.
- Confirm `0` module mismatches against all high-confidence unoccluded regions across all available photos (`--extra-image`).
- Confirm `valid_structure=True` and `valid_padding=True` in segment decoding.
- Cross-check with `qrencode` (`_check_qrencode_match` or full codeword equality—note encoders may select a different mask ID on identical data+EC codewords).

When an image fails recovery (`K_free > 0` without side-channel separation), verify carefully whether any unredacted `0`/`1` constraint was missed *without* introducing false hard bits, and report the exact `(U, rank(H_rs), K_free)` gap transparently.

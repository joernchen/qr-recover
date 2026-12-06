"""Image geometry, QR finder/alignment detection, redaction/mosaic detection, and calibration."""

import re
import subprocess
from typing import Dict, List, Optional, Tuple
import numpy as np

import qr_spec


def parse_pnm_header(buf: bytes, magic: bytes) -> Tuple[int, int, int, int]:
    """Parse binary Netpbm (P5/P6) header, skipping `#` comment lines, returning (w, h, maxv, offset)."""
    n = len(buf)
    i = 0
    tokens: List[bytes] = []
    while len(tokens) < 4 and i < n:
        ch = buf[i : i + 1]
        if ch == b"#":
            nl = buf.find(b"\n", i)
            if nl == -1:
                break
            i = nl + 1
        elif ch in (b" ", b"\t", b"\r", b"\n"):
            i += 1
        else:
            j = i
            while j < n and buf[j : j + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
                j += 1
            tokens.append(buf[i:j])
            i = j
    if len(tokens) != 4 or tokens[0] != magic or i >= n or buf[i : i + 1] not in (b" ", b"\t", b"\r", b"\n"):
        raise ValueError(f"Failed to parse {magic.decode('ascii', 'replace')} header")
    # Netpbm spec: exactly one whitespace byte separates maxv from raw pixel raster
    return int(tokens[1]), int(tokens[2]), int(tokens[3]), i + 1


def load_grayscale(path: str) -> np.ndarray:
    """Load an image as float64 grayscale (H, W) in [0, 255] via ImageMagick."""
    p = subprocess.run(
        ["magick", path, "-strip", "-colorspace", "Gray", "-depth", "8", "pgm:-"],
        capture_output=True,
        check=True,
    )
    w, h, _, off = parse_pnm_header(p.stdout, b"P5")
    return np.frombuffer(p.stdout[off:], dtype=np.uint8).reshape(h, w).astype(np.float64)


def load_rgb(path: str) -> np.ndarray:
    """Load an image as uint8 sRGB (H, W, 3) via ImageMagick."""
    p = subprocess.run(
        ["magick", path, "-strip", "-colorspace", "sRGB", "-depth", "8", "ppm:-"],
        capture_output=True,
        check=True,
    )
    w, h, _, off = parse_pnm_header(p.stdout, b"P6")
    return np.frombuffer(p.stdout[off:], dtype=np.uint8).reshape(h, w, 3)


def _dilate_mask(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            ys0 = slice(max(0, -dy), h + min(0, -dy))
            xs0 = slice(max(0, -dx), w + min(0, -dx))
            out[ys, xs] |= mask[ys0, xs0]
    return out


def detect_color_overlay_mask(
    rgb: np.ndarray,
    H: Optional[np.ndarray] = None,
    N: Optional[int] = None,
    chroma_thr: int = 18,
    dilate_px: int = 1,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detect a saturated graphic overlay on top of a grayscale QR code.

    Returns (raw_occ_mask, dilated_occ_mask) if >= 1% of QR pixels are high-chroma
    (> 25) while >= 40% are grayscale (<= 15); otherwise None.
    """
    h, w, _ = rgb.shape
    chroma = np.max(rgb, axis=2).astype(int) - np.min(rgb, axis=2).astype(int)
    if H is not None and N is not None:
        xs_i, ys_i = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        u, v = apply_H(np.linalg.inv(H), xs_i.ravel(), ys_i.ravel())
        in_qr = ((u >= 0.0) & (u <= N) & (v >= 0.0) & (v <= N)).reshape(h, w)
        qr_c = chroma[in_qr]
    else:
        qr_c = chroma.ravel()

    if qr_c.size == 0:
        return None
    if float(np.mean(qr_c > 25)) < 0.01 or float(np.mean(qr_c <= 15)) < 0.40:
        return None

    occ = chroma > chroma_thr
    return occ, _dilate_mask(occ, dilate_px)


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography mapping src (u, v) -> dst (x, y)."""
    A = []
    for (u, v), (x, y) in zip(src, dst):
        A.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        A.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def apply_H(H: np.ndarray, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply 3x3 homography H to coordinates (u, v)."""
    z = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    x = (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / z
    y = (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / z
    return x, y


def sample_bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly sample `img` at pixel coordinates (x, y) with pixel-center convention x-0.5."""
    h, w = img.shape
    xc = np.clip(x - 0.5, 0.0, w - 1.0001)
    yc = np.clip(y - 0.5, 0.0, h - 1.0001)
    x0 = np.floor(xc).astype(int)
    y0 = np.floor(yc).astype(int)
    dx = xc - x0
    dy = yc - y0
    return (
        img[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + img[y0, x0 + 1] * dx * (1.0 - dy)
        + img[y0 + 1, x0] * (1.0 - dx) * dy
        + img[y0 + 1, x0 + 1] * dx * dy
    )


def find_dark_blob_center(img: np.ndarray, cx_init: float, cy_init: float, r_search: float = 16.0) -> Tuple[float, float]:
    """Flood-fill dark connected component near (cx_init, cy_init) and return weighted centroid (x, y)."""
    h, w = img.shape
    y0 = max(0, int(np.floor(cy_init - r_search)))
    y1 = min(h, int(np.ceil(cy_init + r_search)) + 1)
    x0 = max(0, int(np.floor(cx_init - r_search)))
    x1 = min(w, int(np.ceil(cx_init + r_search)) + 1)
    patch = img[y0:y1, x0:x1]
    thr = 0.5 * (float(patch.min()) + float(patch.max()))
    mask = patch < thr
    sy = int(np.clip(round(cy_init - y0), 0, patch.shape[0] - 1))
    sx = int(np.clip(round(cx_init - x0), 0, patch.shape[1] - 1))
    if not mask[sy, sx]:
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return float(cx_init), float(cy_init)
        k = int(np.argmin((ys - sy) ** 2 + (xs - sx) ** 2))
        sy, sx = int(ys[k]), int(xs[k])

    visited = np.zeros_like(mask, dtype=bool)
    stack = [(sy, sx)]
    visited[sy, sx] = True
    pts = []
    while stack:
        yy, xx = stack.pop()
        pts.append((yy + y0, xx + x0))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = yy + dy, xx + dx
            if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                stack.append((ny, nx))
    pts_arr = np.array(pts, dtype=np.float64)
    weights = np.clip(thr - img[pts_arr[:, 0].astype(int), pts_arr[:, 1].astype(int)], 1e-3, None)
    return float(np.average(pts_arr[:, 1], weights=weights) + 0.5), float(np.average(pts_arr[:, 0], weights=weights) + 0.5)


def _scan_11311_1d(line: np.ndarray) -> List[Tuple[float, float]]:
    """Find candidate center positions & unit widths of 1:1:3:1:1 dark-light-dark-light-dark patterns."""
    n = len(line)
    if n < 14:
        return []
    # Local threshold using sliding min/max or global split; combine global and local half-range
    lo, hi = float(np.percentile(line, 5)), float(np.percentile(line, 95))
    if hi - lo < 35.0:
        return []
    thr = 0.5 * (lo + hi)
    binary = (line < thr).astype(np.uint8)

    # Run-length encode
    changes = np.where(binary[1:] != binary[:-1])[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))
    lengths = ends - starts
    vals = binary[starts]

    hits = []
    for k in range(len(lengths) - 4):
        if vals[k] != 1:
            continue
        w0, w1, w2, w3, w4 = lengths[k : k + 5]
        tot = w0 + w1 + w2 + w3 + w4
        if tot < 7:
            continue
        u = tot / 7.0
        if u < 1.2:
            continue
        tol = max(1.2, 0.55 * u)
        if (
            abs(w0 - u) <= tol
            and abs(w1 - u) <= tol
            and abs(w2 - 3.0 * u) <= 1.8 * tol
            and abs(w3 - u) <= tol
            and abs(w4 - u) <= tol
        ):
            center = starts[k] + w0 + w1 + 0.5 * w2
            hits.append((float(center), float(u)))
    return hits


def detect_finders(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Auto-detect the 3 QR finder centers (TL, TR, BL) and estimated diagonal/module pitch.

    Returns (tl, tr, bl, est_unit_px).
    """
    h, w = img.shape
    h_hits: List[Tuple[float, float, float]] = []
    v_hits: List[Tuple[float, float, float]] = []

    step = 1 if min(h, w) < 500 else 2
    for y in range(0, h, step):
        for cx, u in _scan_11311_1d(img[y, :]):
            h_hits.append((cx, float(y), u))
    for x in range(0, w, step):
        for cy, u in _scan_11311_1d(img[:, x]):
            v_hits.append((float(x), cy, u))

    raw_cands: List[Tuple[float, float, float]] = []
    for hx, hy, hu in h_hits:
        for vx, vy, vu in v_hits:
            if abs(hx - vx) <= 1.8 * hu and abs(hy - vy) <= 1.8 * vu and 0.6 <= vu / hu <= 1.65:
                raw_cands.append((0.5 * (hx + vx), 0.5 * (hy + vy), 0.5 * (hu + vu)))

    if len(raw_cands) < 3:
        raise RuntimeError("Could not auto-detect 3 QR finder patterns; pass --corners explicitly.")

    # Cluster nearby detections
    clusters: List[List[Tuple[float, float, float]]] = []
    for cx, cy, u in raw_cands:
        placed = False
        for cl in clusters:
            mx = sum(p[0] for p in cl) / len(cl)
            my = sum(p[1] for p in cl) / len(cl)
            mu = sum(p[2] for p in cl) / len(cl)
            if (cx - mx) ** 2 + (cy - my) ** 2 < (2.5 * max(u, mu)) ** 2:
                cl.append((cx, cy, u))
                placed = True
                break
        if not placed:
            clusters.append([(cx, cy, u)])

    # Score clusters by count and refine centroid using dark blob flood-fill
    clusters.sort(key=len, reverse=True)
    refined: List[Tuple[np.ndarray, float, int]] = []
    for cl in clusters:
        mx = sum(p[0] for p in cl) / len(cl)
        my = sum(p[1] for p in cl) / len(cl)
        mu = sum(p[2] for p in cl) / len(cl)
        rx, ry = find_dark_blob_center(img, mx, my, r_search=max(4.0, 1.5 * mu))
        # Deduplicate after centroid refinement
        if any(np.hypot(rx - pt[0], ry - pt[1]) < 4.0 * mu for pt, _, _ in refined):
            continue
        refined.append((np.array([rx, ry], dtype=np.float64), mu, len(cl)))
        if len(refined) == 3:
            break

    if len(refined) < 3:
        raise RuntimeError(f"Found only {len(refined)} distinct finder clusters; pass --corners explicitly.")

    pts = [r[0] for r in refined]
    est_u = float(np.median([r[1] for r in refined]))

    # Classify TL, TR, BL: TL is vertex opposite the longest edge
    d01 = float(np.sum((pts[0] - pts[1]) ** 2))
    d12 = float(np.sum((pts[1] - pts[2]) ** 2))
    d20 = float(np.sum((pts[2] - pts[0]) ** 2))
    if d12 >= d01 and d12 >= d20:
        tl_idx, o1, o2 = 0, 1, 2
    elif d20 >= d01 and d20 >= d12:
        tl_idx, o1, o2 = 1, 0, 2
    else:
        tl_idx, o1, o2 = 2, 0, 1

    tl = pts[tl_idx]
    p1, p2 = pts[o1], pts[o2]
    v1, v2 = p1 - tl, p2 - tl
    # In image coords (+x right, +y down), cross(TL->TR, TL->BL) > 0
    if v1[0] * v2[1] - v1[1] * v2[0] > 0:
        tr, bl = p1, p2
    else:
        tr, bl = p2, p1

    return tl, tr, bl, est_u


def fit_qr_geometry(
    img: np.ndarray,
    corners: Optional[Dict[str, Tuple[float, float]]] = None,
    version_hint: Optional[int] = None,
    box: Optional[Tuple[float, float, float, float]] = None,
    occ_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Detect/refine QR version, corners, homography H, ECC level, and mask."""
    h_img, w_img = img.shape

    def _is_occluded(xv: float, yv: float) -> bool:
        if box is not None and (box[0] - 1.5 <= xv <= box[2] + 1.5 and box[1] - 1.5 <= yv <= box[3] + 1.5):
            return True
        if occ_mask is not None:
            ix = int(np.clip(round(xv - 0.5), 0, w_img - 1))
            iy = int(np.clip(round(yv - 0.5), 0, h_img - 1))
            if bool(occ_mask[iy, ix]):
                return True
        return False
    if corners is not None:
        tl = find_dark_blob_center(img, corners["tl"][0], corners["tl"][1], r_search=16.0)
        tr = find_dark_blob_center(img, corners["tr"][0], corners["tr"][1], r_search=16.0)
        bl = find_dark_blob_center(img, corners["bl"][0], corners["bl"][1], r_search=16.0)
        tl_arr, tr_arr, bl_arr = np.array(tl), np.array(tr), np.array(bl)
        est_u = float(np.linalg.norm(tr_arr - tl_arr) / 30.0)
        al_hint = np.array(corners["al"]) if "al" in corners else None
    else:
        tl_arr, tr_arr, bl_arr, est_u = detect_finders(img)
        al_hint = None

    dist_top = float(np.linalg.norm(tr_arr - tl_arr))
    dist_left = float(np.linalg.norm(bl_arr - tl_arr))
    est_n = 0.5 * (dist_top + dist_left) / max(est_u, 1e-3) + 7.0
    est_v = int(np.clip(round((est_n - 17.0) / 4.0), 1, 10))

    if version_hint is not None:
        v_candidates = [version_hint]
    else:
        # Search wide enough around est_v (diagonal scanlines widen u_scan by 1/cos(theta))
        v_candidates = list(range(max(1, est_v - 2), min(11, est_v + 4)))
        v_candidates.sort(key=lambda v: abs(v - est_v))

    # Threshold estimation from finder centroids
    pitch_approx = dist_top / max(17 + 4 * est_v - 7, 1)
    dir_r = (tr_arr - tl_arr) / max(dist_top, 1.0)
    dir_d = (bl_arr - tl_arr) / max(dist_left, 1.0)
    w_pts = [tl_arr + 2.0 * pitch_approx * dir_r, tl_arr - 2.0 * pitch_approx * dir_r, tl_arr + 2.0 * pitch_approx * dir_d]
    w_est = float(np.median([sample_bilinear(img, np.array([p[0]]), np.array([p[1]]))[0] for p in w_pts]))
    b_est = float(np.median([sample_bilinear(img, np.array([tl_arr[0]]), np.array([tl_arr[1]]))[0],
                             sample_bilinear(img, np.array([tr_arr[0]]), np.array([tr_arr[1]]))[0],
                             sample_bilinear(img, np.array([bl_arr[0]]), np.array([bl_arr[1]]))[0]]))
    thr = 0.5 * (w_est + b_est)

    best_model = None
    best_score = -1e9
    for v in v_candidates:
        n = 17 + 4 * v
        pitch = dist_top / (n - 7)
        # Initial 3-point affine via BR prediction
        br_est = tr_arr + bl_arr - tl_arr
        src3 = np.array([[3.5, 3.5], [n - 3.5, 3.5], [3.5, n - 3.5], [n - 3.5, n - 3.5]])
        dst3 = np.array([tl_arr, tr_arr, bl_arr, br_est])
        H_aff = solve_homography(src3, dst3)

        if v >= 2:
            if al_hint is not None:
                al = np.array(find_dark_blob_center(img, al_hint[0], al_hint[1], r_search=max(4.0, 1.4 * pitch)))
            else:
                ax, ay = apply_H(H_aff, np.array([n - 6.5]), np.array([n - 6.5]))
                ax_f, ay_f = float(ax[0]), float(ay[0])
                if _is_occluded(ax_f, ay_f):
                    al = None
                else:
                    al = np.array(find_dark_blob_center(img, ax_f, ay_f, r_search=max(5.0, 2.2 * pitch)))
            if al is not None:
                src4 = np.array([[3.5, 3.5], [n - 3.5, 3.5], [3.5, n - 3.5], [n - 6.5, n - 6.5]])
                dst4 = np.array([tl_arr, tr_arr, bl_arr, al])
                H = solve_homography(src4, dst4)
            else:
                H = H_aff
        else:
            H = H_aff
            al = None

        # Re-refine TL/TR/BL/AL centroids only if not occluded nearby
        tl_r = tl_arr if _is_occluded(tl_arr[0], tl_arr[1]) else np.array(find_dark_blob_center(img, tl_arr[0], tl_arr[1], r_search=max(3.5, 1.2 * pitch)))
        tr_r = tr_arr if _is_occluded(tr_arr[0], tr_arr[1]) else np.array(find_dark_blob_center(img, tr_arr[0], tr_arr[1], r_search=max(3.5, 1.2 * pitch)))
        bl_r = bl_arr if _is_occluded(bl_arr[0], bl_arr[1]) else np.array(find_dark_blob_center(img, bl_arr[0], bl_arr[1], r_search=max(3.5, 1.2 * pitch)))
        if al is not None:
            al_r = np.array(find_dark_blob_center(img, al[0], al[1], r_search=max(3.0, 0.9 * pitch)))
            H = solve_homography(src4, np.array([tl_r, tr_r, bl_r, al_r]))
            tl_use, tr_use, bl_use, al_use = tl_r, tr_r, bl_r, al_r
        else:
            H = solve_homography(src3, np.array([tl_r, tr_r, bl_r, tr_r + bl_r - tl_r]))
            tl_use, tr_use, bl_use, al_use = tl_r, tr_r, bl_r, None

        # Score fixed pattern + timing + alignment consistency outside box / occ_mask
        fp = qr_spec.fixed_pattern_matrix(v)
        matches, total_fp = 0, 0
        extra_matches, extra_total = 0, 0
        for r in range(n):
            for c in range(n):
                if fp[r, c] in (0, 1):
                    px, py = apply_H(H, np.array([c + 0.5]), np.array([r + 0.5]))
                    x_val, y_val = float(px[0]), float(py[0])
                    if _is_occluded(x_val, y_val):
                        continue
                    val = 1 if sample_bilinear(img, px, py)[0] < thr else 0
                    total_fp += 1
                    is_corner = (r < 8 and c < 8) or (r < 8 and c >= n - 8) or (r >= n - 8 and c < 8)
                    if not is_corner:
                        extra_total += 1
                    if val == fp[r, c]:
                        matches += 1
                        if not is_corner:
                            extra_matches += 1
        acc = matches / max(total_fp, 1)
        extra_acc = extra_matches / max(extra_total, 1)
        c1, c2 = qr_spec.format_coords(v)
        def _fmt_dist(coords_list):
            word, mask = 0, 0
            for i, (r, c) in enumerate(coords_list):
                px, py = apply_H(H, np.array([c + 0.5]), np.array([r + 0.5]))
                xv, yv = float(px[0]), float(py[0])
                if _is_occluded(xv, yv):
                    continue
                bit = 1 if sample_bilinear(img, px, py)[0] < thr else 0
                word |= bit << (14 - i)
                mask |= 1 << (14 - i)
            if bin(mask).count("1") < 8:
                return 10
            return qr_spec.decode_format_bits(word, mask)[2]
        f_dist = min(_fmt_dist(c1), _fmt_dist(c2))
        score = extra_acc * 100.0 + acc * 30.0 - f_dist * 8.0 - 0.1 * abs(v - est_v)
        if score > best_score:
            best_score = score
            best_model = {
                "version": v,
                "N": n,
                "pitch": pitch,
                "H": H,
                "H_inv": np.linalg.inv(H),
                "tl": tl_use,
                "tr": tr_use,
                "bl": bl_use,
                "al": al_use,
                "thr": thr,
                "ib_est": b_est,
                "iw_est": w_est,
                "fp_acc": acc,
            }

    assert best_model is not None
    # Decode format info (both copies) ignoring anything occluded
    v = int(best_model["version"])
    H = best_model["H"]
    thr = float(best_model["thr"])
    c1, c2 = qr_spec.format_coords(v)

    def read_fmt(coords_list: List[Tuple[int, int]]) -> Tuple[int, int]:
        word, mask = 0, 0
        for i, (r, c) in enumerate(coords_list):
            px, py = apply_H(H, np.array([c + 0.5]), np.array([r + 0.5]))
            xv, yv = float(px[0]), float(py[0])
            if _is_occluded(xv, yv):
                continue
            bit = 1 if sample_bilinear(img, px, py)[0] < thr else 0
            shift = 14 - i
            word |= bit << shift
            mask |= 1 << shift
        return word, mask

    f1, m1 = read_fmt(c1)
    f2, m2 = read_fmt(c2)
    e1, k1, d1 = qr_spec.decode_format_bits(f1, m1) if m1 else ("L", 0, 99)
    e2, k2, d2 = qr_spec.decode_format_bits(f2, m2) if m2 else ("L", 0, 99)
    if (bin(m1).count("1") - d1 * 3) >= (bin(m2).count("1") - d2 * 3):
        ecc, mask_id, fmt_dist = e1, k1, d1
    else:
        ecc, mask_id, fmt_dist = e2, k2, d2

    best_model["ecc"] = ecc
    best_model["mask_id"] = mask_id
    best_model["fmt_dist"] = fmt_dist
    best_model["fp_errors"] = None
    return best_model


def detect_mosaic_box(img: np.ndarray, H: np.ndarray, N: int) -> Optional[Dict[str, object]]:
    """Auto-detect rectangular mosaic redaction box inside the QR quad.

    Detects axis-aligned step transitions flanked by flat block interiors
    and selects the dominant periodic (cw x ch) rectangular region.
    """
    h, w = img.shape
    corners_u = np.array([0.0, N, N, 0.0])
    corners_v = np.array([0.0, 0.0, N, N])
    cx, cy = apply_H(H, corners_u, corners_v)
    qx0 = max(4, int(np.floor(cx.min())))
    qx1 = min(w - 5, int(np.ceil(cx.max())))
    qy0 = max(4, int(np.floor(cy.min())))
    qy1 = min(h - 5, int(np.ceil(cy.max())))

    sub = img[qy0:qy1, qx0:qx1]
    sh, sw = sub.shape
    dx = np.abs(np.diff(sub, axis=1))
    dy = np.abs(np.diff(sub, axis=0))

    # Axis-aligned mosaic edge response: sharp step flanked 2..3px away on BOTH sides by flat interiors
    sx = np.zeros_like(dx)
    if dx.shape[1] > 6:
        sx[:, 3:-3] = (
            np.clip(dx[:, 3:-3] - 10.0, 0.0, 40.0)
            * (dx[:, 1:-5] < 6.0) * (dx[:, 0:-6] < 6.0)
            * (dx[:, 5:-1] < 6.0) * (dx[:, 6:] < 6.0)
        )
    sy = np.zeros_like(dy)
    if dy.shape[0] > 6:
        sy[3:-3, :] = (
            np.clip(dy[3:-3, :] - 10.0, 0.0, 40.0)
            * (dy[1:-5, :] < 6.0) * (dy[0:-6, :] < 6.0)
            * (dy[5:-1, :] < 6.0) * (dy[6:, :] < 6.0)
        )

    # Smooth slightly vertically for sx and horizontally for sy to join blocks along grid lines
    col_profile = np.sum(sx > 2.0, axis=0)
    row_profile = np.sum(sy > 2.0, axis=1)

    best_score = 0.0
    best_cfg = None
    for cell in range(6, 22):
        # Find strongest periodic column comb and row comb
        best_cx = (0.0, 0)
        for ph in range(cell):
            idx = np.arange(ph, len(col_profile), cell)
            # Local excess over non-edge phases
            sc = float(np.sum(col_profile[idx]))
            if sc > best_cx[0]:
                best_cx = (sc, ph)
        best_cy = (0.0, 0)
        for ph in range(cell):
            idx = np.arange(ph, len(row_profile), cell)
            sc = float(np.sum(row_profile[idx]))
            if sc > best_cy[0]:
                best_cy = (sc, ph)

        ex = np.arange(best_cx[1], dx.shape[1], cell)
        ey = np.arange(best_cy[1], dy.shape[0], cell)
        if len(ex) < 3 or len(ey) < 3:
            continue
        # Compare periodic edge density against 2px-shifted interior density
        ex_in = ex[(ex >= 2) & (ex < dx.shape[1] - 2)]
        ey_in = ey[(ey >= 2) & (ey < dy.shape[0] - 2)]
        if len(ex_in) < 4 or len(ey_in) < 4:
            continue
        # Sub-harmonic rejection: both even and odd grid lines within active span must fire!
        xc = np.sum(sx[:, ex_in] > 2.0, axis=0)
        yc = np.sum(sy[ey_in, :] > 2.0, axis=1)
        ax = np.where(xc >= max(4, 0.15 * xc.max()))[0]
        ay = np.where(yc >= max(4, 0.15 * yc.max()))[0]
        if len(ax) < 4 or len(ay) < 4:
            continue
        sub_x = xc[ax[0] : ax[-1] + 1]
        sub_y = yc[ay[0] : ay[-1] + 1]
        # If alternating lines are mostly empty (< 20% of alternating neighbor), this `cell` is a sub-harmonic (e.g. c/2)!
        if len(sub_x) >= 4 and min(sub_x[0::2].mean(), sub_x[1::2].mean()) < 0.25 * max(sub_x[0::2].mean(), sub_x[1::2].mean()):
            continue
        if len(sub_y) >= 4 and min(sub_y[0::2].mean(), sub_y[1::2].mean()) < 0.25 * max(sub_y[0::2].mean(), sub_y[1::2].mean()):
            continue

        # Also skip harmonics (2*c) by scoring density * (1 - empty_gap_fraction) + small penalty on large gaps
        tot_edge = float(np.sum(sx[:, ex_in] > 2.0) + np.sum(sy[ey_in, :] > 2.0))
        tot_shift = float(np.sum(sx[:, ex_in - 1] > 2.0) + np.sum(sy[ey_in - 1, :] > 2.0))
        # Also penalize interior lines at half-period (if 2*cell misses half the edges!)
        half_x = ex_in + cell // 2
        half_x = half_x[half_x < dx.shape[1] - 2]
        half_y = ey_in + cell // 2
        half_y = half_y[half_y < dy.shape[0] - 2]
        tot_half = float(np.sum(sx[:, half_x] > 2.0) + np.sum(sy[half_y, :] > 2.0))
        score = tot_edge - 1.5 * tot_shift - 0.8 * tot_half
        if score > best_score:
            best_score = score
            best_cfg = (cell, best_cx[1], best_cy[1], ex_in, ey_in)

    if best_cfg is None or best_score < 60.0:
        return None

    cell, ph_x, ph_y, ex_in, ey_in = best_cfg

    # Find exact rectangular span (rx0..rx1, ry0..ry1) where periodic edges & interior flatness hold
    x_counts = np.sum(sx[:, ex_in] > 2.0, axis=0)
    y_counts = np.sum(sy[ey_in, :] > 2.0, axis=1)
    active_x_lines = ex_in[x_counts >= max(8, int(0.42 * x_counts.max()))]
    active_y_lines = ey_in[y_counts >= max(8, int(0.42 * y_counts.max()))]
    if len(active_x_lines) < 2 or len(active_y_lines) < 2:
        return None

    rx_lo, rx_hi = int(active_x_lines[0]), int(active_x_lines[-1])
    ry_lo, ry_hi = int(active_y_lines[0]), int(active_y_lines[-1])

    # Expand by up to one cell outward using actual flatness inside the neighboring outer strip!
    bx0_est = max(0, rx_lo - cell)
    bx1_est = min(sw, rx_hi + cell + 1)
    by0_est = max(0, ry_lo - cell)
    by1_est = min(sh, ry_hi + cell + 1)

    # Snap outer box edges by checking flatness strictly INSIDE cell interiors (excluding grid jump lines)
    x_mask_int = np.zeros(dx.shape[1], dtype=bool)
    x_mask_int[rx_lo : rx_hi + 1] = True
    for xj in ex_in:
        x_mask_int[max(0, xj - 1) : min(dx.shape[1], xj + 2)] = False
    row_flat = np.mean(dx[:, x_mask_int] < 8.0, axis=1) if x_mask_int.any() else np.mean(dx[:, rx_lo:rx_hi] < 8.0, axis=1)
    y0_s = ry_lo
    while y0_s > by0_est and row_flat[y0_s - 1] > 0.72:
        y0_s -= 1
    y1_s = ry_hi
    while y1_s < by1_est - 1 and row_flat[y1_s + 1] > 0.72:
        y1_s += 1

    y_mask_int = np.zeros(dy.shape[0], dtype=bool)
    y_mask_int[y0_s : y1_s + 1] = True
    for yj in ey_in:
        y_mask_int[max(0, yj - 1) : min(dy.shape[0], yj + 2)] = False
    col_flat = np.mean(dy[y_mask_int, :] < 8.0, axis=0) if y_mask_int.any() else np.mean(dy[y0_s : y1_s + 1, :] < 8.0, axis=0)
    x0_s = rx_lo
    while x0_s > bx0_est and col_flat[x0_s - 1] > 0.72:
        x0_s -= 1
    x1_s = rx_hi
    while x1_s < bx1_est - 1 and col_flat[x1_s + 1] > 0.72:
        x1_s += 1

    return refine_mosaic_grid(
        img,
        (float(qx0 + x0_s), float(qy0 + y0_s), float(qx0 + x1_s + 1), float(qy0 + y1_s + 1)),
        cell_hint=cell,
    )


def refine_mosaic_grid(
    img: np.ndarray,
    box: Tuple[float, float, float, float],
    cell_hint: Optional[int] = None,
) -> Dict[str, object]:
    """Given box (x0, y0, x1, y1), detect exact mosaic cell boundaries inside the box."""
    bx0, by0, bx1, by1 = box
    ix0, iy0 = int(round(bx0)), int(round(by0))
    ix1, iy1 = int(round(bx1)), int(round(by1))
    patch = img[iy0:iy1, ix0:ix1]
    col_diffs = np.mean(np.abs(np.diff(patch, axis=1)), axis=0)
    row_diffs = np.mean(np.abs(np.diff(patch, axis=0)), axis=1)

    # Detect step & phase maximizing jump energy on grid lines
    best_cw, best_x0, best_xs = 12, ix0, -1.0
    cands = [cell_hint] if cell_hint is not None else range(5, 32)
    for cw in cands:
        for ph in range(cw):
            idx = np.arange(ph, len(col_diffs), cw)
            if len(idx) < 2:
                continue
            sc = float(np.mean(col_diffs[idx]) - 0.5 * np.mean(col_diffs))
            if sc > best_xs:
                best_xs, best_cw, best_x0 = sc, cw, ix0 + ph + 1

    best_ch, best_y0, best_ys = best_cw, iy0, -1.0
    for ch in ([best_cw] if cell_hint is not None else [best_cw]):
        for ph in range(ch):
            idx = np.arange(ph, len(row_diffs), ch)
            if len(idx) < 2:
                continue
            sc = float(np.mean(row_diffs[idx]) - 0.5 * np.mean(row_diffs))
            if sc > best_ys:
                best_ys, best_ch, best_y0 = sc, ch, iy0 + ph + 1

    # Build x_b, y_b boundaries starting from bx0..bx1
    x_edges = [float(ix0)]
    x_cur = float(best_x0)
    while x_cur <= ix0 + 2.0:
        x_cur += best_cw
    while x_cur < ix1 - 2.0:
        x_edges.append(x_cur)
        x_cur += best_cw
    x_edges.append(float(ix1))

    y_edges = [float(iy0)]
    y_cur = float(best_y0)
    while y_cur <= iy0 + 2.0:
        y_cur += best_ch
    while y_cur < iy1 - 2.0:
        y_edges.append(y_cur)
        y_cur += best_ch
    y_edges.append(float(iy1))

    # Extract cell medians excluding 1.5px boundary margin (or 0.5px for tiny border strips)
    ny, nx = len(y_edges) - 1, len(x_edges) - 1
    obs = np.zeros((ny, nx), dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            mx = min(1.5, 0.25 * (x_edges[i + 1] - x_edges[i]))
            my = min(1.5, 0.25 * (y_edges[j + 1] - y_edges[j]))
            ox0 = int(np.ceil(x_edges[i] + mx))
            ox1 = max(ox0, int(np.floor(x_edges[i + 1] - mx - 1)))
            oy0 = int(np.ceil(y_edges[j] + my))
            oy1 = max(oy0, int(np.floor(y_edges[j + 1] - my - 1)))
            obs[j, i] = float(np.median(img[oy0 : oy1 + 1, ox0 : ox1 + 1]))

    # Track nominal unclipped cell origins: cell i=1 starts at x_edges[1], width best_cw!
    x_origin_1 = x_edges[1] if len(x_edges) > 2 else x_edges[0]
    y_origin_1 = y_edges[1] if len(y_edges) > 2 else y_edges[0]

    return {
        "box": (float(ix0), float(iy0), float(ix1), float(iy1)),
        "cell_w": float(best_cw),
        "cell_h": float(best_ch),
        "x_edges": x_edges,
        "y_edges": y_edges,
        "x_origin_1": float(x_origin_1),
        "y_origin_1": float(y_origin_1),
        "obs": obs,
        "is_mosaic": True,
    }


def extract_unredacted_modules(
    img: np.ndarray,
    geom: Dict[str, object],
    box: Optional[Tuple[float, float, float, float]] = None,
    margin_px: float = 1.5,
    occ_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract {0, 1} known modules outside `box`/`occ_mask` + fixed functional modules; -1 unknown."""
    h_img, w_img = img.shape
    n = int(geom["N"])
    v = int(geom["version"])
    ecc = str(geom["ecc"])
    mask_id = int(geom["mask_id"])
    H = geom["H"]
    thr = float(geom["thr"])

    mod_raw = qr_spec.fixed_pattern_matrix(v, ecc, mask_id)
    mod_raw[mod_raw < 0] = -1

    du_grid = np.linspace(0.20, 0.80, 7)
    DU, DV = np.meshgrid(du_grid, du_grid)
    DU, DV = DU.ravel(), DV.ravel()

    for r in range(n):
        for c in range(n):
            if mod_raw[r, c] != -1:
                continue
            px, py = apply_H(H, c + DU, r + DV)
            outside = np.ones(len(px), dtype=bool)
            if box is not None:
                bx0, by0, bx1, by1 = box
                outside &= (px < bx0 - margin_px) | (px > bx1 + margin_px) | (py < by0 - margin_px) | (py > by1 + margin_px)
            if occ_mask is not None:
                ix = np.clip(np.round(px - 0.5).astype(int), 0, w_img - 1)
                iy = np.clip(np.round(py - 0.5).astype(int), 0, h_img - 1)
                outside &= ~occ_mask[iy, ix]

            cnt = int(np.sum(outside))
            if cnt >= 10 or (occ_mask is not None and cnt >= 6):
                vals = sample_bilinear(img, px[outside], py[outside])
                mv = float(np.mean(vals))
                # For partial edge modules (under half clean), require a confident contrast margin
                if cnt < 22 and abs(mv - thr) < 22.0:
                    continue
                mod_raw[r, c] = 1 if mv < thr else 0

    return mod_raw


def score_candidates_psf(
    img: np.ndarray,
    geom: Dict[str, object],
    matrices: List[np.ndarray],
    occ_mask: Optional[np.ndarray] = None,
    box: Optional[Tuple[float, float, float, float]] = None,
) -> List[Tuple[float, float]]:
    """Score full NxN QR candidate matrices against all unoccluded pixels using Gaussian PSF blur.

    Returns list of (near_diff_rmse, all_eval_rmse) aligned with `matrices`.
    """
    h_img, w_img = img.shape
    n = int(geom["N"])
    H = geom["H"]
    H_inv = geom["H_inv"]
    pitch = float(geom["pitch"])

    xs_i, ys_i = np.meshgrid(np.arange(w_img) + 0.5, np.arange(h_img) + 0.5)
    u_all, v_all = apply_H(H_inv, xs_i.ravel(), ys_i.ravel())
    u_f, v_f = u_all.reshape(h_img, w_img), v_all.reshape(h_img, w_img)
    valid_u = (u_f >= 0.0) & (u_f < n) & (v_f >= 0.0) & (v_f < n)
    r_px = np.clip(np.floor(v_f).astype(int), 0, n - 1)
    c_px = np.clip(np.floor(u_f).astype(int), 0, n - 1)

    eval_mask = (u_f >= 0.5) & (u_f <= n - 0.5) & (v_f >= 0.5) & (v_f <= n - 0.5)
    if occ_mask is not None:
        eval_mask &= ~occ_mask
    if box is not None:
        bx0, by0, bx1, by1 = box
        eval_mask &= ~((xs_i >= bx0 - 1.5) & (xs_i <= bx1 + 1.5) & (ys_i >= by0 - 1.5) & (ys_i <= by1 + 1.5))

    diff_rcs = [
        (r, c)
        for r in range(n)
        for c in range(n)
        if len({int(mat[r, c]) for mat in matrices}) > 1
    ]
    near_diff = np.zeros((h_img, w_img), dtype=bool)
    for r, c in diff_rcs:
        px, py = apply_H(H, np.array([c + 0.5]), np.array([r + 0.5]))
        near_diff |= ((xs_i - px[0]) ** 2 + (ys_i - py[0]) ** 2 <= (0.85 * pitch) ** 2)
    check_mask = eval_mask & near_diff
    if not np.any(check_mask):
        check_mask = eval_mask

    sig = max(0.8, 0.16 * pitch)
    rad = int(np.ceil(3.0 * sig))
    kx = np.exp(-0.5 * (np.arange(-rad, rad + 1) ** 2) / (sig ** 2))
    kx /= kx.sum()

    def _blur2d(arr: np.ndarray) -> np.ndarray:
        tmp = np.apply_along_axis(lambda row: np.convolve(row, kx, mode="same"), 1, arr)
        return np.apply_along_axis(lambda col: np.convolve(col, kx, mode="same"), 0, tmp)

    fit_m = eval_mask & (~near_diff)
    if np.sum(fit_m) < 20:
        fit_m = eval_mask
    b0 = _blur2d(np.where(valid_u, matrices[0][r_px, c_px], 0.0))
    A = np.column_stack([1.0 - b0[fit_m], b0[fit_m]])
    sol, _, _, _ = np.linalg.lstsq(A, img[fit_m], rcond=None)
    iw, ib = float(sol[0]), float(sol[1])

    out: List[Tuple[float, float]] = []
    for mat in matrices:
        bi = _blur2d(np.where(valid_u, mat[r_px, c_px], 0.0))
        p_near = iw * (1.0 - bi[check_mask]) + ib * bi[check_mask]
        p_all = iw * (1.0 - bi[eval_mask]) + ib * bi[eval_mask]
        rmse_near = float(np.sqrt(np.mean((img[check_mask] - p_near) ** 2)))
        rmse_all = float(np.sqrt(np.mean((img[eval_mask] - p_all) ** 2)))
        out.append((rmse_near, rmse_all))
    return out


def calibrate_mosaic_model(
    geom: Dict[str, object],
    mosaic: Dict[str, object],
    mod_k: np.ndarray,
) -> Dict[str, object]:
    """Calibrate (sig, ox, oy, gam, iw, ib) on known cells `mod_k != -1`."""
    obs = mosaic["obs"]
    ny, nx = obs.shape
    cw, ch = float(mosaic["cell_w"]), float(mosaic["cell_h"])
    x1, y1 = float(mosaic["x_origin_1"]), float(mosaic["y_origin_1"])
    H_inv = geom["H_inv"]
    n = int(geom["N"])
    known_rc = mod_k != -1
    obs_f = obs.ravel()
    int_m = np.array([1 <= m // nx <= ny - 2 and 1 <= m % nx <= nx - 2 for m in range(ny * nx)])

    # Cell nominal centers: cell i=0 is left of x1, i=1 is [x1, x1+cw], ...
    #Wait: check if x_edges[1] - x_edges[0] < cw (border strip)! Yes, then cell 0 nominal box is [x1 - cw, x1].
    x_first_w = mosaic["x_edges"][1] - mosaic["x_edges"][0]
    y_first_h = mosaic["y_edges"][1] - mosaic["y_edges"][0]
    start_i = -0.5 if x_first_w < 0.85 * cw else 0.5
    start_j = -0.5 if y_first_h < 0.85 * ch else 0.5

    def eval_params(sig: float, ox: float, oy: float, gam: float) -> Optional[Tuple[float, float, float, int]]:
        cb = np.zeros(ny * nx)
        kw = np.zeros(ny * nx)
        for j in range(ny):
            for i in range(nx):
                m = j * nx + i
                cx = x1 + (i + start_i - (0.0 if start_i < 0 else 1.0)) * cw + ox
                cy = y1 + (j + start_j - (0.0 if start_j < 0 else 1.0)) * ch + oy
                xs_ = np.linspace(cx - 0.5 * cw, cx + 0.5 * cw, 13)
                ys_ = np.linspace(cy - 0.5 * ch, cy + 0.5 * ch, 13)
                GX, GY = np.meshgrid(xs_, ys_)
                wts = np.exp(-0.5 * ((GX - cx) ** 2 + (GY - cy) ** 2) / (sig ** 2)).ravel()
                wts /= wts.sum()
                u, v = apply_H(H_inv, GX.ravel(), GY.ravel())
                ri, ci = np.floor(v).astype(int), np.floor(u).astype(int)
                inb = (ri >= 0) & (ri < n) & (ci >= 0) & (ci < n)
                rm, cm, wv = ri[inb], ci[inb], wts[inb]
                km = known_rc[rm, cm]
                kw[m] = float(wv[km].sum())
                if kw[m] > 1e-6:
                    cb[m] = float((mod_k[rm[km], cm[km]] * wv[km]).sum()) / kw[m]
        idx = np.where(kw > 0.90)[0]
        if len(idx) < 8:
            return None
        L = obs_f[idx] ** gam
        A = np.column_stack([1.0 - cb[idx], cb[idx]])
        sol, _, _, _ = np.linalg.lstsq(A, L, rcond=None)
        if sol[0] <= 0 or sol[1] <= 0 or sol[1] >= sol[0]:
            return None
        pred = (sol[0] * (1.0 - cb[idx]) + sol[1] * cb[idx]) ** (1.0 / gam)
        rmse = float(np.sqrt(np.mean((obs_f[idx] - pred) ** 2)))
        return rmse, float(sol[0] ** (1.0 / gam)), float(sol[1] ** (1.0 / gam)), len(idx)

    best = None
    sig_grid = sorted(set([round(0.11 * cw, 2), round(0.14 * cw, 2), round(0.17 * cw, 2), round(0.21 * cw, 2), 1.7]))
    for sig in sig_grid:
        for ox in (0.0, 0.5, 1.0):
            for oy in (0.0, 0.5):
                for gam in (1.0, 2.2):
                    res = eval_params(sig, ox, oy, gam)
                    if res is not None:
                        rmse, iw, ib, n_cells = res
                        if best is None or rmse < best[0]:
                            best = (rmse, sig, ox, oy, gam, iw, ib, n_cells)

    if best is None:
        return {
            "sig": round(0.15 * cw, 2),
            "ox": 0.5,
            "oy": 0.5,
            "gam": 2.2,
            "iw": float(geom["iw_est"]),
            "ib": float(geom["ib_est"]),
            "cal_rmse": None,
            "cal_cells": 0,
            "start_i": start_i,
            "start_j": start_j,
        }

    rmse, sig, ox, oy, gam, iw, ib, n_cells = best
    return {
        "sig": float(sig),
        "ox": float(ox),
        "oy": float(oy),
        "gam": float(gam),
        "iw": float(iw),
        "ib": float(ib),
        "cal_rmse": float(rmse),
        "cal_cells": int(n_cells),
        "start_i": start_i,
        "start_j": start_j,
    }


def build_mosaic_weights(
    geom: Dict[str, object],
    mosaic: Dict[str, object],
    cal: Dict[str, object],
    mod_s: np.ndarray,
    u_idx: List[int],
    coords: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mosaic observation weight matrix W (M_mos x U) and fixed contribution cb (M_mos)."""
    obs = mosaic["obs"]
    ny, nx = obs.shape
    cw, ch = float(mosaic["cell_w"]), float(mosaic["cell_h"])
    x1, y1 = float(mosaic["x_origin_1"]), float(mosaic["y_origin_1"])
    start_i, start_j = float(cal["start_i"]), float(cal["start_j"])
    sig, ox, oy = float(cal["sig"]), float(cal["ox"]), float(cal["oy"])
    H_inv = geom["H_inv"]
    n = int(geom["N"])

    rc2u = {coords[idx]: u for u, idx in enumerate(u_idx)}
    U = len(u_idx)
    W = np.zeros((ny * nx, U), dtype=np.float64)
    cb = np.zeros(ny * nx, dtype=np.float64)

    for j in range(ny):
        for i in range(nx):
            m = j * nx + i
            cx = x1 + (i + start_i - (0.0 if start_i < 0 else 1.0)) * cw + ox
            cy = y1 + (j + start_j - (0.0 if start_j < 0 else 1.0)) * ch + oy
            xs_ = np.linspace(cx - 0.5 * cw, cx + 0.5 * cw, 21)
            ys_ = np.linspace(cy - 0.5 * ch, cy + 0.5 * ch, 21)
            GX, GY = np.meshgrid(xs_, ys_)
            wts = np.exp(-0.5 * ((GX - cx) ** 2 + (GY - cy) ** 2) / (sig ** 2)).ravel()
            wts /= wts.sum()
            u, v = apply_H(H_inv, GX.ravel(), GY.ravel())
            ri, ci = np.floor(v).astype(int), np.floor(u).astype(int)
            for k, (rm, cm) in enumerate(zip(ri, ci)):
                if 0 <= rm < n and 0 <= cm < n:
                    if (int(rm), int(cm)) in rc2u:
                        W[m, rc2u[(int(rm), int(cm))]] += wts[k]
                    elif mod_s[rm, cm] >= 0:
                        cb[m] += mod_s[rm, cm] * wts[k]

    return W, cb

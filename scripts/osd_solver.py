"""GF(2) Ordered Statistics Decoding (OSD) solver for partially redacted QR codes."""

import os
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple
import numpy as np

import qr_spec
import vision


def _ensure_solver_binary() -> str:
    """Compile solve_osd.c to solve_osd binary next to this script if missing or stale."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "solve_osd.c")
    bin_path = os.path.join(here, "solve_osd")
    if not os.path.exists(bin_path) or os.path.getmtime(src) > os.path.getmtime(bin_path):
        cc = shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler (clang/gcc) found to compile solve_osd.c")
        subprocess.run([cc, "-O3", src, "-lm", "-o", bin_path], check=True)
    return bin_path


def inspect_unredacted_stream(
    version: int, ecc: str, mask_id: int, mod_raw: np.ndarray
) -> Dict[str, object]:
    """Inspect readable bits in logical data codeword order from unredacted `mod_raw`."""
    coords = qr_spec.data_bit_coords(version)
    log_to_tx = qr_spec.logical_to_tx_cw_index(version, ecc)
    data_cw = len(log_to_tx)
    mb_fn = qr_spec.MASK_FUNCS[mask_id]

    log_bits: List[Optional[int]] = []
    for lcw in range(data_cw):
        tcw = log_to_tx[lcw]
        for b in range(8):
            r, c = coords[8 * tcw + b]
            if mod_raw[r, c] == -1:
                log_bits.append(None)
            else:
                log_bits.append(int(mod_raw[r, c]) ^ (1 if mb_fn(r, c) else 0))

    def read_bits(start: int, length: int) -> Optional[int]:
        if start + length > len(log_bits):
            return None
        val = 0
        for bit in log_bits[start : start + length]:
            if bit is None:
                return None
            val = (val << 1) | bit
        return val

    mode = read_bits(0, 4)
    cci_len = 8 if version <= 9 else 16
    first_seg = None
    readable_prefix = b""
    readable_mask = ""
    seg_end_bit = None

    if mode == 0b0100:  # Byte mode
        cnt = read_bits(4, cci_len)
        if cnt is not None:
            first_seg = ("BYTE", cnt)
            hdr_end = 4 + cci_len
            seg_end_bit = hdr_end + 8 * cnt
            prefix_bytes = []
            stopped = False
            mask_chars = []
            for k in range(cnt):
                val = read_bits(hdr_end + 8 * k, 8)
                if val is None:
                    stopped = True
                    mask_chars.append("?")
                else:
                    if not stopped:
                        prefix_bytes.append(val)
                    mask_chars.append(chr(val) if 32 <= val < 127 else ".")
            readable_prefix = bytes(prefix_bytes)
            readable_mask = "".join(mask_chars)
    elif mode is not None:
        first_seg = (f"MODE_{mode:04b}", None)

    # Check tail pad bytes in logical order
    pad_tail = []
    for lcw in range(data_cw):
        bits = log_bits[8 * lcw : 8 * (lcw + 1)]
        known_mask = "".join("?" if x is None else str(x) for x in bits)
        m_ec = all(x is None or x == ((0xEC >> (7 - i)) & 1) for i, x in enumerate(bits))
        m_11 = all(x is None or x == ((0x11 >> (7 - i)) & 1) for i, x in enumerate(bits))
        pad_tail.append((lcw, known_mask, m_ec, m_11))

    return {
        "first_seg": first_seg,
        "hdr_bits": (4 + cci_len) if mode == 0b0100 else None,
        "seg_end_bit": seg_end_bit,
        "readable_prefix": readable_prefix,
        "readable_mask": readable_mask,
        "pad_scan": pad_tail,
    }


CHARSET_BYTES = {
    "hex": b"0123456789abcdef",
    "HEX": b"0123456789ABCDEF",
    "digits": b"0123456789",
    "alnum": b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:",
    "base58": b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz",
    "ascii": bytes(range(32, 127)),
}


def apply_constraints(
    version: int,
    ecc: str,
    mask_id: int,
    mod_raw: np.ndarray,
    prefix: Optional[bytes] = None,
    suffix: Optional[bytes] = None,
    charset: Optional[str] = None,
    ascii_msb: bool = False,
    pad_from: Optional[int] = None,
    ignore_conflicts: bool = False,
) -> np.ndarray:
    """Apply structural constraints onto `mod_raw` copy without breaking unredacted pixels."""
    mod_s = mod_raw.copy()
    coords = qr_spec.data_bit_coords(version)
    log_to_tx = qr_spec.logical_to_tx_cw_index(version, ecc)
    data_cw = len(log_to_tx)
    mb_fn = qr_spec.MASK_FUNCS[mask_id]

    def set_log_bit(lbit: int, val: int, label: str) -> None:
        lcw, bo = lbit // 8, lbit % 8
        if lcw >= data_cw:
            return
        tcw = log_to_tx[lcw]
        r, c = coords[8 * tcw + bo]
        mod_val = val ^ (1 if mb_fn(r, c) else 0)
        if mod_s[r, c] != -1 and mod_s[r, c] != mod_val:
            if ignore_conflicts:
                return
            raise ValueError(f"Constraint '{label}' at logical bit {lbit} conflicts with unredacted module ({r},{c})")
        mod_s[r, c] = mod_val

    info = inspect_unredacted_stream(version, ecc, mask_id, mod_raw)
    hdr_bits = 4 + (8 if version <= 9 else 16)

    if prefix:
        for k, ch in enumerate(prefix):
            for b in range(8):
                set_log_bit(hdr_bits + 8 * k + b, (ch >> (7 - b)) & 1, f"prefix[{k}]")

    if info["first_seg"] and info["first_seg"][0] == "BYTE":
        cnt = int(info["first_seg"][1])
        start_k = len(prefix) if prefix else 0
        end_k = cnt - (len(suffix) if suffix else 0)
        if suffix:
            for offset, ch in enumerate(suffix):
                k = end_k + offset
                for b in range(8):
                    set_log_bit(hdr_bits + 8 * k + b, (ch >> (7 - b)) & 1, f"suffix[{offset}]")

        if ascii_msb or charset is not None:
            for k in range(start_k, end_k):
                lbit = hdr_bits + 8 * k
                lcw, bo = lbit // 8, lbit % 8
                if lcw < data_cw:
                    tcw = log_to_tx[lcw]
                    r, c = coords[8 * tcw + bo]
                    if mod_s[r, c] == -1:
                        set_log_bit(lbit, 0, f"ascii_msb[{k}]")
                # Additional fixed bits per charset (MSB index 0..7)
                if charset in ("hex",):
                    # Both 0-9 (0011xxxx) and a-f (01100xxx) have bit index 2 (0x20) == 1
                    set_log_bit(lbit + 2, 1, f"hex_b5[{k}]")
                elif charset == "digits":
                    # 0-9 (0011xxxx): bit 1=0, bit 2=1, bit 3=1
                    set_log_bit(lbit + 1, 0, f"dig_b6[{k}]")
                    set_log_bit(lbit + 2, 1, f"dig_b5[{k}]")
                    set_log_bit(lbit + 3, 1, f"dig_b4[{k}]")

        # If padding immediately follows Byte segment + 4-bit terminator + 0..7 pad bits, fix terminator
        if pad_from is not None:
            seg_end = hdr_bits + 8 * cnt
            gap = 8 * pad_from - seg_end
            if 4 <= gap <= 11:
                for b in range(gap):
                    set_log_bit(seg_end + b, 0, f"term[{b}]")

    if pad_from is not None:
        best_phase = 0
        best_hits = (-1, -999)
        for ph in (0, 1):
            hits = 0
            misses = 0
            for idx_p, lcw in enumerate(range(pad_from, data_cw)):
                pb = 0xEC if ((idx_p + ph) % 2 == 0) else 0x11
                tcw = log_to_tx[lcw]
                for b in range(8):
                    r, c = coords[8 * tcw + b]
                    if mod_raw[r, c] != -1:
                        bit = int(mod_raw[r, c]) ^ (1 if mb_fn(r, c) else 0)
                        if bit == ((pb >> (7 - b)) & 1):
                            hits += 1
                        else:
                            misses += 1
            if (hits - misses, -ph) > best_hits:
                best_hits = (hits - misses, -ph)
                best_phase = ph

        for idx_p, lcw in enumerate(range(pad_from, data_cw)):
            pb = 0xEC if ((idx_p + best_phase) % 2 == 0) else 0x11
            for b in range(8):
                set_log_bit(8 * lcw + b, (pb >> (7 - b)) & 1, f"pad[{lcw}]")

    return mod_s


def _build_charset_gf2_rows(
    version: int,
    ecc: str,
    mask_id: int,
    mod_s: np.ndarray,
    u_idx: List[int],
    charset: Optional[str],
    start_k: int,
    end_k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build extra GF(2) linear parity equations implied by `charset` over Byte segment [start_k..end_k)."""
    if charset not in ("hex", "HEX") or end_k <= start_k:
        return np.zeros((0, len(u_idx)), dtype=np.uint8), np.zeros(0, dtype=np.uint8)

    coords = qr_spec.data_bit_coords(version)
    log_to_tx = qr_spec.logical_to_tx_cw_index(version, ecc)
    mb_fn = qr_spec.MASK_FUNCS[mask_id]
    hdr_bits = 4 + (8 if version <= 9 else 16)
    pos_map = {idx: u for u, idx in enumerate(u_idx)}

    rows: List[np.ndarray] = []
    rhss: List[int] = []

    def add_xor_eq(bit_offsets: Tuple[int, ...], target: int, k: int) -> None:
        row = np.zeros(len(u_idx), dtype=np.uint8)
        rv = target
        for bo in bit_offsets:
            lbit = hdr_bits + 8 * k + bo
            tcw = log_to_tx[lbit // 8]
            tidx = 8 * tcw + (lbit % 8)
            r, c = coords[tidx]
            mb = 1 if mb_fn(r, c) else 0
            if tidx in pos_map:
                row[pos_map[tidx]] ^= 1
                rv ^= mb
            else:
                rv ^= (int(mod_s[r, c]) ^ mb)
        if np.any(row):
            rows.append(row)
            rhss.append(rv)

    for k in range(start_k, end_k):
        if charset == "hex":
            # 0-9: 0011xxxx, a-f: 01100xxx => bit 1 (0x40) ^ bit 3 (0x10) == 1
            add_xor_eq((1, 3), 1, k)
        elif charset == "HEX":
            # 0-9: 0011xxxx, A-F: 01000xxx => bit1 ^ bit2 == 1 and bit2 ^ bit3 == 0
            add_xor_eq((1, 2), 1, k)
            add_xor_eq((2, 3), 0, k)

    if not rows:
        return np.zeros((0, len(u_idx)), dtype=np.uint8), np.zeros(0, dtype=np.uint8)
    return np.array(rows, dtype=np.uint8), np.array(rhss, dtype=np.uint8)


def _gf2_rref_osd(
    H_s: np.ndarray, rhs: np.ndarray, rel: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute GF(2) RREF sorted ascending by `rel` (most reliable columns become free bits).

    Returns (y_const, G_basis, free_orig_cols).
    """
    M_rs, U = H_s.shape
    perm = np.argsort(rel, kind="mergesort")
    aug = np.hstack([H_s[:, perm], rhs[:, None]]).astype(np.uint8)

    piv_rows: List[int] = []
    piv_cols: List[int] = []
    free_cols: List[int] = []
    r = 0
    for c in range(U):
        piv = next((rr for rr in range(r, M_rs) if aug[rr, c]), None)
        if piv is None:
            free_cols.append(c)
            continue
        if piv != r:
            aug[[r, piv]] = aug[[piv, r]]
        # Eliminate above and below
        rows_to_xor = np.where((aug[:, c] == 1) & (np.arange(M_rs) != r))[0]
        if len(rows_to_xor) > 0:
            aug[rows_to_xor] ^= aug[r]
        piv_rows.append(r)
        piv_cols.append(c)
        r += 1

    rank = len(piv_cols)
    if any(aug[rr, -1] for rr in range(rank, M_rs)):
        raise ValueError("GF(2) Reed-Solomon parity system is inconsistent under current constraints.")

    K_free = len(free_cols)
    y_const_p = np.zeros(U, dtype=np.uint8)
    for rr, pc in zip(piv_rows, piv_cols):
        y_const_p[pc] = aug[rr, -1]

    G_basis_p = np.zeros((K_free, U), dtype=np.uint8)
    for k, fc in enumerate(free_cols):
        G_basis_p[k, fc] = 1
        for rr, pc in zip(piv_rows, piv_cols):
            if aug[rr, fc]:
                G_basis_p[k, pc] = 1

    inv_perm = np.argsort(perm)
    y_const = y_const_p[inv_perm]
    G_basis = G_basis_p[:, inv_perm] if K_free > 0 else np.zeros((0, U), dtype=np.uint8)
    free_orig_cols = perm[np.array(free_cols, dtype=int)] if K_free > 0 else np.zeros(0, dtype=int)
    return y_const, G_basis, free_orig_cols


def solve_qr(
    geom: Dict[str, object],
    mod_s: np.ndarray,
    mosaic: Optional[Dict[str, object]] = None,
    cal: Optional[Dict[str, object]] = None,
    max_osd: int = 4,
    sa_runs: int = 128,
    charset: Optional[str] = None,
    prefix: Optional[bytes] = None,
    suffix: Optional[bytes] = None,
    img: Optional[np.ndarray] = None,
    raw_occ_mask: Optional[np.ndarray] = None,
    box: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, object]:
    """Solve for unknown modules using RS GF(2) parity + linear-light mosaic OSD/SA or PSF ranking."""
    version = int(geom["version"])
    ecc = str(geom["ecc"])
    mask_id = int(geom["mask_id"])
    coords = qr_spec.data_bit_coords(version)
    log_to_tx = qr_spec.logical_to_tx_cw_index(version, ecc)
    tot_cw, _, _ = qr_spec.total_codewords(version, ecc)

    u_idx, H_s, rhs = qr_spec.build_gf2_system(version, ecc, mask_id, mod_s)
    M_rs, U = H_s.shape

    info = inspect_unredacted_stream(version, ecc, mask_id, mod_s)
    seg_cnt = int(info["first_seg"][1]) if (info["first_seg"] and info["first_seg"][0] == "BYTE" and info["first_seg"][1] is not None) else 0
    start_k = len(prefix) if prefix else 0
    end_k = max(start_k, seg_cnt - (len(suffix) if suffix else 0))
    if charset and seg_cnt > 0 and U > 0:
        H_ch, rhs_ch = _build_charset_gf2_rows(version, ecc, mask_id, mod_s, u_idx, charset, start_k, end_k)
        if H_ch.shape[0] > 0:
            H_s = np.vstack([H_s, H_ch])
            rhs = np.concatenate([rhs, rhs_ch])
            M_rs = H_s.shape[0]

    if U == 0:
        mat_full = mod_s.copy()
        for idx in range(tot_cw * 8, len(coords)):
            r, c = coords[idx]
            if mat_full[r, c] == -1:
                mat_full[r, c] = 0 ^ (1 if qr_spec.MASK_FUNCS[mask_id](r, c) else 0)
        cws = qr_spec.matrix_to_codewords(version, ecc, mask_id, mat_full)
        syns = qr_spec.compute_syndromes(version, ecc, cws)
        dec = qr_spec.decode_bitstream(version, ecc, cws)
        return {
            "U": 0,
            "K_free": 0,
            "candidates": [{"w_rmse": 0.0, "int_rmse": 0.0, "all_rmse": 0.0, "matrix": mat_full, "cws": cws, "syns": syns, "decoded": dec}],
        }

    if mosaic is not None and cal is not None:
        obs = mosaic["obs"]
        ny, nx = obs.shape
        obs_f = obs.ravel()
        gam, iw, ib = float(cal["gam"]), float(cal["iw"]), float(cal["ib"])
        Lw, Lb = iw ** gam, ib ** gam
        W, cb = vision.build_mosaic_weights(geom, mosaic, cal, mod_s, u_idx, coords)

        L_obs = obs_f ** gam
        target_fb = (L_obs - Lw) / (Lb - Lw)
        tu = target_fb - cb
        is_int = np.array([1 <= m // nx <= ny - 2 and 1 <= m % nx <= nx - 2 for m in range(ny * nx)], dtype=int)
        d_scale = np.abs((Lb - Lw) / (gam * (np.clip(L_obs, 100.0, None) ** (1.0 - 1.0 / gam))))
        mw_lin = np.where(is_int == 1, 1.0, 0.35) * (d_scale / 175.0) ** 2
        mw_srgb = np.where(is_int == 1, 1.0, 0.35)

        WtW = (W * mw_lin[:, None]).T @ W + 1e-4 * np.eye(U)
        Wtb = (W * mw_lin[:, None]).T @ tu + 1e-4 * 0.5
        L_eig = float(np.linalg.eigvalsh(WtW).max())
        y_cont = np.full(U, 0.5)
        for _ in range(4000):
            y_cont = np.clip(y_cont - (WtW @ y_cont - Wtb) / L_eig, 0.0, 1.0)
        diag_curv = np.sum((W ** 2) * mw_lin[:, None], axis=0)
        rel = ((2.0 * y_cont - 1.0) ** 2) * diag_curv + 1e-9 * np.abs(y_cont - 0.5)
    else:
        obs_f = np.zeros(0)
        W = np.zeros((0, U))
        cb = np.zeros(0)
        mw_srgb = np.zeros(0)
        is_int = np.zeros(0, dtype=int)
        gam, Lw, Lb = 2.2, 230.0 ** 2.2, 55.0 ** 2.2
        y_cont = np.full(U, 0.5)
        rel = np.arange(U, dtype=float)

    y_const, G_basis, free_orig_cols = _gf2_rref_osd(H_s, rhs, rel)
    K_free = G_basis.shape[0]
    z0 = np.array([int(round(y_cont[fc])) for fc in free_orig_cols], dtype=np.uint8)

    sol_vectors: List[Tuple[float, float, float, np.ndarray]] = []
    if K_free == 0:
        sol_vectors.append((0.0, 0.0, 0.0, y_const))
    elif mosaic is None:
        has_charset = bool(charset and charset in CHARSET_BYTES and seg_cnt > 0 and end_k > start_k)
        max_k = 32 if has_charset else 18
        if K_free > max_k:
            raise ValueError(
                f"Non-mosaic redaction has K_free={K_free} > {max_k}; add --prefix / --suffix / --charset / --pad-from."
            )
        if has_charset:
            n_ch = end_k - start_k
            hdr_bits = 4 + (8 if version <= 9 else 16)
            mb_fn = qr_spec.MASK_FUNCS[mask_id]
            pos_map = {idx: u for u, idx in enumerate(u_idx)}
            base_bytes = np.zeros(n_ch, dtype=np.uint8)
            G_bytes = np.zeros((K_free, n_ch), dtype=np.uint8)
            for j, k in enumerate(range(start_k, end_k)):
                for bo in range(8):
                    lbit = hdr_bits + 8 * k + bo
                    tcw = log_to_tx[lbit // 8]
                    tidx = 8 * tcw + (lbit % 8)
                    r, c = coords[tidx]
                    mb = 1 if mb_fn(r, c) else 0
                    if tidx in pos_map:
                        u = pos_map[tidx]
                        if y_const[u] ^ mb:
                            base_bytes[j] |= 1 << (7 - bo)
                        for fk in range(K_free):
                            if G_basis[fk, u]:
                                G_bytes[fk, j] ^= 1 << (7 - bo)
                    else:
                        if int(mod_s[r, c]) ^ mb:
                            base_bytes[j] |= 1 << (7 - bo)

            lut = np.zeros(256, dtype=bool)
            for b in CHARSET_BYTES[charset]:
                lut[b] = True

            if K_free <= 20:
                k_lo = min(K_free, 10)
                k_hi = K_free - k_lo
                lo_masks = np.zeros((1 << k_lo, n_ch), dtype=np.uint8)
                for i in range(1 << k_lo):
                    v = base_bytes.copy()
                    for b in range(k_lo):
                        if (i >> b) & 1:
                            v ^= G_bytes[b]
                    lo_masks[i] = v

                hi_masks = np.zeros((1 << k_hi, n_ch), dtype=np.uint8)
                for i in range(1 << k_hi):
                    v = np.zeros(n_ch, dtype=np.uint8)
                    for b in range(k_hi):
                        if (i >> b) & 1:
                            v ^= G_bytes[k_lo + b]
                    hi_masks[i] = v

                for hi_i in range(1 << k_hi):
                    cand = lo_masks ^ hi_masks[hi_i]
                    ok = np.all(lut[cand], axis=1)
                    if np.any(ok):
                        for lo_i in np.where(ok)[0]:
                            z_mask = (hi_i << k_lo) | int(lo_i)
                            y = y_const.copy()
                            for b in range(K_free):
                                if (z_mask >> b) & 1:
                                    y ^= G_basis[b]
                            sol_vectors.append((0.0, 0.0, 0.0, y))
                            if len(sol_vectors) >= 128:
                                break
                    if len(sol_vectors) >= 128:
                        break
            else:
                # Echelon-ordered byte-pruned DFS over segment bits for K_free up to 32
                n_bits = n_ch * 8
                G_bits = np.unpackbits(G_bytes, axis=1)
                G_full = G_basis.copy()
                rk_e = 0
                piv_bits: List[int] = []
                for col in range(n_bits):
                    pv = -1
                    for rr in range(rk_e, K_free):
                        if G_bits[rr, col]:
                            pv = rr
                            break
                    if pv == -1:
                        continue
                    if pv != rk_e:
                        G_bits[[rk_e, pv]] = G_bits[[pv, rk_e]]
                        G_full[[rk_e, pv]] = G_full[[pv, rk_e]]
                    for rr in range(K_free):
                        if rr != rk_e and G_bits[rr, col]:
                            G_bits[rr] ^= G_bits[rk_e]
                            G_full[rr] ^= G_full[rk_e]
                    piv_bits.append(col)
                    rk_e += 1
                if K_free - rk_e > 6:
                    raise ValueError(
                        f"Non-mosaic redaction leaves {K_free - rk_e} free bits outside constrained segment; add --pad-from / --prefix / --suffix."
                    )

                def _bits_to_int(arr: np.ndarray) -> int:
                    val = 0
                    for idx_b, bit_v in enumerate(arr):
                        if bit_v:
                            val |= 1 << idx_b
                    return val

                base_bits = np.unpackbits(base_bytes)
                base_int = _bits_to_int(base_bits)
                g_ints = [_bits_to_int(G_bits[i]) for i in range(rk_e)]
                lut_list = lut.tolist()

                def _byte_at(cur_int: int, j_byte: int) -> int:
                    s = 8 * j_byte
                    val = 0
                    for bo in range(8):
                        val = (val << 1) | ((cur_int >> (s + bo)) & 1)
                    return val

                # Precompute which byte indices j are finalized at each depth d
                fin_bytes: List[List[int]] = []
                for d in range(rk_e):
                    p_cur = piv_bits[d]
                    p_nxt = piv_bits[d + 1] if d + 1 < rk_e else n_bits
                    fin_bytes.append([j for j in range(n_ch) if p_cur <= 8 * j + 7 < p_nxt])

                def _dfs(d: int, cur_int: int, y_cur: np.ndarray) -> None:
                    if len(sol_vectors) >= 128:
                        return
                    if d == rk_e:
                        for j in range(n_ch):
                            if not lut_list[_byte_at(cur_int, j)]:
                                return
                        tail_k = K_free - rk_e
                        for t_mask in range(1 << tail_k):
                            yt = y_cur.copy()
                            for tb in range(tail_k):
                                if (t_mask >> tb) & 1:
                                    yt ^= G_full[rk_e + tb]
                            sol_vectors.append((0.0, 0.0, 0.0, yt))
                            if len(sol_vectors) >= 128:
                                return
                        return
                    for choice in (0, 1):
                        nxt_int = cur_int ^ g_ints[d] if choice else cur_int
                        ok = True
                        for j in fin_bytes[d]:
                            if not lut_list[_byte_at(nxt_int, j)]:
                                ok = False
                                break
                        if ok:
                            nxt_y = (y_cur ^ G_full[d]) if choice else y_cur
                            _dfs(d + 1, nxt_int, nxt_y)
                            if len(sol_vectors) >= 128:
                                return

                # Verify bytes finalized before first pivot
                p0 = piv_bits[0] if rk_e > 0 else n_bits
                if all(lut_list[_byte_at(base_int, j)] for j in range(n_ch) if 8 * j + 7 < p0):
                    _dfs(0, base_int, y_const)
        else:
            for mask in range(1 << K_free):
                y = y_const.copy()
                for k in range(K_free):
                    if (mask >> k) & 1:
                        y ^= G_basis[k]
                sol_vectors.append((0.0, 0.0, 0.0, y))
    else:
        solver_bin = _ensure_solver_binary()
        with tempfile.TemporaryDirectory() as tmpd:
            prob_path = os.path.join(tmpd, "prob.txt")
            out_path = os.path.join(tmpd, "sol.txt")
            M_mos = len(obs_f)
            with open(prob_path, "w") as f:
                f.write(f"{U} {M_rs} {M_mos} {K_free} {gam:.6f} {Lw:.6f} {Lb:.6f}\n")
                for r in range(M_rs):
                    f.write("".join(map(str, H_s[r])) + f" {rhs[r]}\n")
                for m in range(M_mos):
                    nz = np.where(W[m] > 1e-6)[0]
                    terms = " ".join(f"{u} {W[m, u]:.8f}" for u in nz)
                    f.write(f"{obs_f[m]:.4f} {cb[m]:.8f} {mw_srgb[m]:.4f} {int(is_int[m])} {len(nz)} {terms}\n")
                f.write("".join(map(str, y_const)) + "\n")
                for k in range(K_free):
                    f.write("".join(map(str, G_basis[k])) + "\n")
                f.write("".join(map(str, z0)) + "\n")

            subprocess.run([solver_bin, prob_path, out_path, str(max_osd), str(sa_runs)], check=True)
            with open(out_path) as f:
                slines = f.read().splitlines()
            n_top, _ = map(int, slines[0].split())
            for i in range(n_top):
                wr, ir, ar, bstr = slines[1 + i].split()
                sol_vectors.append((float(wr), float(ir), float(ar), np.array([int(c) for c in bstr], dtype=np.uint8)))

    candidates = []
    for wr, ir, ar, yv in sol_vectors:
        mat = mod_s.copy()
        for u, bit_val in zip(u_idx, yv):
            r, c = coords[u]
            mat[r, c] = int(bit_val)
        # Fill any unknown remainder bits as unmasked 0
        for idx in range(tot_cw * 8, len(coords)):
            r, c = coords[idx]
            if mat[r, c] == -1:
                mat[r, c] = 0 ^ (1 if qr_spec.MASK_FUNCS[mask_id](r, c) else 0)
        cws = qr_spec.matrix_to_codewords(version, ecc, mask_id, mat)
        syns = qr_spec.compute_syndromes(version, ecc, cws)
        dec = qr_spec.decode_bitstream(version, ecc, cws)
        candidates.append({
            "w_rmse": wr,
            "int_rmse": ir,
            "all_rmse": ar,
            "matrix": mat,
            "cws": cws,
            "syns": syns,
            "nonzero_syns": sum(x != 0 for x in syns),
            "decoded": dec,
        })

    # If pure erasure (mosaic is None), filter & rank by PSF consistency on unoccluded pixels!
    if mosaic is None:
        if len(candidates) > 1 and img is not None:
            valid_cands = [c for c in candidates if c["decoded"]["valid_structure"] and c["decoded"]["valid_padding"]]
            if valid_cands:
                candidates = valid_cands
            psf_scores = vision.score_candidates_psf(
                img, geom, [c["matrix"] for c in candidates], occ_mask=raw_occ_mask, box=box
            )
            for cand, (rn, ra) in zip(candidates, psf_scores):
                cand["w_rmse"] = rn
                cand["int_rmse"] = rn
                cand["all_rmse"] = ra
        candidates.sort(
            key=lambda d: (
                not (d["decoded"]["valid_structure"] and d["decoded"]["valid_padding"]),
                d["w_rmse"],
                -sum(32 <= b < 127 for b in d["decoded"]["payload_bytes"]),
            )
        )

    return {"U": U, "K_free": K_free, "candidates": candidates}

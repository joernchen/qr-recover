"""ISO/IEC 18004 QR Code specification helpers (Versions 1-10, ECC L/M/Q/H).

Provides fixed pattern layout, zig-zag data bit placement, multi-block
interleaving, GF(256) Reed-Solomon syndrome parity-check matrix construction,
BCH(15, 5) format-information decoding, and QR bitstream segment parsing.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

# ECC levels indexed per QR format info bits (2-bit code -> letter)
FORMAT_ECC_MAP = {0b01: "L", 0b00: "M", 0b11: "Q", 0b10: "H"}
ECC_FORMAT_MAP = {v: k for k, v in FORMAT_ECC_MAP.items()}

MASK_FUNCS = [
    lambda r, c: ((r + c) % 2) == 0,
    lambda r, c: (r % 2) == 0,
    lambda r, c: (c % 3) == 0,
    lambda r, c: ((r + c) % 3) == 0,
    lambda r, c: ((r // 2 + c // 3) % 2) == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) == 0,
    lambda r, c: (((r * c) % 2 + (r * c) % 3) % 2) == 0,
    lambda r, c: (((r + c) % 2 + (r * c) % 3) % 2) == 0,
]

ALIGN_CENTERS: Dict[int, List[int]] = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
    7: [6, 22, 38],
    8: [6, 24, 42],
    9: [6, 26, 46],
    10: [6, 28, 50],
}

# (ec_per_block, g1_count, g1_data, g2_count, g2_data)
RS_TABLE: Dict[Tuple[int, str], Tuple[int, int, int, int, int]] = {
    (1, "L"): (7, 1, 19, 0, 0),
    (1, "M"): (10, 1, 16, 0, 0),
    (1, "Q"): (13, 1, 13, 0, 0),
    (1, "H"): (17, 1, 9, 0, 0),
    (2, "L"): (10, 1, 34, 0, 0),
    (2, "M"): (16, 1, 28, 0, 0),
    (2, "Q"): (22, 1, 22, 0, 0),
    (2, "H"): (28, 1, 16, 0, 0),
    (3, "L"): (15, 1, 55, 0, 0),
    (3, "M"): (26, 1, 44, 0, 0),
    (3, "Q"): (18, 2, 17, 0, 0),
    (3, "H"): (22, 2, 13, 0, 0),
    (4, "L"): (20, 1, 80, 0, 0),
    (4, "M"): (18, 2, 32, 0, 0),
    (4, "Q"): (26, 2, 24, 0, 0),
    (4, "H"): (16, 4, 9, 0, 0),
    (5, "L"): (26, 1, 108, 0, 0),
    (5, "M"): (24, 2, 43, 0, 0),
    (5, "Q"): (18, 2, 15, 2, 16),
    (5, "H"): (22, 2, 11, 2, 12),
    (6, "L"): (18, 2, 68, 0, 0),
    (6, "M"): (16, 4, 27, 0, 0),
    (6, "Q"): (24, 4, 19, 0, 0),
    (6, "H"): (28, 4, 15, 0, 0),
    (7, "L"): (20, 2, 78, 0, 0),
    (7, "M"): (18, 4, 31, 0, 0),
    (7, "Q"): (18, 2, 14, 4, 15),
    (7, "H"): (26, 4, 13, 1, 14),
    (8, "L"): (24, 2, 97, 0, 0),
    (8, "M"): (22, 2, 38, 2, 39),
    (8, "Q"): (22, 4, 18, 2, 19),
    (8, "H"): (26, 4, 14, 2, 15),
    (9, "L"): (30, 2, 116, 0, 0),
    (9, "M"): (22, 3, 36, 2, 37),
    (9, "Q"): (20, 4, 16, 4, 17),
    (9, "H"): (24, 4, 12, 4, 13),
    (10, "L"): (18, 2, 68, 2, 69),
    (10, "M"): (26, 4, 43, 1, 44),
    (10, "Q"): (24, 6, 19, 2, 20),
    (10, "H"): (28, 6, 15, 2, 16),
}

# GF(256) with primitive polynomial 0x11d
GF_EXP = [0] * 512
GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    GF_EXP[_i] = _x
    GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    GF_EXP[_i] = GF_EXP[_i - 255]


def gf_mul(a: int, b: int) -> int:
    """Multiply two elements in GF(256) modulo 0x11d."""
    return 0 if (a == 0 or b == 0) else GF_EXP[GF_LOG[a] + GF_LOG[b]]


def mask_bit(mask_id: int, r: int, c: int) -> int:
    """Return QR mask value (0 or 1) at matrix module (r, c)."""
    return 1 if MASK_FUNCS[mask_id](r, c) else 0


def format_coords(version: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return the two 15-bit format information coordinate lists (MSB b14 to LSB b0)."""
    n = 17 + 4 * version
    copy1 = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    copy2 = [
        (n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
        (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1),
    ]
    return copy1, copy2


def decode_format_bits(raw15: Optional[int], raw15_mask: Optional[int] = None) -> Tuple[str, int, int]:
    """Decode raw 15-bit masked format word via nearest BCH(15, 5) codeword.

    If `raw15_mask` is provided (15-bit mask of known bits), compares only known bits.
    Returns (ecc_level, mask_id, hamming_distance).
    """
    best = (999, "L", 0)
    mask_xor = 0b101010000010010
    for ecc_bits, ecc_name in FORMAT_ECC_MAP.items():
        for mask_id in range(8):
            data5 = (ecc_bits << 3) | mask_id
            rem = data5 << 10
            for shift in range(4, -1, -1):
                if rem & (1 << (shift + 10)):
                    rem ^= 0b10100110111 << shift
            code15 = ((data5 << 10) | rem) ^ mask_xor
            if raw15 is None:
                continue
            diff = code15 ^ raw15
            if raw15_mask is not None:
                diff &= raw15_mask
            dist = bin(diff).count("1")
            if dist < best[0]:
                best = (dist, ecc_name, mask_id)
    return best[1], best[2], best[0]


def encode_format_bits(ecc: str, mask_id: int) -> int:
    """Compute the 15-bit masked format information word for (ecc, mask_id)."""
    data5 = (ECC_FORMAT_MAP[ecc] << 3) | mask_id
    rem = data5 << 10
    for shift in range(4, -1, -1):
        if rem & (1 << (shift + 10)):
            rem ^= 0b10100110111 << shift
    return ((data5 << 10) | rem) ^ 0b101010000010010


def encode_version_bits(version: int) -> int:
    """Compute the 18-bit BCH(18, 6) version info word for version >= 7."""
    rem = version << 12
    for shift in range(5, -1, -1):
        if rem & (1 << (shift + 12)):
            rem ^= 0b1111100100101 << shift
    return (version << 12) | rem


def fixed_pattern_matrix(version: int, ecc: Optional[str] = None, mask_id: Optional[int] = None) -> np.ndarray:
    """Return NxN matrix with fixed functional modules in {0, 1} and data/EC slots as -1."""
    n = 17 + 4 * version
    mat = np.full((n, n), -1, dtype=int)

    def place_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < n and 0 <= c < n:
                    if dr in (-1, 7) or dc in (-1, 7):
                        mat[r, c] = 0
                    elif dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                        mat[r, c] = 1
                    else:
                        mat[r, c] = 0

    place_finder(0, 0)
    place_finder(0, n - 7)
    place_finder(n - 7, 0)

    # Alignment patterns
    centers = ALIGN_CENTERS[version]
    for r0 in centers:
        for c0 in centers:
            if (r0 == 6 and c0 == 6) or (r0 == 6 and c0 == n - 7) or (r0 == n - 7 and c0 == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    mat[r0 + dr, c0 + dc] = 1 if (abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)) else 0

    # Timing patterns & dark module
    for i in range(8, n - 8):
        mat[6, i] = 1 if i % 2 == 0 else 0
        mat[i, 6] = 1 if i % 2 == 0 else 0
    mat[n - 8, 8] = 1

    # Reserve or populate format info positions
    c1, c2 = format_coords(version)
    if ecc is not None and mask_id is not None:
        fmt = encode_format_bits(ecc, mask_id)
        for idx, ((r1, col1), (r2, col2)) in enumerate(zip(c1, c2)):
            bit = (fmt >> (14 - idx)) & 1
            mat[r1, col1] = bit
            mat[r2, col2] = bit
    else:
        for (r1, col1), (r2, col2) in zip(c1, c2):
            mat[r1, col1] = -2  # reserved functional slot
            mat[r2, col2] = -2

    # Version info (versions >= 7)
    if version >= 7:
        vbits = encode_version_bits(version)
        for idx in range(18):
            bit = (vbits >> idx) & 1
            r = idx // 3
            c = n - 11 + (idx % 3)
            mat[r, c] = bit
            mat[c, r] = bit

    return mat


def data_bit_coords(version: int) -> List[Tuple[int, int]]:
    """Return the exact zig-zag list of (r, c) coordinates for all data + EC + remainder bits."""
    n = 17 + 4 * version
    mat = fixed_pattern_matrix(version)
    coords: List[Tuple[int, int]] = []
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                if mat[r, col + dc] == -1:
                    coords.append((r, col + dc))
        col -= 2
        up = not up
    return coords


def build_rs_blocks(version: int, ecc: str) -> List[Tuple[List[int], List[int]]]:
    """Return list of RS blocks as (data_cw_indices, ec_cw_indices) in interleaved transmission order."""
    ec_per, g1_cnt, g1_data, g2_cnt, g2_data = RS_TABLE[(version, ecc)]
    total_blocks = g1_cnt + g2_cnt
    block_data_len = [g1_data] * g1_cnt + [g2_data] * g2_cnt
    data_cw_lists: List[List[int]] = [[] for _ in range(total_blocks)]
    ec_cw_lists: List[List[int]] = [[] for _ in range(total_blocks)]

    tx_idx = 0
    max_data = max(block_data_len)
    for col in range(max_data):
        for b in range(total_blocks):
            if col < block_data_len[b]:
                data_cw_lists[b].append(tx_idx)
                tx_idx += 1

    for col in range(ec_per):
        for b in range(total_blocks):
            ec_cw_lists[b].append(tx_idx)
            tx_idx += 1

    return list(zip(data_cw_lists, ec_cw_lists))


def total_codewords(version: int, ecc: str) -> Tuple[int, int, int]:
    """Return (total_cw, total_data_cw, total_ec_cw) for (version, ecc)."""
    ec_per, g1_cnt, g1_data, g2_cnt, g2_data = RS_TABLE[(version, ecc)]
    data_cw = g1_cnt * g1_data + g2_cnt * g2_data
    ec_cw = (g1_cnt + g2_cnt) * ec_per
    return data_cw + ec_cw, data_cw, ec_cw


def compute_syndromes(version: int, ecc: str, cws: List[int]) -> List[int]:
    """Compute all GF(256) RS syndromes across all RS blocks of (version, ecc)."""
    ec_per, _, _, _, _ = RS_TABLE[(version, ecc)]
    blocks = build_rs_blocks(version, ecc)
    syns: List[int] = []
    for d_idx, e_idx in blocks:
        blk = [cws[i] for i in d_idx] + [cws[i] for i in e_idx]
        for s in range(ec_per):
            root = GF_EXP[s]
            acc = 0
            for v in blk:
                acc = gf_mul(acc, root) ^ v
            syns.append(acc)
    return syns


def build_gf2_system(
    version: int,
    ecc: str,
    mask_id: int,
    mod_known: np.ndarray,
    include_remainder_zero: bool = False,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Build linear GF(2) RS parity system H_s @ y == rhs (mod 2) over unknown data/EC bits.

    `mod_known` uses -1 for unknown modules and {0, 1} for known dark/light modules.
    Returns (u_idx, H_s, rhs) where `u_idx` maps variable index -> bitstream bit index.
    """
    coords = data_bit_coords(version)
    tot_cw, _, _ = total_codewords(version, ecc)
    total_bits = tot_cw * 8
    mb_fn = MASK_FUNCS[mask_id]

    u_idx: List[int] = []
    idx_to_u: Dict[int, int] = {}
    for idx in range(total_bits):
        r, c = coords[idx]
        if mod_known[r, c] == -1:
            idx_to_u[idx] = len(u_idx)
            u_idx.append(idx)

    U = len(u_idx)
    base_cw = [0] * tot_cw
    for i in range(tot_cw):
        val = 0
        for b in range(8):
            idx = 8 * i + b
            r, c = coords[idx]
            mb = 1 if mb_fn(r, c) else 0
            bit = (int(mod_known[r, c]) ^ mb) if mod_known[r, c] != -1 else mb
            val |= bit << (7 - b)
        base_cw[i] = val

    ec_per, _, _, _, _ = RS_TABLE[(version, ecc)]
    blocks = build_rs_blocks(version, ecc)
    M_rs = len(blocks) * ec_per * 8

    # Map codeword index -> (block_id, position_within_block, block_len)
    cw_to_blk: Dict[int, Tuple[int, int, int]] = {}
    for blk_id, (d_idx, e_idx) in enumerate(blocks):
        full_blk = d_idx + e_idx
        blen = len(full_blk)
        for pos, cw_i in enumerate(full_blk):
            cw_to_blk[cw_i] = (blk_id, pos, blen)

    rhs = np.zeros(M_rs, dtype=np.uint8)
    for blk_id, (d_idx, e_idx) in enumerate(blocks):
        blk = [base_cw[i] for i in d_idx] + [base_cw[i] for i in e_idx]
        for s in range(ec_per):
            root = GF_EXP[s]
            acc = 0
            for v in blk:
                acc = gf_mul(acc, root) ^ v
            row_base = (blk_id * ec_per + s) * 8
            for bo in range(8):
                rhs[row_base + bo] = (acc >> (7 - bo)) & 1

    H_s = np.zeros((M_rs, U), dtype=np.uint8)
    for col_j, idx in enumerate(u_idx):
        cw_i = idx // 8
        bic = 7 - (idx % 8)
        blk_id, pos, blen = cw_to_blk[cw_i]
        pw = (blen - 1) - pos
        vac = 1 << bic
        for s in range(ec_per):
            ct = gf_mul(vac, GF_EXP[(s * pw) % 255])
            row_base = (blk_id * ec_per + s) * 8
            for bo in range(8):
                H_s[row_base + bo, col_j] = (ct >> (7 - bo)) & 1

    if include_remainder_zero and len(coords) > total_bits:
        for idx in range(total_bits, len(coords)):
            r, c = coords[idx]
            if mod_known[r, c] == -1:
                pass  # remainder bits are not in u_idx[0:total_bits]; set directly if needed

    return u_idx, H_s, rhs


def deinterleave_data_codewords(version: int, ecc: str, cws: List[int]) -> List[int]:
    """Return data codewords in logical bitstream order (block 0 followed by block 1, ...)."""
    blocks = build_rs_blocks(version, ecc)
    data_cws: List[int] = []
    for d_idx, _ in blocks:
        for cw_i in d_idx:
            data_cws.append(cws[cw_i])
    return data_cws


def logical_to_tx_cw_index(version: int, ecc: str) -> List[int]:
    """Map logical data codeword index (0..data_cw-1) -> transmitted codeword index in `cws`."""
    blocks = build_rs_blocks(version, ecc)
    mapping: List[int] = []
    for d_idx, _ in blocks:
        mapping.extend(d_idx)
    return mapping


def decode_bitstream(version: int, ecc: str, cws: List[int]) -> Dict[str, object]:
    """Parse QR data codewords into structured segments and decoded text/bytes."""
    data_cws = deinterleave_data_codewords(version, ecc, cws)
    data_cw = len(data_cws)
    bs = "".join(f"{b:08b}" for b in data_cws)

    def cci_bits(mode: str) -> int:
        if version <= 9:
            return {"0001": 10, "0010": 9, "0100": 8}.get(mode, 8)
        return {"0001": 12, "0010": 11, "0100": 16}.get(mode, 16)

    alnum_tbl = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
    pos = 0
    segments = []
    decoded_parts: List[bytes] = []
    valid_structure = True

    while pos + 4 <= len(bs):
        mode = bs[pos : pos + 4]
        pos += 4
        if mode == "0000":
            segments.append(("TERM", 0, ""))
            break
        elif mode == "0100":  # Byte
            nb = cci_bits(mode)
            if pos + nb > len(bs):
                valid_structure = False
                break
            cnt = int(bs[pos : pos + nb], 2)
            pos += nb
            if pos + 8 * cnt > len(bs):
                valid_structure = False
                break
            raw = bytes(int(bs[pos + 8 * i : pos + 8 * (i + 1)], 2) for i in range(cnt))
            pos += 8 * cnt
            segments.append(("BYTE", cnt, raw))
            decoded_parts.append(raw)
        elif mode == "0001":  # Numeric
            nb = cci_bits(mode)
            if pos + nb > len(bs):
                valid_structure = False
                break
            cnt = int(bs[pos : pos + nb], 2)
            pos += nb
            out = []
            ok = True
            for _ in range(cnt // 3):
                if pos + 10 > len(bs):
                    ok = False
                    break
                val = int(bs[pos : pos + 10], 2)
                pos += 10
                if val >= 1000:
                    ok = False
                out.append(f"{val:03d}")
            if cnt % 3 == 2 and ok:
                if pos + 7 > len(bs):
                    ok = False
                else:
                    val = int(bs[pos : pos + 7], 2)
                    pos += 7
                    if val >= 100:
                        ok = False
                    out.append(f"{val:02d}")
            elif cnt % 3 == 1 and ok:
                if pos + 4 > len(bs):
                    ok = False
                else:
                    val = int(bs[pos : pos + 4], 2)
                    pos += 4
                    if val >= 10:
                        ok = False
                    out.append(f"{val:01d}")
            if not ok:
                valid_structure = False
                break
            s_out = "".join(out)
            segments.append(("NUMERIC", cnt, s_out))
            decoded_parts.append(s_out.encode("ascii"))
        elif mode == "0010":  # Alphanumeric
            nb = cci_bits(mode)
            if pos + nb > len(bs):
                valid_structure = False
                break
            cnt = int(bs[pos : pos + nb], 2)
            pos += nb
            out = []
            ok = True
            for _ in range(cnt // 2):
                if pos + 11 > len(bs):
                    ok = False
                    break
                val = int(bs[pos : pos + 11], 2)
                pos += 11
                if val >= 45 * 45:
                    ok = False
                else:
                    out.append(alnum_tbl[val // 45] + alnum_tbl[val % 45])
            if cnt % 2 == 1 and ok:
                if pos + 6 > len(bs):
                    ok = False
                else:
                    val = int(bs[pos : pos + 6], 2)
                    pos += 6
                    if val >= 45:
                        ok = False
                    else:
                        out.append(alnum_tbl[val])
            if not ok:
                valid_structure = False
                break
            s_out = "".join(out)
            segments.append(("ALNUM", cnt, s_out))
            decoded_parts.append(s_out.encode("ascii"))
        else:
            valid_structure = False
            segments.append((f"UNKNOWN_{mode}", 0, bs[pos : pos + 24]))
            break

    # Verify pad codewords after terminator + zero-bit pad
    pad_ok = True
    if segments and segments[-1][0] == "TERM":
        rem_bits = (8 - (pos % 8)) % 8
        if bs[pos : pos + rem_bits] != "0" * rem_bits:
            pad_ok = False
        pad_start_cw = (pos + rem_bits) // 8
        for idx_p, cw_i in enumerate(range(pad_start_cw, data_cw)):
            expected = 0xEC if idx_p % 2 == 0 else 0x11
            if data_cws[cw_i] != expected:
                pad_ok = False
    else:
        pad_start_cw = data_cw

    payload_bytes = b"".join(decoded_parts)
    try:
        payload_text = payload_bytes.decode("utf-8")
    except UnicodeDecodeError:
        payload_text = payload_bytes.decode("latin1")

    return {
        "valid_structure": valid_structure,
        "valid_padding": pad_ok,
        "pad_start_cw": pad_start_cw,
        "segments": segments,
        "payload_bytes": payload_bytes,
        "payload_text": payload_text,
    }


def matrix_to_codewords(version: int, ecc: str, mask_id: int, mat: np.ndarray) -> List[int]:
    """Extract transmitted codewords CW 0..total_cw-1 from an NxN {0, 1} matrix."""
    coords = data_bit_coords(version)
    tot_cw, _, _ = total_codewords(version, ecc)
    mb_fn = MASK_FUNCS[mask_id]
    cws = []
    for cw_i in range(tot_cw):
        val = 0
        for b in range(8):
            r, c = coords[8 * cw_i + b]
            bit = int(mat[r, c]) ^ (1 if mb_fn(r, c) else 0)
            val = (val << 1) | bit
        cws.append(val)
    return cws

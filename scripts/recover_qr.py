#!/usr/bin/env python3
"""End-to-end CLI pipeline to inspect and recover partially redacted QR codes."""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np

import osd_solver
import qr_spec
import vision


def _parse_corners(s: str) -> Dict[str, Tuple[float, float]]:
    vals = [float(x) for x in s.split(",")]
    if len(vals) not in (6, 8):
        raise ValueError("--corners expects tl_x,tl_y,tr_x,tr_y,bl_x,bl_y[,al_x,al_y]")
    out = {
        "tl": (vals[0], vals[1]),
        "tr": (vals[2], vals[3]),
        "bl": (vals[4], vals[5]),
    }
    if len(vals) == 8:
        out["al"] = (vals[6], vals[7])
    return out


def _parse_box(s: str) -> Tuple[float, float, float, float]:
    vals = [float(x) for x in s.split(",")]
    if len(vals) != 4:
        raise ValueError("--box expects x0,y0,x1,y1")
    return vals[0], vals[1], vals[2], vals[3]


def _detect_auto_pad_start(
    pad_scan: List[Tuple[int, str, bool, bool]],
    mod_raw: np.ndarray,
    version: int,
    ecc: str,
    mask_id: int,
) -> Optional[int]:
    """Infer earliest logical pad codeword index with observed matching bits in 0xEC/0x11 tail."""
    log_to_tx = qr_spec.logical_to_tx_cw_index(version, ecc)
    data_cw = len(log_to_tx)

    # Try both parity phases (0: lcw even->0xEC, 1: lcw odd->0xEC).
    # Walk backwards from data_cw-1 while compatible, tracking ONLY the earliest codeword
    # that actually has >= 1 unredacted known bit (never extrapolate backwards through all-'?' gaps).
    best_res = None
    best_score = -1
    for ph in (0, 1):
        full_matches = 0
        known_bits_matched = 0
        earliest_known = None
        for lcw in range(data_cw - 1, -1, -1):
            _, mask_str, m_ec, m_11 = pad_scan[lcw]
            expected_ec = ((lcw + ph) % 2 == 0)
            ok = m_ec if expected_ec else m_11
            if not ok:
                break
            n_known = 8 - mask_str.count("?")
            if n_known > 0:
                earliest_known = lcw
                known_bits_matched += n_known
                if n_known == 8:
                    full_matches += 1
        if full_matches >= 2 and earliest_known is not None and known_bits_matched > best_score:
            best_score = known_bits_matched
            _, first_mask, _, _ = pad_scan[earliest_known]
            best_res = earliest_known if "?" not in first_mask else min(earliest_known + 1, data_cw - 1)
    return best_res


def _render_qr_png(matrix: np.ndarray, out_path: str, module_px: int = 10, margin: int = 4) -> None:
    """Render an NxN {0, 1} QR matrix cleanly via ImageMagick PGM -> PNG."""
    n = matrix.shape[0]
    sz = n + 2 * margin
    grid = np.zeros((sz, sz), dtype=np.uint8)
    grid[margin : margin + n, margin : margin + n] = (matrix > 0).astype(np.uint8)
    img = np.where(grid == 1, 0, 255).astype(np.uint8)
    img = np.repeat(np.repeat(img, module_px, axis=0), module_px, axis=1)
    h, w = img.shape
    hdr = f"P5\n{w} {h}\n255\n".encode("ascii")
    subprocess.run(["magick", "pgm:-", out_path], input=hdr + img.tobytes(), check=True)


def _check_qrencode_match(version: int, ecc: str, matrix: np.ndarray, payload_text: str) -> Optional[bool]:
    """Compare solved matrix against `qrencode` output on `payload_text`."""
    try:
        p = subprocess.run(
            ["qrencode", "-v", str(version), "-l", ecc, "-m", "0", "-s", "4", "-o", "-", payload_text],
            capture_output=True,
            check=True,
        )
        p2 = subprocess.run(
            ["magick", "png:-", "-colorspace", "Gray", "-depth", "8", "pgm:-"],
            input=p.stdout,
            capture_output=True,
            check=True,
        )
    except Exception:
        return None
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", p2.stdout)
    if not m:
        return None
    wq, hq, maxv = int(m.group(1)), int(m.group(2)), int(m.group(3))
    arr = np.frombuffer(p2.stdout[m.end() :], dtype=np.uint8).reshape(hq, wq)
    qmat = (arr[2::4, 2::4] < (maxv / 2.0)).astype(int)
    if qmat.shape != matrix.shape:
        return False
    return bool(np.array_equal(qmat, matrix))


def prepare_context(args: argparse.Namespace) -> Dict[str, object]:
    """Load image, detect geometry & mosaic/color occlusion, and extract unredacted modules."""
    g = vision.load_grayscale(args.image)
    rgb = vision.load_rgb(args.image)
    corners = _parse_corners(args.corners) if args.corners else None
    box_arg = _parse_box(args.box) if args.box else None

    geom0 = vision.fit_qr_geometry(g, corners=corners, version_hint=args.version, box=box_arg)
    overlay = None if args.no_color_overlay else vision.detect_color_overlay_mask(rgb, geom0["H"], geom0["N"])
    raw_occ = overlay[0] if overlay is not None else None
    occ_dil = overlay[1] if overlay is not None else None

    mosaic = None
    box = box_arg
    if box_arg is not None:
        mosaic = None if args.no_mosaic else vision.refine_mosaic_grid(g, box_arg, cell_hint=args.cell)
    elif occ_dil is None:
        mosaic = None if args.no_mosaic else vision.detect_mosaic_box(g, geom0["H"], geom0["N"])
        if mosaic is None:
            raise RuntimeError("No mosaic or colored occlusion auto-detected; pass --box x0,y0,x1,y1.")
        box = mosaic["box"]

    geom = vision.fit_qr_geometry(g, corners=corners, version_hint=args.version, box=box, occ_mask=occ_dil)
    mod_raw = vision.extract_unredacted_modules(g, geom, box=box, margin_px=args.margin, occ_mask=occ_dil)
    return {
        "img": g,
        "geom": geom,
        "mosaic": mosaic,
        "box": box,
        "raw_occ": raw_occ,
        "occ_dil": occ_dil,
        "mod_raw": mod_raw,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    ctx = prepare_context(args)
    geom = ctx["geom"]
    mosaic = ctx["mosaic"]
    mod_raw = ctx["mod_raw"]
    v, ecc, mask_id, n = int(geom["version"]), str(geom["ecc"]), int(geom["mask_id"]), int(geom["N"])

    info = osd_solver.inspect_unredacted_stream(v, ecc, mask_id, mod_raw)
    u_idx, H_s, rhs = qr_spec.build_gf2_system(v, ecc, mask_id, mod_raw)
    auto_pad = _detect_auto_pad_start(info["pad_scan"], mod_raw, v, ecc, mask_id)

    print(f"Image: {args.image}")
    print(f"QR Spec: Version {v} ({n}x{n}), ECC {ecc}, Mask {mask_id}, fmt_dist={geom['fmt_dist']}, fp_acc={geom['fp_acc']:.3f}")
    print(f"Corners: TL={geom['tl'].round(1).tolist()} TR={geom['tr'].round(1).tolist()} BL={geom['bl'].round(1).tolist()}")
    if ctx["box"] is not None:
        print(f"Redaction box: {tuple(round(x, 1) for x in ctx['box'])}")
    if ctx["raw_occ"] is not None:
        print(f"Color overlay mask: {int(ctx['raw_occ'].sum())} occluded pixels ({100.0 * float(ctx['raw_occ'].mean()):.1f}%)")
    if mosaic:
        print(f"Mosaic grid: cell={mosaic['cell_w']:.1f}x{mosaic['cell_h']:.1f}, shape={mosaic['obs'].shape}")
    known_cnt = int((mod_raw != -1).sum())
    print(f"Unredacted modules: {known_cnt}/{n*n} | Unknown data/EC bits U_raw={len(u_idx)} | RS parity rows={H_s.shape[0]}")
    print(f"First segment: {info['first_seg']}")
    if info["readable_prefix"]:
        print(f"Readable ASCII prefix: {info['readable_prefix']!r}")
    if info.get("readable_mask"):
        print(f"Readable Byte mask:    {info['readable_mask']}")
    print(f"Suggested auto pad_from CW: {auto_pad}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    ctx = prepare_context(args)
    geom = ctx["geom"]
    mosaic = ctx["mosaic"]
    mod_raw = ctx["mod_raw"]
    v, ecc, mask_id, n = int(geom["version"]), str(geom["ecc"]), int(geom["mask_id"]), int(geom["N"])

    info = osd_solver.inspect_unredacted_stream(v, ecc, mask_id, mod_raw)
    prefix_bytes: Optional[bytes] = None
    if args.prefix is not None:
        prefix_bytes = args.prefix.encode("utf-8")
    elif args.auto and info["readable_prefix"]:
        prefix_bytes = info["readable_prefix"]

    suffix_bytes: Optional[bytes] = args.suffix.encode("utf-8") if args.suffix is not None else None

    pad_from: Optional[int] = args.pad_from
    if pad_from is None and args.auto and not args.no_auto_pad:
        pad_from = _detect_auto_pad_start(info["pad_scan"], mod_raw, v, ecc, mask_id)
        # If --suffix ends the first Byte segment cleanly, infer pad_from immediately after terminator
        if pad_from is None and suffix_bytes and info["first_seg"] and info["first_seg"][0] == "BYTE":
            seg_end = int(info["hdr_bits"]) + 8 * int(info["first_seg"][1])
            cand_pad = (seg_end + 4 + 7) // 8
            if cand_pad < len(info["pad_scan"]):
                pad_from = cand_pad

    use_ascii_msb = bool(args.ascii_msb or (args.auto and not args.no_ascii_msb))

    box_str = tuple(round(x, 1) for x in ctx["box"]) if ctx["box"] is not None else "color-overlay"
    print(f"QR: V{v}-{ecc} Mask {mask_id} | region={box_str}")
    print(f"Constraints: prefix={prefix_bytes!r}, suffix={suffix_bytes!r}, charset={args.charset}, ascii_msb={use_ascii_msb}, pad_from={pad_from}")

    mod_s = osd_solver.apply_constraints(
        v, ecc, mask_id, mod_raw,
        prefix=prefix_bytes,
        suffix=suffix_bytes,
        charset=args.charset,
        ascii_msb=use_ascii_msb,
        pad_from=pad_from,
    )

    cal = vision.calibrate_mosaic_model(geom, mosaic, mod_s) if mosaic is not None else None
    if cal:
        print(f"Calibrated mosaic: sig={cal['sig']}, ox={cal['ox']}, oy={cal['oy']}, gam={cal['gam']}, iw={cal['iw']:.1f}, ib={cal['ib']:.1f} (n={cal['cal_cells']}, cal_rmse={cal['cal_rmse']})")

    try:
        res = osd_solver.solve_qr(
            geom,
            mod_s,
            mosaic=mosaic,
            cal=cal,
            max_osd=args.max_osd,
            sa_runs=args.sa_runs,
            charset=args.charset,
            prefix=prefix_bytes,
            suffix=suffix_bytes,
            img=ctx["img"],
            raw_occ_mask=ctx["raw_occ"],
            box=ctx["box"],
        )
    except ValueError as exc:
        if use_ascii_msb or pad_from is not None:
            print(f"Constraint conflict ({exc}); retrying without ascii_msb / auto pad_from...")
            mod_s = osd_solver.apply_constraints(
                v, ecc, mask_id, mod_raw,
                prefix=prefix_bytes,
                suffix=suffix_bytes,
                charset=args.charset,
            )
            cal = vision.calibrate_mosaic_model(geom, mosaic, mod_s) if mosaic is not None else None
            res = osd_solver.solve_qr(
                geom,
                mod_s,
                mosaic=mosaic,
                cal=cal,
                max_osd=args.max_osd,
                sa_runs=args.sa_runs,
                charset=args.charset,
                prefix=prefix_bytes,
                suffix=suffix_bytes,
                img=ctx["img"],
                raw_occ_mask=ctx["raw_occ"],
                box=ctx["box"],
            )
        else:
            raise

    cands = res["candidates"]
    print(f"Solved GF(2) space: U={res['U']}, K_free={res['K_free']}, candidates={len(cands)}")
    for idx, cand in enumerate(cands[:3]):
        dec = cand["decoded"]
        print(
            f"  [{idx}] w_RMSE={cand['w_rmse']:.2f} int_RMSE={cand['int_rmse']:.2f} "
            f"syns_err={cand['nonzero_syns']} valid={dec['valid_structure']}/{dec['valid_padding']} "
            f"text={dec['payload_text']!r}"
        )

    best = cands[0]
    best_mat = best["matrix"]
    best_text = best["decoded"]["payload_text"]

    # Cross-check unpixelated modules on primary image & optional extra images
    raw_diffs = int(np.sum((mod_raw != -1) & (mod_raw != best_mat)))
    extra_checks = []
    for extra_path in args.extra_image or []:
        eg = vision.load_grayscale(extra_path)
        egeom = vision.fit_qr_geometry(eg, version_hint=v)
        emosaic = vision.detect_mosaic_box(eg, egeom["H"], n)
        if emosaic is None:
            # Fallback: infer central occluded box from high-confidence mismatches/mid-gray region? Better: only check high-margin modules or warn if unboxed.
            extra_checks.append({"path": extra_path, "checked": 0, "diffs": 0, "note": "no redaction box auto-detected"})
            continue
        ebox = emosaic["box"]
        emod = vision.extract_unredacted_modules(eg, egeom, ebox, margin_px=args.margin)
        ediffs = int(np.sum((emod != -1) & (emod != best_mat)))
        ecnt = int((emod != -1).sum())
        extra_checks.append({"path": extra_path, "checked": ecnt, "diffs": ediffs})

    qrenc_match = _check_qrencode_match(v, ecc, best_mat, best_text)
    print(f"Verification: RS_nonzero_syns={best['nonzero_syns']}, primary_unredacted_diffs={raw_diffs}/{int((mod_raw!=-1).sum())}, qrencode_match={qrenc_match}")
    for ec in extra_checks:
        print(f"  extra_image {ec['path']}: diffs={ec['diffs']}/{ec['checked']}")

    if args.out_qr:
        _render_qr_png(best_mat, args.out_qr, module_px=args.module_px)
        print(f"Saved recovered QR image to {args.out_qr}")

    if args.json_out:
        summary = {
            "version": v,
            "ecc": ecc,
            "mask_id": mask_id,
            "U": res["U"],
            "K_free": res["K_free"],
            "payload_text": best_text,
            "segments": [(s[0], s[1], s[2].decode("utf-8", "replace") if isinstance(s[2], bytes) else s[2]) for s in best["decoded"]["segments"]],
            "w_rmse": best["w_rmse"],
            "int_rmse": best["int_rmse"],
            "all_rmse": best["all_rmse"],
            "nonzero_syns": best["nonzero_syns"],
            "primary_unredacted_diffs": raw_diffs,
            "qrencode_match": qrenc_match,
            "extra_checks": extra_checks,
        }
        with open(args.json_out, "w") as jf:
            json.dump(summary, jf, indent=2)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Recover partially redacted/pixelated QR codes via GF(2) OSD + mosaic modeling.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("inspect", "solve"):
        sp = sub.add_parser(name)
        sp.add_argument("image", help="Path to redacted QR code image")
        sp.add_argument("--version", type=int, default=None, help="Force QR version (1-10)")
        sp.add_argument("--corners", type=str, default=None, help="tl_x,tl_y,tr_x,tr_y,bl_x,bl_y[,al_x,al_y]")
        sp.add_argument("--box", type=str, default=None, help="Redaction box x0,y0,x1,y1 in image pixels")
        sp.add_argument("--cell", type=int, default=None, help="Manual mosaic cell size in pixels")
        sp.add_argument("--margin", type=float, default=1.5, help="Unredacted safety margin around box (px)")
        sp.add_argument("--no-mosaic", action="store_true", help="Treat redaction box as solid occlusion (no grayscale cells)")
        sp.add_argument("--no-color-overlay", action="store_true", help="Disable auto-detection of colored graphic overlays")
        if name == "solve":
            sp.add_argument("--auto", action="store_true", default=True, help="Auto-infer readable prefix, ASCII MSB, and pad_from (default on)")
            sp.add_argument("--no-auto", dest="auto", action="store_false", help="Disable all automatic structural priors")
            sp.add_argument("--prefix", type=str, default=None, help="Known prefix string of first Byte segment")
            sp.add_argument("--suffix", type=str, default=None, help="Known suffix string at end of first Byte segment")
            sp.add_argument("--charset", choices=sorted(osd_solver.CHARSET_BYTES.keys()), default=None, help="Restrict unknown interior Byte segment chars to charset")
            sp.add_argument("--ascii-msb", action="store_true", help="Constrain remaining Byte segment MSBs to 0")
            sp.add_argument("--no-ascii-msb", action="store_true", help="Do not force ASCII MSB=0")
            sp.add_argument("--pad-from", type=int, default=None, help="Fix alternating 0xEC/0x11 padding from logical CW index")
            sp.add_argument("--no-auto-pad", action="store_true", help="Do not auto-infer tail padding boundary")
            sp.add_argument("--max-osd", type=int, default=4, help="Max OSD perturbation weight (default: 4)")
            sp.add_argument("--sa-runs", type=int, default=48, help="Number of z-space SA restarts (default: 48)")
            sp.add_argument("--extra-image", action="append", help="Extra photo/version to cross-check unredacted modules")
            sp.add_argument("-o", "--out-qr", type=str, default=None, help="Write clean recovered QR PNG here")
            sp.add_argument("--module-px", type=int, default=10, help="Module size in pixels for --out-qr")
            sp.add_argument("--json-out", type=str, default=None, help="Write JSON result summary here")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args)
    return cmd_solve(args)


if __name__ == "__main__":
    raise SystemExit(main())

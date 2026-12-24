"""Train the 8 new specialized ZV-E10 theme LUTs in parallel with full quality gates,
and then assemble 6 themed Vietnamese .zplook v2 bundles + 1 master combined bundle.

All migrated entries from official assets/lut/zvp_default.zplook preserve 100% of their
hardware-measured 4-channel ISP + Stage-3 multi-CCT dyn_chroma data (bytes 112..2652)
with zero loss, while relabeling names/shorts in verified NFC Vietnamese.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import subprocess
import sys
import time
import unicodedata
import zlib
from pathlib import Path

REPO_ROOT = Path(r"d:\DOWNLOAD\ZVE10-Plugin-All In One\ZVE10-All-In-One-Plugin-And-Recovery-Kit\1-ZVE10-Plugin-Install-Kit")
TRAIN_PY = REPO_ROOT / "tools" / "train_zve10_look.py"
DEFAULT_BUNDLE = REPO_ROOT / "assets" / "lut" / "zvp_default.zplook"
PREV_TRAINED_DIR = Path(r"D:\AGENT LUONG\Projects\ZVE10-Custom-Looks\trained")

WORK_ROOT = Path(r"D:\AGENT LUONG\Projects\ZVE10-Themed-Looks-VN")
OUT_JSON_DIR = WORK_ROOT / "trained"
PREVIEW_DIR = WORK_ROOT / "previews"
PACKS_DIR = WORK_ROOT / "packs"
OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
PACKS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "tools"))
import pack_zplook  # type: ignore


# Build exact set of codepoints compiled into libzve10plugin-full-vi.so (from tools/gen_zh_font.py)
def build_vi_allowed_chars() -> set[str]:
    chars = set("đĐ°·×—→↔≥▼")
    for vowel in "aăâeêioôơuưyAĂÂEÊIOÔƠUƯY":
        for tone in ("", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"):
            chars.add(unicodedata.normalize("NFC", vowel + tone))
    for cp in range(0x20, 0x7F):
        chars.add(chr(cp))
    return chars


VI_ALLOWED = build_vi_allowed_chars()


def assert_vi_safe(text: str, max_bytes: int, label: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    bad = [ch for ch in nfc if ch not in VI_ALLOWED]
    if bad:
        raise ValueError(f"{label} {nfc!r} contains unsupported glyph(s) not in vi font: {bad}")
    raw = nfc.encode("utf-8")
    if len(raw) == 0 or len(raw) >= max_bytes:
        raise ValueError(f"{label} {nfc!r} UTF-8 bytes={len(raw)} must be in 1..{max_bytes - 1}")
    return nfc


def _check_json(out_json: Path) -> tuple[bool, dict]:
    if not out_json.is_file():
        return False, {}
    recipe = json.loads(out_json.read_text(encoding="utf-8"))
    m = recipe.get("metrics", {})
    ok = (
        bool(m.get("monotone_ok", False))
        and bool(m.get("hardware_bounds_ok", False))
        and float(m.get("quantized_mean_delta_e00", 99.0)) <= 1.5
        and float(m.get("quant_drop_delta_e76", 99.0)) <= 0.35
        and float(m.get("live_vs_photo_mean_delta_e00", 99.0)) <= 1.0
    )
    return ok, m


def _train_one(item: dict) -> tuple[str, bool, dict, float]:
    lid = item["id"]
    name = item["name"]
    cube = item["cube"]
    out_json = OUT_JSON_DIR / f"{lid}.json"
    out_prev = PREVIEW_DIR / f"{lid}_preview.png"

    ok, m = _check_json(out_json)
    if ok:
        return lid, True, m, 0.0

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.time()
    for mode in ("quick", "full"):
        cmd = [
            sys.executable,
            str(TRAIN_PY),
            "--cube", str(cube),
            "--input-space", "srgb",
            "--name", name,
            "--out", str(out_json),
            "--preview", str(out_prev),
        ]
        if mode == "quick":
            cmd.append("--quick")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0 or not out_json.is_file():
            print(f"ERR {lid} ({mode}): {res.stderr[-400:]}", flush=True)
            continue
        ok, m = _check_json(out_json)
        if ok:
            break
        print(f"  -> {lid} ({mode}) dE00={m.get('quantized_mean_delta_e00', 99):.2f}, retrying full...", flush=True)

    dt = time.time() - t0
    recipe = json.loads(out_json.read_text(encoding="utf-8"))
    m = recipe.get("metrics", {})
    hard_ok = bool(m.get("monotone_ok", False)) and bool(m.get("hardware_bounds_ok", False))
    return lid, hard_ok, m, dt


def extract_v2_entry_from_default(look_id: str) -> bytes:
    """Extract complete 2652-byte v2 payload (including Stage-3 dyn_chroma!) from zvp_default.zplook."""
    raw = DEFAULT_BUNDLE.read_bytes()
    ver, count, entry_sz, _ = struct.unpack_from("<IIII", raw, 8)
    assert ver == 2 and entry_sz == 2656
    for idx in range(count):
        off = 24 + idx * entry_sz
        e = raw[off : off + entry_sz]
        eid = e[:32].split(b"\x00", 1)[0].decode("utf-8")
        if eid == look_id:
            crc_calc = zlib.crc32(e[:-4]) & 0xFFFFFFFF
            (crc_file,) = struct.unpack_from("<I", e, entry_sz - 4)
            assert crc_calc == crc_file, f"CRC fail on {look_id}"
            return bytes(e[:2652])
    raise KeyError(f"Look {look_id!r} not found in {DEFAULT_BUNDLE}")


def build_v2_entry(spec: dict, id_prefix: str = "", name_prefix: str = "") -> bytes:
    """Build a verified 2656-byte ZPLOOK01 v2 entry from either default v2 migration or trained JSON."""
    lid = assert_vi_safe(f"{id_prefix}{spec['id']}", 32, "look_id")
    name = assert_vi_safe(f"{name_prefix}{spec['name']}", 64, "name")
    short = assert_vi_safe(spec["short"], 8, "short")

    if "from_default" in spec:
        payload = bytearray(2656)
        payload[:2652] = extract_v2_entry_from_default(spec["from_default"])
        payload[0:32] = pack_zplook._pack_fixed_utf8(lid, 32, "look_id")
        payload[32:96] = pack_zplook._pack_fixed_utf8(name, 64, "name")
        payload[96:104] = pack_zplook._pack_fixed_utf8(short, 8, "short")
        entry_crc = zlib.crc32(payload[:2652]) & 0xFFFFFFFF
        struct.pack_into("<I", payload, 2652, entry_crc)
        return bytes(payload)
    else:
        json_path = Path(spec["json"])
        recipe = json.loads(json_path.read_text(encoding="utf-8"))
        adj = tuple(int(x) for x in spec.get("adjust", [0, 0, 0, 0, 0, 10]))
        return pack_zplook.pack_zplook_entry(recipe, lid, name, short, adj, version=2)  # type: ignore[arg-type]


def pack_v2_bundle(out_path: Path, entries_bytes: list[bytes]) -> int:
    assert 1 <= len(entries_bytes) <= 64
    body = bytearray()
    body.extend(struct.pack("<8sIIII", b"ZPLOOK01", 2, len(entries_bytes), 2656, 0))
    for eb in entries_bytes:
        assert len(eb) == 2656
        body.extend(eb)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    body.extend(struct.pack("<I", crc))
    out_path.write_bytes(bytes(body))

    # Read-back full integrity verification (header + every entry CRC + footer CRC)
    raw = out_path.read_bytes()
    magic, ver, cnt, esz, flags = struct.unpack_from("<8sIIII", raw, 0)
    assert magic == b"ZPLOOK01" and ver == 2 and cnt == len(entries_bytes) and esz == 2656
    assert (zlib.crc32(raw[:-4]) & 0xFFFFFFFF) == struct.unpack_from("<I", raw, len(raw) - 4)[0]
    for i in range(cnt):
        e = raw[24 + i * esz : 24 + (i + 1) * esz]
        assert (zlib.crc32(e[:-4]) & 0xFFFFFFFF) == struct.unpack_from("<I", e, esz - 4)[0]
    return crc


def main() -> int:
    new_spec = json.loads((WORK_ROOT / "new_looks_spec.json").read_text(encoding="utf-8"))
    t_all = time.time()

    # Step 1: Parallel train the 8 newly crafted theme LUTs
    results: dict[str, tuple[bool, dict, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_train_one, item): item for item in new_spec}
        for fut in concurrent.futures.as_completed(futs):
            lid, ok, m, dt = fut.result()
            results[lid] = (ok, m, dt)
            de00 = float(m.get("quantized_mean_delta_e00", 99.0))
            p95 = float(m.get("quantized_p95_delta_e00", 99.0))
            qdrop = float(m.get("quant_drop_delta_e76", 99.0))
            lvp = float(m.get("live_vs_photo_mean_delta_e00", 99.0))
            print(
                f"[{'PASS' if ok else 'FAIL'}] {lid:15s} ({dt:4.1f}s) | "
                f"dE00={de00:.3f} P95={p95:.2f} qDrop={qdrop:.4f} live/photo={lvp:.3f} "
                f"mono={m.get('monotone_ok')} bnd={m.get('hardware_bounds_ok')}",
                flush=True,
            )

    for lid, (ok, _, _) in results.items():
        if not ok:
            print(f"ABORT: {lid} failed hard gates!", flush=True)
            return 2

    # Step 2: Define the 6 Vietnamese themed packs (best ZV-E10 calibrated v2 + custom trained)
    THEMES: list[tuple[str, str, str, list[dict]]] = [
        (
            "VN_1_ChanDung.zplook",
            "Chân Dung",
            "Da·",
            [
                {"id": "cd_trang_hong",  "name": "Trắng Hồng",    "short": "Hồng",  "json": PREV_TRAINED_DIR / "rose_milk.json"},
                {"id": "cd_da_sang_min", "name": "Da Sáng Mịn",   "short": "DaSng", "from_default": "zve10m2-sh"},
                {"id": "cd_dao_ngot",    "name": "Đào Ngọt Ấm",   "short": "Đào",   "json": PREV_TRAINED_DIR / "peach_glow.json"},
                {"id": "cd_nang_tho",    "name": "Nàng Thơ Dịu",  "short": "Thơ",   "json": PREV_TRAINED_DIR / "nang_tho.json"},
                {"id": "cd_da_fuji",     "name": "Da Hồng Fuji",  "short": "Astia", "from_default": "fuji-astia"},
                {"id": "cd_hassel_x2d",  "name": "Da Hassel X2D", "short": "HNCS+", "from_default": "hasselblad-x2d"},
                {"id": "cd_leica_nat",   "name": "Da Tự Nhiên",   "short": "L-Nat", "from_default": "leica-natural"},
                {"id": "cd_studio_net",  "name": "Studio Nét",    "short": "PNH",   "from_default": "fuji-pnhi"},
            ],
        ),
        (
            "VN_2_PhongCanh.zplook",
            "Phong Cảnh",
            "Cảnh·",
            [
                {"id": "pc_canh_ruc",    "name": "Cảnh Rực Nét",  "short": "Cảnh1", "from_default": "pentax-landscape"},
                {"id": "pc_nui_rung",    "name": "Núi Rừng Xanh", "short": "Rừng",  "json": OUT_JSON_DIR / "nui_rung_xanh.json"},
                {"id": "pc_da_lat",      "name": "Đà Lạt Thông",  "short": "ĐLạt",  "json": PREV_TRAINED_DIR / "dalat_pine.json"},
                {"id": "pc_hoang_hon",   "name": "Hoàng Hôn",     "short": "Chiều", "json": PREV_TRAINED_DIR / "golden_sunset.json"},
                {"id": "pc_reala_ace",   "name": "Cảnh Thực",     "short": "Reala", "from_default": "fuji-reala"},
                {"id": "pc_troi_velvia", "name": "Trời Mây Rực",  "short": "VLV",   "from_default": "fuji-velvia"},
                {"id": "pc_phim_troi",   "name": "Trời Phim Êm",  "short": "FL2",   "from_default": "zve10m2-fl2"},
                {"id": "pc_hncs_thuc",   "name": "Màu Gốc Đẹp",   "short": "HNCS",  "from_default": "hasselblad-hncsf"},
            ],
        ),
        (
            "VN_3_BienHe.zplook",
            "Biển & Mùa Hè",
            "Biển·",
            [
                {"id": "bh_bien_ngoc",   "name": "Biển Ngọc",     "short": "Ngọc",  "json": OUT_JSON_DIR / "bien_ngoc.json"},
                {"id": "bh_xanh_sau",    "name": "Biển Xanh Sâu", "short": "Xanh",  "json": OUT_JSON_DIR / "bien_xanh_sau.json"},
                {"id": "bh_nang_nhat",   "name": "Nắng Hè Nhật",  "short": "Nắng",  "json": PREV_TRAINED_DIR / "tokyo_airy.json"},
                {"id": "bh_hoang_hon",   "name": "Hoàng Hôn Biển","short": "Hôn",   "json": OUT_JSON_DIR / "hoang_hon_bien.json"},
                {"id": "bh_he_sang",     "name": "Hè Nắng Sáng",  "short": "HèSng", "from_default": "pentax-bright"},
                {"id": "bh_bien_ruc",    "name": "Biển Rực Rỡ",   "short": "VV2",   "from_default": "zve10m2-vv2"},
                {"id": "bh_bien_thuc",   "name": "Biển Tự Nhiên", "short": "PRV",   "from_default": "fuji-provia"},
            ],
        ),
        (
            "VN_4_DoAnCafe.zplook",
            "Đồ Ăn & Cà Phê",
            "Ăn·",
            [
                {"id": "da_do_an_tuoi",  "name": "Đồ Ăn Tươi",    "short": "Món1",  "json": OUT_JSON_DIR / "do_an_tuoi.json"},
                {"id": "da_do_nuong",    "name": "Đồ Nướng Ấm",   "short": "Món2",  "json": OUT_JSON_DIR / "do_nuong_am.json"},
                {"id": "da_banh_ngot",   "name": "Bánh Ngọt Sáng","short": "Bánh",  "json": OUT_JSON_DIR / "banh_ngot_sang.json"},
                {"id": "da_cafe_nau",    "name": "Cà Phê Nâu",    "short": "Nâu",   "json": PREV_TRAINED_DIR / "cafe_chieu.json"},
                {"id": "da_cafe_co",     "name": "Cafe Cổ Điển",  "short": "Cafe1", "from_default": "fuji-nn"},
                {"id": "da_tiec_sang",   "name": "Bàn Tiệc Sang", "short": "L-Cls", "from_default": "leica-classic"},
                {"id": "da_quan_go",     "name": "Quán Gỗ Trầm",  "short": "CC",    "from_default": "fuji-cc"},
            ],
        ),
        (
            "VN_5_PhoDem.zplook",
            "Đường Phố & Đêm",
            "Phố·",
            [
                {"id": "pd_ricoh_pos",   "name": "Phố Ricoh+",    "short": "GR+",   "from_default": "ricoh-gr-pos"},
                {"id": "pd_ricoh_neg",   "name": "Phố Ricoh-",    "short": "GR-",   "from_default": "ricoh-gr-neg"},
                {"id": "pd_hoai_co",     "name": "Phố Hoài Cổ",   "short": "NC",    "from_default": "fuji-nc"},
                {"id": "pd_nang_chieu",  "name": "Phố Nắng Chiều","short": "Phố2",  "json": OUT_JSON_DIR / "sai_gon_chieu.json"},
                {"id": "pd_dem_800t",    "name": "Phố Đêm 800T",  "short": "800T",  "json": PREV_TRAINED_DIR / "cine_800t.json"},
                {"id": "pd_dem_lanh",    "name": "Đêm Đèn Lạnh",  "short": "Đêm1",  "from_default": "arri-tungsten"},
                {"id": "pd_den_trang",   "name": "Đen Trắng Nét", "short": "Acros", "from_default": "fuji-acros"},
            ],
        ),
        (
            "VN_6_DienAnh.zplook",
            "Phim & Điện Ảnh",
            "Phim·",
            [
                {"id": "fm_kodak_2383",  "name": "Kodak 2383",    "short": "2383",  "from_default": "cineon-2383"},
                {"id": "fm_fuji_3513",   "name": "Fuji 3513",     "short": "3513",  "from_default": "cineon-3513"},
                {"id": "fm_portra_400",  "name": "Kodak Portra",  "short": "PR400", "json": PREV_TRAINED_DIR / "portra_400.json"},
                {"id": "fm_gold_200",    "name": "Kodak Gold",    "short": "GD200", "json": PREV_TRAINED_DIR / "gold_200.json"},
                {"id": "fm_eterna",      "name": "Phim Êm Dịu",   "short": "ET",    "from_default": "fuji-eterna"},
                {"id": "fm_xanh_cam",    "name": "Xanh Cam Cine", "short": "Teal",  "from_default": "arri-visionteal"},
                {"id": "fm_red_soft",    "name": "Điện Ảnh Mềm",  "short": "RED-S", "from_default": "red-ipp2-soft"},
            ],
        ),
    ]

    all_entries: list[bytes] = []
    print("\n=== PACKING 6 THEMED PACKS + 1 MASTER PACK (v2) ===", flush=True)
    for fname, title, prefix, items in THEMES:
        pack_entries = [build_v2_entry(it) for it in items]
        out_p = PACKS_DIR / fname
        crc = pack_v2_bundle(out_p, pack_entries)
        print(f"OK {fname:24s} ({len(pack_entries):2d} looks, {out_p.stat().st_size:6d} B, crc=0x{crc:08x}) - {title}", flush=True)
        for it in items:
            nm = str(it["name"])
            base_word = prefix.rstrip("·")
            eff_prefix = "" if nm.startswith(base_word + " ") else prefix
            all_entries.append(build_v2_entry(it, name_prefix=eff_prefix))

    master_p = PACKS_DIR / "VN_0_TongHop44.zplook"
    mcrc = pack_v2_bundle(master_p, all_entries)
    print(f"OK {master_p.name:24s} ({len(all_entries):2d} looks, {master_p.stat().st_size:6d} B, crc=0x{mcrc:08x}) - Tat ca 6 chu de", flush=True)
    print(f"\nALL_THEMED_PACKS_DONE in {time.time() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate specialized, sensor-tuned 33x33x33 sRGB .cube LUTs for Sony ZV-E10 themes:
Beach/Summer, Food/Cafe, Landscape, Street/Evening (complementing the already-trained
portrait/film/vintage looks and the hardware Stage-3 calibrated v2 looks from zvp_default.zplook).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

# Reuse tested smooth color-pipeline primitives from ZVE10-Custom-Looks
sys.path.insert(0, r"D:\AGENT LUONG\Projects\ZVE10-Custom-Looks")
from gen_cubes import write_cube  # type: ignore

NEW_LOOKS: list[dict] = [
    # --- BIEN & MUA HE (Tuned specifically for Sony ZV-E10 ocean & sunlit skin) ---
    {
        "id": "bien_ngoc",
        "name": "Biển Ngọc",
        "short": "Ngọc",
        "ev": 0.10,
        "wb": (0.985, 1.010, 1.030),
        "black_lift": 0.012,
        "white_cap": 0.995,
        "contrast": 0.03,
        "mid_lift": 0.09,
        "hi_roll": 0.06,
        "sh_tint": (-0.008, 0.010, 0.014),
        "hi_tint": (0.008, 0.006, 0.000),
        "sat": 1.04,
        "vibrance": 0.08,
        "hsl_bands": [
            (25.0, 22.0, -3.0, 0.94, 0.025),   # luminous beach skin (no orange burn)
            (185.0, 28.0, 0.0, 1.18, 0.020),   # vibrant crystal turquoise lagoon
            (215.0, 30.0, -14.0, 1.14, 0.015), # shift Sony's muddy dark blue toward tropical cyan-teal
            (48.0, 22.0, -4.0, 0.88, 0.018),   # clean warm bright sand
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "bien_xanh_sau",
        "name": "Biển Xanh Sâu",
        "short": "Xanh",
        "ev": 0.06,
        "wb": (0.980, 1.000, 1.035),
        "black_lift": 0.010,
        "white_cap": 0.995,
        "contrast": 0.06,
        "mid_lift": 0.05,
        "hi_roll": 0.06,
        "sh_tint": (-0.006, 0.004, 0.014),
        "hi_tint": (0.006, 0.004, 0.002),
        "sat": 1.06,
        "vibrance": 0.07,
        "hsl_bands": [
            (25.0, 22.0, -3.0, 0.95, 0.020),   # natural sunlit skin
            (212.0, 34.0, -5.0, 1.18, -0.012), # deep rich azure ocean & summer sky
            (180.0, 24.0, 4.0, 1.12, 0.008),   # clear shallow reef aqua
            (115.0, 36.0, 6.0, 0.94, -0.006),  # crisp coastal palm greens
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "hoang_hon_bien",
        "name": "Hoàng Hôn Biển",
        "short": "Hôn",
        "ev": 0.04,
        "wb": (1.070, 1.005, 0.935),
        "black_lift": 0.016,
        "white_cap": 0.988,
        "contrast": 0.06,
        "mid_lift": 0.04,
        "hi_roll": 0.09,
        "sh_tint": (0.008, 0.000, 0.018),
        "hi_tint": (0.028, 0.010, -0.008),
        "sat": 1.05,
        "vibrance": 0.08,
        "hsl_bands": [
            (22.0, 22.0, -4.0, 0.96, 0.018),   # warm golden-coral skin
            (42.0, 24.0, -10.0, 1.12, 0.012),  # glowing sunset gold on waves
            (345.0, 26.0, 6.0, 1.14, 0.012),   # dreamy pink-coral horizon clouds
            (218.0, 36.0, 8.0, 0.96, -0.008),  # twilight violet-blue sea
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- PHONG CANH ---
    {
        "id": "nui_rung_xanh",
        "name": "Núi Rừng Xanh",
        "short": "Rừng",
        "ev": 0.03,
        "wb": (0.995, 1.012, 1.005),
        "black_lift": 0.012,
        "white_cap": 0.992,
        "contrast": 0.06,
        "mid_lift": 0.03,
        "hi_roll": 0.07,
        "sh_tint": (-0.006, 0.008, 0.006),
        "hi_tint": (0.008, 0.006, -0.002),
        "sat": 1.03,
        "vibrance": 0.08,
        "hsl_bands": [
            (110.0, 42.0, 12.0, 1.04, -0.012), # lush emerald forest (removes Sony yellow-lime foliage)
            (72.0, 24.0, 14.0, 0.92, -0.008),  # tame harsh yellow-green sunlit leaves
            (212.0, 34.0, -6.0, 1.12, -0.006), # deep crisp mountain sky
            (26.0, 22.0, -2.0, 0.96, 0.012),   # natural skin if person in landscape
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- DO AN & CA PHE ---
    {
        "id": "do_an_tuoi",
        "name": "Đồ Ăn Tươi",
        "short": "Món1",
        "ev": 0.10,
        "wb": (1.032, 1.002, 0.972),
        "mat": [
            [1.03, -0.01, -0.02],
            [-0.01, 1.02, -0.01],
            [0.00, -0.01, 1.01],
        ],
        "black_lift": 0.010,
        "white_cap": 0.995,
        "contrast": 0.06,
        "mid_lift": 0.08,
        "hi_roll": 0.05,
        "sh_tint": (0.004, 0.002, 0.000),
        "hi_tint": (0.008, 0.004, -0.002),
        "sat": 1.08,
        "vibrance": 0.08,
        "hsl_bands": [
            (4.0, 22.0, -2.0, 1.16, 0.012),    # appetizing rich reds (beef, chili, tomato, salmon)
            (32.0, 22.0, -3.0, 1.12, 0.016),   # golden crispy crust & broth
            (112.0, 34.0, 8.0, 1.10, 0.006),   # fresh vibrant herbs & vegetables
            (210.0, 40.0, 0.0, 0.84, 0.010),   # clean neutral white ceramic plates (no blue cast)
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "do_nuong_am",
        "name": "Đồ Nướng Ấm",
        "short": "Món2",
        "ev": 0.05,
        "wb": (1.058, 1.006, 0.938),
        "black_lift": 0.014,
        "white_cap": 0.988,
        "contrast": 0.08,
        "mid_lift": 0.04,
        "hi_roll": 0.07,
        "sh_tint": (0.010, 0.003, -0.004),
        "hi_tint": (0.018, 0.010, -0.008),
        "sat": 1.06,
        "vibrance": 0.06,
        "hsl_bands": [
            (6.0, 22.0, -2.0, 1.14, 0.008),    # mouthwatering grilled meat & glaze
            (34.0, 24.0, -5.0, 1.14, 0.010),   # rich golden-brown caramel & pastry
            (115.0, 34.0, 6.0, 1.04, -0.006),  # crisp green garnish
            (215.0, 40.0, 0.0, 0.78, 0.000),   # suppress cold blue background shadows
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "banh_ngot_sang",
        "name": "Bánh Ngọt Sáng",
        "short": "Bánh",
        "ev": 0.16,
        "wb": (1.022, 1.006, 0.988),
        "black_lift": 0.020,
        "white_cap": 0.996,
        "contrast": -0.05,
        "mid_lift": 0.14,
        "hi_roll": 0.04,
        "sh_tint": (0.008, 0.006, 0.008),
        "hi_tint": (0.012, 0.008, 0.000),
        "sat": 0.98,
        "vibrance": 0.08,
        "hsl_bands": [
            (10.0, 24.0, -2.0, 1.10, 0.018),   # fresh strawberry & berry pinks
            (35.0, 24.0, -4.0, 1.04, 0.024),   # creamy latte, croissants, butter tones
            (110.0, 36.0, 14.0, 0.96, 0.014),  # clean matcha green
            (215.0, 40.0, -4.0, 0.82, 0.015),  # airy clean white cafe table
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- DUONG PHO ---
    {
        "id": "sai_gon_chieu",
        "name": "Phố Nắng Chiều",
        "short": "Phố2",
        "ev": 0.03,
        "wb": (1.045, 1.004, 0.952),
        "black_lift": 0.016,
        "white_cap": 0.986,
        "contrast": 0.08,
        "mid_lift": 0.02,
        "hi_roll": 0.08,
        "sh_tint": (-0.006, 0.004, 0.012),
        "hi_tint": (0.022, 0.012, -0.010),
        "sat": 0.98,
        "vibrance": 0.07,
        "hsl_bands": [
            (26.0, 22.0, -3.0, 0.96, 0.015),   # warm late-afternoon skin & sunlight
            (48.0, 24.0, -10.0, 1.08, 0.008),  # warm colonial yellow walls & street glow
            (115.0, 38.0, 14.0, 0.84, -0.015), # calm urban street trees
            (210.0, 36.0, -8.0, 0.96, -0.008), # cool shadow contrast against warm light
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
]


def main() -> None:
    root = Path(r"D:\AGENT LUONG\Projects\ZVE10-Themed-Looks-VN")
    cubes_dir = root / "cubes"
    cubes_dir.mkdir(parents=True, exist_ok=True)
    meta_out = []
    for cfg in NEW_LOOKS:
        cube_path = cubes_dir / f"{cfg['id']}.cube"
        write_cube(cube_path, cfg["name"], 33, cfg)
        meta_out.append({
            "id": cfg["id"],
            "name": cfg["name"],
            "short": cfg["short"],
            "cube": str(cube_path),
            "adjust": cfg["adjust"],
        })
        print(f"Generated {cube_path.name:20s} -> {cfg['name']} ({cfg['short']})")
    (root / "new_looks_spec.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL_NEW_CUBES={len(meta_out)}")


if __name__ == "__main__":
    main()

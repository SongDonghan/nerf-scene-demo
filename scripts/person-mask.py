"""前景 mask：把 person2 这类「人站房间里」的照片抠成白底轮廓图。

用 rembg 的人像模型（u2net_human_seg），在 .venv-cv 里跑，产物落 <data>/masks/NNNN.png：
  - 单通道 L 图，255 = 人，0 = 背景
  - 同时写 masks/_sheets/preview.jpg（前 12 张叠在原图上），肉眼确认抠得干净

为什么不自带阈值抠图：ff-init.py 里的 bg_cutout 假设背景是单色（商品图），教室里桌椅、
窗户全在背景里，阈值法会把人连同背景一起留下。

用法：
  .venv-cv/Scripts/python.exe scripts/person-mask.py --data data/ns/person2 --limit 8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="数据集目录（含 images/）")
    ap.add_argument("--out", default=None, help="mask 输出目录，默认 <data>/masks")
    ap.add_argument("--model", default="u2net_human_seg", help="rembg 模型名")
    ap.add_argument("--size", type=int, default=0, help="推理前缩到长边多少（0=原图）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（0=全部）")
    ap.add_argument("--alpha-matting", action="store_true", help="开 alpha matting（慢、边缘更准）")
    ap.add_argument("--sheet", type=int, default=12, help="预览拼图张数")
    args = ap.parse_args()

    from rembg import new_session, remove

    data = Path(args.data)
    images = sorted((data / "images").glob("*.jpg")) + sorted((data / "images").glob("*.png"))
    if not images:
        raise SystemExit(f"没找到图片：{data / 'images'}")
    if args.limit:
        images = images[: args.limit]
    out = Path(args.out) if args.out else data / "masks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "_sheets").mkdir(exist_ok=True)

    session = new_session(args.model)
    rows: list[dict] = []
    thumbs: list[Image.Image] = []

    for i, path in enumerate(images, 1):
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        work = img
        if args.size and max(w0, h0) > args.size:
            s = args.size / max(w0, h0)
            work = img.resize((int(w0 * s), int(h0 * s)), Image.LANCZOS)
        cut = remove(
            work,
            session=session,
            alpha_matting=args.alpha_matting,
            post_process_mask=True,
        )
        alpha = cut.split()[-1]
        if work is not img:
            alpha = alpha.resize((w0, h0), Image.LANCZOS)
        arr = np.asarray(alpha)
        # 二值化：rembg 的软边对 IoU 没好处，拟合时只要轮廓
        mask = (arr > 127).astype(np.uint8) * 255
        m = Image.fromarray(mask, mode="L")
        m.save(out / (path.stem + ".png"))
        frac = float(mask.mean() / 255.0)
        rows.append({"file": path.name, "mask": path.stem + ".png", "fg_ratio": round(frac, 4)})
        if len(thumbs) < args.sheet:
            overlay = np.asarray(img).copy()
            edge = np.asarray(m.filter(ImageFilter.FIND_EDGES)) > 0
            overlay[edge] = (0, 220, 140)
            thumbs.append(Image.fromarray(overlay).resize((216, 384)))
        print(f"[{i}/{len(images)}] {path.name} fg={frac:.3f}", flush=True)

    if thumbs:
        cols = 6
        rws = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 216, rws * 384), (12, 14, 20))
        for k, t in enumerate(thumbs):
            sheet.paste(t, ((k % cols) * 216, (k // cols) * 384))
        sheet.save(out / "_sheets" / "preview.jpg", quality=88)

    (out / "index.json").write_text(
        json.dumps({"model": args.model, "count": len(rows), "items": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"done: {len(rows)} masks -> {out}")


if __name__ == "__main__":
    main()

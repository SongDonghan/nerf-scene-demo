#!/usr/bin/env python
"""Convert a COLMAP scene (images/ + sparse/0) into a nerfstudio dataset.

Produces <out>/images (copied), <out>/transforms.json and <out>/sparse_pc.ply,
so splatfacto, mininerf and Brush can all consume the same folder.
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nerfstudio.process_data import colmap_utils  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir containing images/")
    ap.add_argument("--model", default="", help="COLMAP model dir (default <src>/sparse/0)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = Path(args.src)
    model = Path(args.model) if args.model else src / "sparse" / "0"
    out = Path(args.out)
    if not (model / "images.bin").exists():
        print(f"[err] no images.bin under {model}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    dst_images = out / "images"
    if not dst_images.exists():
        shutil.copytree(src / "images", dst_images)
    n = colmap_utils.colmap_to_json(recon_dir=model, output_dir=out)
    fix_image_size(out / "transforms.json", dst_images)
    print(f"[ok] {out}: {n} registered images")
    return 0


def fix_image_size(transforms: Path, images: Path) -> None:
    """COLMAP 相机内参按原图记录，但镜像站里的图有时已经被缩过一半。

    nerfstudio 会拿 w/h 去断言加载到的图，尺寸不符直接 AssertionError
    （实测报 "The size of image (779, 519) loaded does not match the camera
    parameters ((1559, 1039))"），所以这里按真实图尺寸等比缩放内参。
    """
    from PIL import Image

    data = json.loads(transforms.read_text(encoding="utf-8"))

    def resolve(fr) -> Path:
        f = fr["file_path"].replace("\\", "/")
        p = images / f
        return p if p.exists() else images / Path(f).name

    # COLMAP 里注册了图，但镜像站的 images/ 可能少几张（nvs-bench 的 bonsai
    # 少 17 张）——这些帧必须删掉，否则 datamanager 加载时直接 FileNotFoundError。
    keep, dropped = [], []
    for fr in data.get("frames", []):
        (keep if resolve(fr).exists() else dropped).append(fr)
    if dropped:
        data["frames"] = keep
        print(f"[fix] 丢弃 {len(dropped)} 帧（图片缺失）")

    cw, ch = data.get("w"), data.get("h")
    if not cw or not ch:
        transforms.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    sx = sy = None
    for fr in data["frames"]:
        p = resolve(fr)
        w, h = Image.open(p).size
        if (w, h) != (cw, ch):
            sx, sy = w / cw, h / ch
        break
    if sx is None:
        transforms.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    for key, k in (("fl_x", sx), ("fl_y", sy), ("cx", sx), ("cy", sy)):
        if key in data:
            data[key] = float(data[key]) * k
    data["w"], data["h"] = int(round(cw * sx)), int(round(ch * sy))
    for fr in data["frames"]:
        for key, k in (("fl_x", sx), ("fl_y", sy), ("cx", sx), ("cy", sy)):
            if key in fr:
                fr[key] = float(fr[key]) * k
        if "w" in fr:
            fr["w"] = int(round(fr["w"] * sx))
        if "h" in fr:
            fr["h"] = int(round(fr["h"] * sy))
    transforms.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[fix] 图像实际尺寸 {data['w']}x{data['h']}，内参已等比缩放 {sx:.3f}/{sy:.3f}")


if __name__ == "__main__":
    raise SystemExit(main())

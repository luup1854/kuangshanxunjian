"""Create conservative per-colour views of one already-cropped pressure gauge.

Dependencies: OpenCV (cv2) and NumPy. No robot, model, or network access.
These visual aids do not locate needles or validate pressure readings.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def color_views(image):
    """Return BGR images of unchanged size and conservative mask statistics.

    Red/green: keep matching pixels in their original colour and desaturate
    all others. Black: desaturate the image without removing any pixels. The
    underlying scale and dark objects remain visible in all three views.
    HSV thresholds are heuristic; absence from a colour view is not proof a
    pointer is absent. A grayscale view does not distinguish the black needle
    from ticks, shadows or the central mechanism.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("输入必须是非空彩色图像")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    valid = (saturation >= 35) & (value >= 30)
    # Camera white balance and compression shift these weak colours: red
    # pixels may be magenta and green pixels may be cyan. These broad ranges
    # deliberately include false positives; they are visual aids, not detections.
    red = valid & ((hue <= 12) | (hue >= 150))
    green = valid & (hue >= 35) & (hue <= 105)
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    views = {}
    for name, mask in (("red", red), ("green", green)):
        view = gray.copy()
        view[mask] = image[mask]
        views[name] = view
    views["black"] = gray
    count = int(image.shape[0] * image.shape[1])
    red_count, green_count = int(np.count_nonzero(red)), int(np.count_nonzero(green))
    return views, {"red_mask_pixels": red_count, "green_mask_pixels": green_count,
                   "red_fraction": round(red_count / count, 4),
                   "green_fraction": round(green_count / count, 4),
                   "large_mask_warning": ("有颜色掩码覆盖超过 15% 的像素，可能混入背景，不代表检测到指针。"
                                          if max(red_count, green_count) / count > 0.15 else None)}


def main():
    parser = argparse.ArgumentParser(description="为单张表盘图生成红、绿、黑三种辅助观察图，不进行读数。")
    parser.add_argument("image", type=Path, help="已经裁好的单个表盘图片，建议完整保留表盘及刻度")
    parser.add_argument("output_dir", type=Path, help="输出目录")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("输入图片不存在")
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    try:
        views, stats = color_views(image)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {name: args.output_dir / (name + ".jpg") for name in views}
    if any(path.resolve() == args.image.resolve() for path in outputs.values()):
        parser.error("输出文件不能覆盖输入原图")
    for name, path in outputs.items():
        if not cv2.imwrite(str(path), views[name], [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"无法保存 {path}")
    record = {"source": str(args.image.resolve()), "width": int(image.shape[1]), "height": int(image.shape[0]),
              "outputs": {name: str(path) for name, path in outputs.items()}, "mask_stats": stats,
              "notice": "仅供辅助观察；未检测指针、未判断颜色是否存在、未验证读数。请同时参考原图。"}
    (args.output_dir / "views.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

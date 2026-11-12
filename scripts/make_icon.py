"""Draw the 字 app icon and save it as assets/icon.ico (used by the shortcuts and the window).

    .venv\\Scripts\\python.exe scripts\\make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def draw(size: int = 256) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = size // 32
    d.rounded_rectangle((pad, pad, size - pad, size - pad), radius=size // 4.5, fill=(0, 161, 214, 255))
    font = ImageFont.truetype(str(FONT), int(size * 0.66))
    box = d.textbbox((0, 0), "字", font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    d.text(((size - w) / 2 - box[0], (size - h) / 2 - box[1]), "字", font=font, fill="white")
    return img


if __name__ == "__main__":
    out = ROOT / "assets" / "icon.ico"
    out.parent.mkdir(exist_ok=True)
    draw(256).save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("saved", out)

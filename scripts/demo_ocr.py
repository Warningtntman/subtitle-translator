"""Run the OCR + subtitle heuristics on synthetic Bilibili-like frames.

    python scripts/demo_ocr.py [--frames 14] [--out out_dir] [--image some_screenshot.png]

Prints every detected text with its score for the first and last frame, the chosen
subtitle per frame vs. the ground truth, timings, and writes annotated PNGs.
With --image, runs a single real screenshot instead (still prints the table).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subtrans.config import load_config  # noqa: E402
from subtrans.engine import FrameResult, SubtitleEngine  # noqa: E402
from subtrans.ocr import OcrEngine  # noqa: E402
from subtrans.samples import FONT_REG, make_sequence  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COLORS = {"subtitle": (40, 220, 90), "moving": (240, 60, 60), "static": (150, 150, 150), "other": (60, 160, 255)}


def classify(b) -> str:
    for k in ("subtitle", "moving", "static"):
        if k in b.flags:
            return k
    return "other"


def annotate(frame_bgr: np.ndarray, res: FrameResult, path: Path) -> None:
    img = Image.fromarray(frame_bgr[:, :, ::-1].copy())
    d = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(str(FONT_REG), 15)
    if res.video_rect:
        d.rectangle(res.video_rect, outline=(0, 230, 230, 255), width=2)
        d.text((res.video_rect[0] + 4, res.video_rect[1] - 20), "video area (estimated)", font=font, fill=(0, 200, 200))
    for b in res.boxes:
        kind = classify(b)
        col = COLORS[kind]
        d.rectangle(b.rect, outline=col + (255,), width=3 if kind == "subtitle" else 2)
        score = "excl" if b.score <= -99 else f"{b.score:.1f}"
        label = f"{b.text or '?'} | {score}" + (f" [{kind}]" if kind != "other" else "")
        tw = d.textlength(label, font=font)
        d.rectangle((b.x0, b.y1 + 1, b.x0 + tw + 6, b.y1 + 19), fill=(0, 0, 0, 170))
        d.text((b.x0 + 3, b.y1 + 1), label, font=font, fill=col)
    img.save(path)


def print_table(res: FrameResult, title: str) -> None:
    print(f"\n=== {title}: {len(res.boxes)} text boxes ===")
    print(f"{'rect (x0,y0,x1,y1)':<24}{'score':>7} {'conf':>5}  {'ctr':>4} {'vpos':>4} {'chg':>4} {'age':>5}  flags / text")
    for b in sorted(res.boxes, key=lambda b: -b.score):
        f = b.features
        flags = ",".join(sorted(x for x in b.flags if x in ("subtitle", "moving", "static", "pattern", "reused", "new", "known_static", "known_moving")))
        score = "  excl" if b.score <= -99 else f"{b.score:6.2f}"
        print(f"{str(b.rect):<24}{score:>7} {b.rec_score:5.2f}  {f.get('center', 0):4.2f} {f.get('vpos', 0):4.2f} "
              f"{f.get('changing', 0):4.2f} {f.get('age', 0):5.1f}  [{flags}] {b.text}")
    if res.pick:
        print(f"--> chosen subtitle: {res.pick.text!r}  (score {res.pick.score:.2f}, lines={res.pick.lines})")
    else:
        print("--> no subtitle chosen")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=14)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("demo_out"))
    ap.add_argument("--image", type=Path, help="run on one real screenshot instead")
    ap.add_argument("--live", type=int, metavar="N", help="capture the primary screen N times (every 0.4 s) instead")
    ap.add_argument("--no-debug", action="store_true", help="recognize only top-K candidates (normal mode)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(use_state=False)
    shot = None
    if args.image:
        # (cv2.imread can't open a path with Chinese characters in it on Windows)
        shot = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR) if args.image.is_file() else None
        if shot is None:
            sys.exit(f"can't read {args.image} as an image")
        cfg.heuristics.confirm_new_boxes = False  # one picture: there is no second look to wait for
    o = cfg.ocr
    ocr = OcrEngine(det_limit_side_len=o.det_limit_side_len, det_limit_type=o.det_limit_type, box_thresh=o.box_thresh,
                    unclip_ratio=o.unclip_ratio, text_score=o.text_score, threads=o.threads,
                    rec_batch_num=o.rec_batch_num)
    ocr.warmup()
    engine = SubtitleEngine(cfg, ocr)
    debug = not args.no_debug

    if args.live:
        import time

        from subtrans import win32
        from subtrans.capture import Capturer

        win32.set_dpi_aware()
        cap = Capturer(cfg.capture.method)
        rect = cap.monitor_rect(cfg.capture.monitor)
        frame, res = None, None
        for i in range(args.live):
            t = time.monotonic()
            frame = cap.grab(rect)
            res = engine.process(frame, t=t, debug=debug)
            chosen = res.pick.text if res.pick else None
            print(f"{i:3d} {res.timings.get('total', 0) * 1000:5.0f} ms  video={res.video_rect}  chosen={chosen}")
            time.sleep(max(0.0, 0.4 - (time.monotonic() - t)))
        print_table(res, "last live frame")
        cv2.imwrite(str(args.out / "live_last_raw.png"), frame)
        annotate(frame, res, args.out / "live_last.png")
        print(f"\nannotated image: {args.out / 'live_last.png'}")
        return

    if args.image:
        frame = shot
        res = engine.process(frame, t=0.0, debug=True, force=True)
        print_table(res, str(args.image))
        annotate(frame, res, args.out / f"{args.image.stem}_annotated.png")
        print(f"\nannotated image: {args.out / (args.image.stem + '_annotated.png')}")
        return

    seq = make_sequence(n=args.frames, dt=args.dt, gap_frames=(12,))
    totals, correct = [], 0
    print(f"{'t':>5}  {'ms':>5}  {'ok':>2}  chosen subtitle  /  expected")
    results = []
    for fr in seq:
        res = engine.process(fr.image, t=fr.t, debug=debug)
        results.append(res)
        chosen = res.pick.text if res.pick else None
        # confirm_new_boxes: the very first sighting of a line waits one tick on purpose
        ok = chosen == fr.subtitle or (fr.t == 0 and chosen is None)
        correct += ok
        totals.append(res.timings.get("total", 0) * 1000)
        print(f"{fr.t:5.1f}  {totals[-1]:5.0f}  {'Y' if ok else 'N':>2}  {chosen}  /  {fr.subtitle}")
    print(f"\n{correct}/{len(seq)} frames correct; median tick {statistics.median(totals):.0f} ms "
          f"(det {results[-1].timings.get('det', 0)*1000:.0f} ms, rec {results[-1].timings.get('rec', 0)*1000:.0f} ms "
          f"for {results[-1].timings.get('rec_n', 0)} boxes, reused {results[-1].timings.get('reused', 0)})")

    print_table(results[0], f"frame 0 (t={seq[0].t})")
    last = len(seq) - 2  # last frame with a subtitle
    print_table(results[last], f"frame {last} (t={seq[last].t})")
    annotate(seq[0].image, results[0], args.out / "frame_first.png")
    annotate(seq[last].image, results[last], args.out / "frame_last.png")
    print(f"\nannotated images: {args.out / 'frame_first.png'}, {args.out / 'frame_last.png'}")


if __name__ == "__main__":
    main()

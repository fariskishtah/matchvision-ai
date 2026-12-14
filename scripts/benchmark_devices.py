"""Compare detector throughput per device and image size on the same video section.

Usage: uv run python scripts/benchmark_devices.py VIDEO [--start 0] [--frames 120] [--stride 2]
"""
import argparse
import json
import time

import cv2

from matchvision.product.settings import MODELS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--model", default="football_v5")
    args = parser.parse_args()
    from ultralytics import YOLO
    capture = cv2.VideoCapture(args.video)
    capture.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    images, index = [], 0
    while len(images) < args.frames:
        ok, frame = capture.read()
        if not ok:
            break
        if index % args.stride == 0:
            images.append(frame)
        index += 1
    results = []
    for device in ("cpu", "mps"):
        for size in (960, 1280):
            model = YOLO(str(MODELS[args.model]["path"]))
            for frame in images[:5]:
                model.predict(frame, imgsz=size, device=device, verbose=False, conf=.05)
            started = time.perf_counter()
            for frame in images:
                model.predict(frame, imgsz=size, device=device, verbose=False, conf=.05)
            seconds = time.perf_counter() - started
            results.append({"device": device, "image_size": size, "frames": len(images),
                            "frames_per_second": round(len(images) / seconds, 2),
                            "ms_per_frame": round(seconds / len(images) * 1000, 1)})
            print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()

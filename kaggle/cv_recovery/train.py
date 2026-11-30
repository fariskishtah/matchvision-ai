"""Private research pilot. Fetch only bounded official train-split ranges."""
from concurrent.futures import ThreadPoolExecutor
import configparser
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import zipfile
import zlib

import cv2
import numpy as np
import requests

SIZE = 9575523385
URL = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/train.zip"
WORK = Path("/kaggle/working")
DATA = Path("/tmp/matchvision-snmot-pilot")
SEQUENCES = ((60, 4, "train", 16), (64, 4, "train", 350), (72, 4, "train", 350), (75, 4, "train", 124),
             (100, 6, "train", 325), (106, 6, "train", 355), (110, 6, "train", 125), (113, 6, "train", 370),
             (154, 9, "val", 134), (160, 9, "val", 360))
COUNT = 24


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.transferred = 0
        self.session = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (SIZE if whence == 2 else self.position if whence == 1 else 0)
        return self.position

    def read(self, size=-1):
        size = SIZE-self.position if size < 0 else min(size, SIZE-self.position)
        if size <= 0:
            return b""
        if size > 12_000_000 or self.transferred+size > 30_000_000:
            raise ValueError("Remote training sample transfer cap exceeded")
        end = self.position + size - 1
        key = f"{self.position}-{end}"
        with self.session.get(URL, params={"download": "true", "range_key": key}, stream=True,
                              headers={"Range": f"bytes={key}"}, timeout=50) as response:
            if response.status_code != 206 or response.headers.get("content-range") != f"bytes {key}/{SIZE}":
                raise IOError(f"Source refused bounded range ({response.status_code})")
            payload = response.content
        if len(payload) != size:
            raise IOError("Incomplete range")
        self.transferred += size
        self.position += size
        return payload


def write_examples(split, name, payload, labels, frame):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    windows = [("", 0, 0, w, h)]
    ball = next((entry for entry in labels if entry[0] == 1), None)
    if ball is not None:
        _, x1, y1, x2, y2 = ball
        x = int((x1+x2)/2)
        y = int((y1+y2)/2)
        # Jitter the crop centre so the network sees ball locations throughout the patch.
        side = 640
        left = max(0, min(w-side, x-320+(frame*97)%421-210))
        top = max(0, min(h-side, y-320+(frame*51)%421-210))
        windows.append(("_ball", left, top, side, side))
        if frame % 3 == 0:
            opposite = w-side if x < w/2 else 0
            windows.append(("_context", opposite, top, side, side))
    for suffix, left, top, width, height in windows:
        lines = []
        for category, x1, y1, x2, y2 in labels:
            a, b = max(0, x1-left), max(0, y1-top)
            c, d = min(width, x2-left), min(height, y2-top)
            if c > a and d > b and (c-a)*(d-b) >= .40*(x2-x1)*(y2-y1):
                lines.append(f"{category} {(a+c)/(2*width):.7f} {(b+d)/(2*height):.7f} {(c-a)/width:.7f} {(d-b)/height:.7f}")
        img_path = DATA/"images"/split/f"{name}{suffix}.jpg"
        if not suffix:
            img_path.write_bytes(payload)
        elif not cv2.imwrite(str(img_path), image[top:top+height, left:left+width]):
            raise IOError("Could not write a ball-aware crop")
        (DATA/"labels"/split/f"{name}{suffix}.txt").write_text("\n".join(lines))


def sample(spec):
    sequence, match, split, first = spec
    prefix = f"train/SNMOT-{sequence:03}"
    with zipfile.ZipFile(RemoteZip()) as archive:
        info = configparser.ConfigParser()
        info.read_string(archive.read(f"{prefix}/gameinfo.ini").decode())
        if int(info["Sequence"]["gameID"]) != match:
            raise ValueError("Unexpected match ID")
        roles = {int(key.split("_")[1]): role.split(";")[0].strip()
                 for key, role in info["Sequence"].items() if key.startswith("trackletid_")}
        contents = {frame: [] for frame in range(first, first+COUNT)}
        for row in archive.read(f"{prefix}/gt/gt.txt").decode().splitlines():
            frame, identity, x, y, w, h = map(float, row.split(",")[:6])
            if int(frame) not in contents:
                continue
            role = roles[int(identity)]
            if role == "ball":
                category = 1
            elif role.startswith("referee"):
                category = 2
            elif role.startswith(("player", "goalkeeper")):
                category = 0
            else:
                continue
            x1, x2 = max(0, x), min(1920, x+w)
            y1, y2 = max(0, y), min(1080, y+h)
            if x2 > x1 and y2 > y1:
                contents[int(frame)].append((category, x1, y1, x2, y2))
        members = [archive.getinfo(f"{prefix}/img1/{index:06}.jpg") for index in contents]
        for pos in range(0, len(members), 10):
            subset = members[pos:pos+10]
            start, last = subset[0].header_offset, subset[-1]
            archive.fp.seek(start)
            block = archive.fp.read(last.header_offset+last.compress_size+1024-start)
            for member in subset:
                offset = member.header_offset - start
                name, extra = struct.unpack_from("<HH", block, offset+26)
                start_data = offset + 30 + name + extra
                payload = block[start_data:start_data+member.compress_size]
                if member.compress_type == zipfile.ZIP_DEFLATED:
                    payload = zlib.decompress(payload, -15)
                if zlib.crc32(payload) != member.CRC:
                    raise IOError("Invalid source frame checksum")
                frame = int(Path(member.filename).stem)
                basename = f"{sequence:03}_{frame:06}"
                write_examples(split, basename, payload, contents[frame], frame)
        print(f"Match {match}, {split} {sequence}: {COUNT} frames, {archive.fp.transferred} bytes", flush=True)


def main():
    begin = time.monotonic()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is unavailable")
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "ultralytics==8.4.220"], check=True, timeout=180)
    from ultralytics import YOLO
    for split in ("train", "val"):
        for folder in ("images", "labels"):
            (DATA/folder/split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(sample, SEQUENCES))
    counts = {split: len(list((DATA/"images"/split).glob("*.jpg"))) for split in ("train", "val")}
    print(f"Images including crops: {counts}", flush=True)
    config = DATA/"dataset.yaml"
    config.write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\nnames: [person, ball, referee]\n")
    options = dict(data=str(config), epochs=18, imgsz=960, batch=8, workers=2, device=0, seed=42,
                   project="/tmp/matchvision-cv-run", name="soccernet_pilot", cache=False, plots=False, mosaic=.45, close_mosaic=5)
    model = YOLO("yolo11n.pt")
    model.train(**options)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("Training returned without best weights")
    shutil.copy2(best, WORK/"best.pt")
    for name in ("results.csv", "args.yaml"):
        shutil.copy2(best.parent.parent/name, WORK/name)
    evidence = {"gpu": gpu, "wall_seconds": time.monotonic()-begin, "source": URL,
                "archive_bytes": SIZE, "image_counts": counts, "sequences": SEQUENCES, "frames_per_sequence": COUNT,
                "sha256": hashlib.sha256(best.read_bytes()).hexdigest()}
    (WORK/"training-evidence.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()

"""Materialize the frozen SoccerNet research excerpts without downloading the whole archive."""
import argparse
import io
from pathlib import Path
import shutil
import struct
import zipfile
import zlib

import requests

from score_cv import PROTOCOL

URL = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/test.zip"
SIZE = 8_711_601_474


class BoundedRemoteZip(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.transferred = 0
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (SIZE if whence == 2 else self.position if whence == 1 else 0)
        return self.position

    def read(self, count=-1):
        count = SIZE-self.position if count < 0 else min(count, SIZE-self.position)
        if count <= 0:
            return b""
        if count > 10_000_000 or self.transferred + count > 155_000_000:
            raise IOError("SoccerNet transfer cap exceeded")
        last = self.position + count - 1
        requested = f"{self.position}-{last}"
        with self.session.get(URL, params={"download": "true", "range_key": requested},
                              headers={"Range": f"bytes={requested}"}, timeout=25, stream=True) as response:
            if response.status_code != 206 or response.headers.get("content-range") != f"bytes {requested}/{SIZE}":
                raise IOError(f"Official archive refused bounded byte ranges (HTTP {response.status_code})")
            data = response.raw.read(count)
        if len(data) != count:
            raise IOError("Incomplete remote ZIP range")
        self.transferred += count
        self.position += count
        return data


def fetch(destination):
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < 2 * 1024**3 + 180_000_000:
        raise IOError("At least 2 GiB should remain available after fetching the excerpts")
    reader = BoundedRemoteZip()
    with reader.session, zipfile.ZipFile(reader) as archive:
        for seq, scope in PROTOCOL["excerpts"].items():
            folder = destination / f"SNMOT-{seq}"
            folder.mkdir(exist_ok=True)
            prefix = f"test/SNMOT-{seq}"
            for member in ("gameinfo.ini", "seqinfo.ini", "gt/gt.txt"):
                (folder / Path(member).name).write_bytes(archive.read(f"{prefix}/{member}"))
            members = [archive.getinfo(f"{prefix}/img1/{i:06}.jpg") for i in range(scope["first"], scope["stop"])]
            for start in range(0, len(members), 12):
                group = members[start:start+12]
                first, last = group[0].header_offset, group[-1]
                reader.seek(first)
                page = reader.read(last.header_offset + last.compress_size + 1024 - first)
                for member in group:
                    offset = member.header_offset - first
                    if page[offset:offset+4] != b"PK\x03\x04":
                        raise IOError("Invalid ZIP frame header")
                    filename, extra = struct.unpack_from("<HH", page, offset+26)
                    offset += 30 + filename + extra
                    data = page[offset:offset+member.compress_size]
                    if member.compress_type == zipfile.ZIP_DEFLATED:
                        data = zlib.decompress(data, -15)
                    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                        raise IOError("Frozen SoccerNet frame failed its checksum")
                    (folder / Path(member.filename).name).write_bytes(data)
            print(f"{folder.name}: {len(members)} frames")
    print(f"Received {reader.transferred:,} bytes of official research data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    fetch(parser.parse_args().destination)

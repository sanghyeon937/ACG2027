"""Downloads the 13 chess networks and the endgame tables into chess_networks/ (about 50 MB).

They come from their official places, whose licenses apply.
  Maia: https://github.com/CSSLab/maia-chess
  Leela Chess Zero: https://github.com/LeelaChessZero/lc0/releases (the networks inside the official packages)
  Syzygy tables: https://github.com/niklasf/python-chess (data/syzygy/regular)

  python code/chess_download.py
"""

import hashlib, struct, urllib.request, zlib
from itertools import combinations_with_replacement
from chess_data import HERE, MAIA

FOLDER = HERE / "chess_networks"
RAW = "https://raw.githubusercontent.com"
RELEASE = "https://github.com/LeelaChessZero/lc0/releases/download"
LEELA_FILES = {
    "lc0-591226": ("v0.24.1/lc0-v0.24.1-windows-cpu-openblas.zip", "591226.pb.gz"),
    "lc0-703810": ("v0.26.3/lc0-v0.26.3-windows-cpu-openblas.zip", "703810.pb.gz"),
    "lc0-744204": ("v0.28.2/lc0-v0.28.2-windows-cpu-openblas.zip", "744204.pb.gz"),
    "lc0-752187": ("v0.28.2/lc0-v0.28.2-windows-gpu-nvidia-cuda.zip", "752187.pb.gz"),
}
SHA256 = {  # first 16 digits, files used in the paper
    "maia-1100": "e1cf1cd0c96b8a4f",
    "maia-1200": "ead4ba953f233ae7",
    "maia-1300": "36195f87bf476183",
    "maia-1400": "d5353ea6766356da",
    "maia-1500": "35ab6f20421d59e1",
    "maia-1600": "d2c9e5948581acf4",
    "maia-1700": "d277eacd792d340a",
    "maia-1800": "0031ad7c4256b1fd",
    "maia-1900": "e2f565f42d7cd9f1",
    "lc0-591226": "7b14c647813a1620",
    "lc0-703810": "492e30de664d927c",
    "lc0-744204": "5cf80e9e50911342",
    "lc0-752187": "d5453d2ad49689d2",
}


def get(url, first=None, last=None):
    headers = {"User-Agent": "python"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)


def from_zip(url, name):
    """one file out of a large zip file"""
    size = int(get(url, 0, 0).headers["Content-Range"].split("/")[1])
    tail = get(url, max(0, size - 70000), size - 1).read()
    end = tail.rfind(b"PK\x05\x06")
    count, length, offset = struct.unpack("<HII", tail[end + 10 : end + 20])
    directory, p = get(url, offset, offset + length).read(), 0
    for _ in range(count):
        h = struct.unpack("<IHHHHHHIIIHHHHHII", directory[p : p + 46])
        method, packed, name_length, start = h[4], h[8], h[10], h[16]
        if directory[p + 46 : p + 46 + name_length].decode("latin1") == name:
            a, b = struct.unpack("<HH", get(url, start, start + 29).read()[26:30])
            data = get(url, start + 30 + a + b, start + 30 + a + b + packed - 1).read()
            return data if method == 0 else zlib.decompress(data, -15)
        p += 46 + name_length + h[11] + h[12]
    raise SystemExit(f"{name} is not in {url}")


def tables():
    """names of all tables with three or four pieces, kings included"""
    sides = [""] + list("QRBNP") + ["".join(x) for x in combinations_with_replacement("QRBNP", 2)]
    order = {name: i for i, name in enumerate(sides)}
    for a in sides:
        for b in sides:
            if 1 <= len(a) + len(b) <= 2 and (len(a) > len(b) or len(a) == len(b) and order[a] <= order[b]):
                yield f"K{a}vK{b}.rtbw"


if __name__ == "__main__":
    (FOLDER / "syzygy").mkdir(parents=True, exist_ok=True)
    for name in MAIA:
        path = FOLDER / f"{name}.pb.gz"
        if not path.exists():
            path.write_bytes(get(f"{RAW}/CSSLab/maia-chess/master/maia_weights/{name}.pb.gz").read())
    for name, (archive, file) in LEELA_FILES.items():
        path = FOLDER / f"{name}.pb.gz"
        if not path.exists():
            path.write_bytes(from_zip(f"{RELEASE}/{archive}", file))
    for name in tables():
        path = FOLDER / "syzygy" / name
        if not path.exists():
            path.write_bytes(get(f"{RAW}/niklasf/python-chess/master/data/syzygy/regular/{name}").read())
    for name, expected in SHA256.items():
        found = hashlib.sha256((FOLDER / f"{name}.pb.gz").read_bytes()).hexdigest()[:16]
        print(name, "ok" if found == expected else f"differs from the file used in the paper ({found})")

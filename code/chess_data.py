"""Reads and writes the chess data; data/README.md describes the files."""

import csv
from pathlib import Path
from typing import NamedTuple
import numpy as np

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "chess"
MAIA = [f"maia-{rating}" for rating in range(1100, 2000, 100)]
LEELA = ["lc0-591226", "lc0-703810", "lc0-744204", "lc0-752187"]
NETWORKS = MAIA + LEELA
FOUR_MAIA = ["maia-1100", "maia-1300", "maia-1500", "maia-1900"]  # judges of the longer and the separate searches


class Position(NamedTuple):
    pieces: str
    fen: str
    results: dict  # move -> exact result: 1 win, 0 draw, -1 loss

    @property
    def best(self):
        return max(self.results.values())


def pack(values):
    return " ".join(f"{move}={value}" for move, value in values.items())


def unpack(text, kind=str):
    return {move: kind(value) for move, value in (x.split("=") for x in text.split())}


def read(name):
    with open(DATA / f"{name}.csv", newline="") as h:
        return list(csv.DictReader(h))


def write(name, header, lines):
    with open(DATA / f"{name}.csv", "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(header)
        w.writerows(lines)


def load_positions(name):
    return [Position(r["pieces"], r["fen"], unpack(r["results"], int)) for r in read(f"positions_{name}")]


def save_positions(name, positions):
    write(f"positions_{name}", Position._fields, ([p.pieces, p.fen, pack(p.results)] for p in positions))


def load_moves(name):
    """network -> its move in every position"""
    rows = read(f"moves_{name}")
    return {network: [r[network] for r in rows] for network in rows[0]}


def save_moves(name, moves):
    write(f"moves_{name}", moves, zip(*moves.values()))


def load_table(name, positions):
    """judge -> one array per position, in the order of its results"""
    cut = np.cumsum([len(p.results) for p in positions])[:-1]
    with np.load(DATA / f"{name}.npz") as z:
        return {judge: np.split(z[judge], cut) for judge in z.files}


def save_table(name, judge, values):
    """adds or replaces the table of one judge"""
    path = DATA / f"{name}.npz"
    old = dict(np.load(path)) if path.exists() else {}
    np.savez_compressed(path, **{**old, judge: values})

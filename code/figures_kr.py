"""한국어 논문(KITPA 2027)의 그림 1, 2, 3을 저장된 데이터로 다시 그려 figures/kr/에 저장한다.

그림 1은 Connect Four 국면 1개의 100회 탐색을 다시 실행하므로 gcc가 필요하다.
그림 2와 그림 3은 저장된 CSV 파일(data/full_board/agents.csv, results/entropy.csv)만 읽는다.

  python code/figures_kr.py
"""

import csv
import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from two_games import HERE, POSITIONS, read_csv, rows, search

OUT = HERE / "figures" / "kr"
BLUE, ORANGE, DARK, GRAY, LIGHT_GRAY = "#1F6EB5", "#C95D0D", "#222222", "#666666", "#DCDCDC"


def pick_korean_font():
    """설치된 한글 고딕 글꼴 중 가장 보기 좋은 것을 고른다."""
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in ("Apple SD Gothic Neo", "NanumGothic", "Nanum Gothic", "Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if name in installed:
            return name
    return "DejaVu Sans"


FONT = pick_korean_font()
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
    }
)


def fig1_position():
    """그림 1: Connect Four 국면과 심판의 채점."""
    judge = "exp1/connect4_az_7"
    others = [x for m in ("az", "ppo") for i in range(1, 9) if (x := f"exp1/connect4_{m}_{i}") != judge]
    record = np.fromfile(POSITIONS / "connect4_random.set", np.uint8).reshape(-1, 72)[3920]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "position.set"
        record.tofile(file)
        P, N, Q = rows(judge, "search", file, 100)[0].reshape(3, 7)
        played = [search(x, file, 1)[0].argmax() for x in others]
    print(f"그림 1: 다른 에이전트 {len(others)}개 중 {played.count(4)}개가 b를 선택")

    stones = [int(x) for x in record[:16].view("<u8")]
    has = lambda side, c, r: (stones[side] >> (7 * c + r)) & 1

    fig = plt.figure(figsize=(1889 / 300, 791 / 300), dpi=300)
    ax = fig.add_axes([0.008, 0.13, 0.405, 0.855], xlim=(-0.65, 6.65), ylim=(-0.65, 5.65), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-0.55, -0.55), 7.1, 6.1, fc="#F3F3F3", ec="#7A7A7A", lw=1.4))
    for c in range(7):
        for r in range(6):
            if has(0, c, r):
                ax.add_patch(Circle((c, r), 0.41, fc=DARK, ec=DARK, lw=1.2))
            elif has(1, c, r):
                ax.add_patch(Circle((c, r), 0.41, fc="white", ec=DARK, lw=1.4))
            else:
                ax.add_patch(Circle((c, r), 0.065, fc="#B5B5B5", ec="none"))
    moves = [("a", 3, ORANGE), ("b", 4, BLUE)]
    for name, c, color in moves:
        r = sum(has(0, c, k) or has(1, c, k) for k in range(6))
        ax.add_patch(Circle((c, r), 0.42, fc="white", ec=color, lw=2.3))
        ax.text(c, r - 0.03, name, ha="center", va="center", fontsize=15, fontweight="bold", color=color)
    fig.text(0.21, 0.05, "흑 차례 · 이기는 수는 a와 b", ha="center", va="center", fontsize=13.5, color=DARK)

    ax2 = fig.add_axes([0.44, 0.01, 0.555, 0.98], xlim=(0, 1), ylim=(0, 10))
    ax2.axis("off")
    verdict = lambda c: "정답 처리" if N[c] == N.max() else "오답 처리"
    bars = [
        ("신경망의 확률", P, lambda c: f"{100 * P[c]:.0f}%"),
        ("탐색 방문 (100회 중)", N / 100, lambda c: f"{N[c]:.0f}회 → {verdict(c)}"),
        ("평균 가치 (최대 1)", Q, lambda c: f"{Q[c]:.2f}"),
    ]
    for i, (title, vals, fmt) in enumerate(bars):
        y_title = 9.3 - 3.22 * i
        ax2.text(0.01, y_title, title, ha="left", va="center", fontsize=13.5, color=DARK)
        for (name, c, color), y in zip(moves, (y_title - 1.0, y_title - 1.95)):
            ax2.text(0.045, y, name, ha="center", va="center", fontsize=14, fontweight="bold", color=color)
            bar_w = 0.46 * float(vals[c])
            ax2.add_patch(Rectangle((0.09, y - 0.35), bar_w, 0.70, fc=color, ec="none"))
            ax2.text(0.11 + bar_w, y, fmt(c), ha="left", va="center", fontsize=13, color=DARK)

    fig.savefig(OUT / "fig1_position.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig2_ranking():
    """그림 2: 실제 순위와 Maia 심판이 매긴 순위(일치율 vs 평균 손실)."""
    folder = HERE / "data" / "full_board"
    with open(folder / "agents.csv", newline="") as f:
        agents = list(csv.DictReader(f))
    with open(folder / "table2.csv", newline="") as f:
        acc = {
            r["judges and rule"]: round(float(r["right pairs (%)"]))
            for r in csv.DictReader(f)
            if r["agents"] == "16 agents"
        }

    truth = sorted(agents, key=lambda r: -float(r["points among all agents (%)"]))
    truth_rank = {r["agent"]: i + 1 for i, r in enumerate(truth)}
    styles = {"Stockfish": ("^", "#222222", 6.5), "Leela": ("s", ORANGE, 5.8), "Maia": ("o", BLUE, 6.0)}

    fig, axes = plt.subplots(1, 2, figsize=(1889 / 300, 1322 / 300), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.925, top=0.83, bottom=0.16, wspace=0.42)

    panels = [
        (axes[0], "(a) 일치율", "four Maia, same move", acc["Maia judges, same move"], "14"),
        (axes[1], "(b) 평균 손실", "four Maia, mean loss", acc["Maia judges, mean loss"], "1"),
    ]
    for ax, title, col, pct, top_label in panels:
        ordered = sorted(agents, key=lambda r: -float(r[col]))
        judge_rank = {r["agent"]: i + 1 for i, r in enumerate(ordered)}
        for r in truth:
            name, fam = r["agent"], r["family"]
            y1, y2 = truth_rank[name], judge_rank[name]
            marker, color, ms = styles[fam]
            is_winner = name == "stockfish-10000"
            lw = 3.6 if is_winner else 1.7
            z = 5 if is_winner else (3 if fam == "Leela" else 2)
            ax.plot([0, 1], [y1, y2], color=color, lw=lw, alpha=0.95 if is_winner else 0.85, zorder=z)
            ax.plot([0, 1], [y1, y2], marker, color=color, ms=ms + (1.4 if is_winner else 0.4), mec="white", mew=0.6, zorder=z + 1)
            if is_winner:
                ax.text(1.09, y2, top_label, ha="left", va="center", fontsize=14, color=DARK)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(16.7, 0.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["실제", "심판"], fontsize=13, color=DARK)
        ax.set_yticks([1, 4, 8, 12, 16])
        ax.set_yticklabels(["1", "4", "8", "12", "16"], fontsize=12.5, color=GRAY)
        ax.get_yticklabels()[0].set_color(DARK)
        ax.get_yticklabels()[0].set_fontsize(14)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(0.5, 1.13, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=14, fontweight="bold", color=DARK)
        ax.text(0.5, 1.03, f"순위 정확도 {pct}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=12.5, color=DARK)

    handles = [
        Line2D([], [], color=styles[k][1], marker=styles[k][0], ms=7.8, lw=2.2, mec="white", mew=0.6, label=lbl)
        for k, lbl in (("Stockfish", "Stockfish 3개"), ("Leela", "Leela 4개"), ("Maia", "Maia 9개"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.01), columnspacing=1.4, handlelength=2.1)
    fig.savefig(OUT / "fig2_ranking.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig3_entropy():
    """그림 3: 학습 설정별 정확도와 자기 채점 점수(Connect Four, Othello)."""
    table = read_csv("entropy.csv")
    coeffs = ["0.005", "0.02", "0.05", "0.1", "0.2"]
    x = np.arange(len(coeffs))

    fig, axes = plt.subplots(1, 2, figsize=(1889 / 300, 1039 / 300), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.89, bottom=0.32, wspace=0.10)

    for ax, (game, title) in zip(axes, (("connect4", "(a) Connect Four"), ("othello", "(b) Othello"))):
        acc = [np.mean([float(r["accuracy"]) for r in table if (r["game"], r["coefficient"]) == (game, c)]) for c in coeffs]
        own = [np.mean([float(r["own search 100"]) for r in table if (r["game"], r["coefficient"]) == (game, c)]) for c in coeffs]
        ax.grid(axis="y", color=LIGHT_GRAY, lw=1.0, zorder=0)
        ax.plot(x, acc, "-", color=DARK, lw=2.3, marker="D", ms=8.0, mfc=DARK, mec=DARK, zorder=3)
        ax.plot(x, own, "--", color=ORANGE, lw=2.3, marker="o", ms=8.4, mfc="white", mec=ORANGE, mew=2.4, zorder=4)
        ax.set_title(title, loc="left", fontsize=14.5, pad=7, color=DARK)
        ax.set_xticks(x)
        ax.set_xticklabels(coeffs, fontsize=12.5, color=DARK)
        ax.set_xlim(-0.4, len(coeffs) - 0.6)
        ax.set_ylim(64.0, 88.2)
        ax.set_yticks([65, 70, 75, 80, 85])
        ax.tick_params(axis="y", labelsize=12.5, colors=DARK, length=4.5, width=1.1)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.2)
        ax.spines["bottom"].set_linewidth(1.2)

    axes[0].set_ylabel("비율 (%)", fontsize=13.5, labelpad=6, color=DARK)
    fig.text(0.555, 0.16, "엔트로피 계수 (학습 설정)", ha="center", va="center", fontsize=13.5, color=DARK)
    handles = [
        Line2D([], [], color=DARK, ls="-", lw=2.3, marker="D", ms=8.0, mfc=DARK, mec=DARK, label="실제 정확도"),
        Line2D([], [], color=ORANGE, ls="--", lw=2.3, marker="o", ms=8.4, mfc="white", mec=ORANGE, mew=2.4, label="자기 채점 점수"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.555, 0.005), columnspacing=2.0, handlelength=2.8)
    fig.savefig(OUT / "fig3_entropy.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_position()
    fig2_ranking()
    fig3_entropy()
    print(f"저장 완료: {OUT}")

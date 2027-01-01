"""KICS 2027 동계종합학술발표회 학부논문의 숫자를 논문에 나오는 순서로 출력하고, 그림 1과 2를 figures/에 그린다.

저장된 탐색 결과와 점수를 읽으므로 1분 안팎이면 끝난다. 그림 1(a)는 탐색을 다시 하므로 gcc가 필요하다.
저장된 값을 처음부터 다시 계산하는 명령은 README의 표에 있다.

  python code/kics2027.py             숫자와 그림
  python code/kics2027.py numbers     숫자만(gcc 없이)
"""

import csv
import json
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import chess
import numpy as np

import beam_prediction as beam
import chess_results as R
from chess_results import FOUR_MAIA, IS_LEELA, LEELA, MAIA, NETWORKS, load_table, same_move

REPO = Path(__file__).resolve().parents[1]
BOARD = REPO / "data" / "full_board"


# ---------------------------------------------------------------- 엔드게임

def corrected(S, judges):
    """오답을 제거한 채점기: 옳은 수 가운데 가장 많이 탐색한 수만 정답으로 본다. 자신은 채점하지 않는다"""
    stored, out = load_table(f"visits100_{S.name}", S.positions), []
    for judge in judges:
        credit = []
        for n, r in zip(stored[judge], S.results):
            n = np.where(r == r.max(), n, -1)
            credit.append((n == n.max()) / (n == n.max()).sum())
        out.append(S.score(credit))
        out[-1][NETWORKS.index(judge)] = np.nan
    return np.nanmean(out, 0)


def no_taste(S):
    """옳은 수 가운데 하나를 고르게 뽑는 채점기와의 일치율"""
    return S.score([(r == r.max()) / (r == r.max()).sum() for r in S.results])


def share_interval(score, S, use, n=10_000):
    """쌍별 정확도의 95% 신뢰구간: 신경망은 그대로 두고 국면을 다시 뽑는다"""
    rng, k, (i, j) = np.random.default_rng(0), np.where(use)[0], np.triu_indices(13, 1)
    truth, seen, out = S.accuracy[:, k], score[:, k], []
    for _ in range(n):
        again = rng.integers(0, len(k), len(k))
        t, s = truth[:, again].mean(1), np.nanmean(seen[:, again], 1)
        true, graded = t[i] - t[j], s[i] - s[j]
        apart = np.abs(true) > 1e-9
        out.append(100 * np.mean((graded * true)[apart] > 1e-12))
    return np.percentile(out, [2.5, 97.5])


def reversible(S, use):
    """명제 1의 조건 d > δ가 성립하는 쌍"""
    chosen, right = np.array(S.chosen)[:, use], S.accuracy[:, use].astype(bool)
    t = right.mean(1)
    which = [(a, b) for a, b in combinations(range(13), 2) if t[a] != t[b]]
    return sum(np.mean(right[a] & right[b] & (chosen[a] != chosen[b])) > abs(t[a] - t[b]) for a, b in which), len(which)


def endgames():
    print("엔드게임: 쌍별 정확도 [95% 신뢰구간], Leela − Maia(%p)")
    for name, title in (("A", "시험 국면"), ("B", "새로 뽑은 국면")):
        S, stored = R.Set(name), f"visits100_{name}"
        tables = load_table(stored, S.positions)
        right = [100 * np.mean([same_move(n)[r == r.max()].sum() for n, r, d in zip(tables[x], S.results, S.drawn) if d]) for x in FOUR_MAIA]
        print(f"  {title} {len(S.all):,}개 가운데 최선이 무승부인 {S.drawn.sum()}개. 실제 정답률 차이 {R.gap(S.accuracy, S.drawn)}, Maia 채점기 4개의 정답률 {min(right):.1f}–{max(right):.1f}%")
        rows = {
            "Maia, 일치율": S.judged(stored, same_move),
            "Maia(오답 제거), 일치율": corrected(S, FOUR_MAIA),
            "정답 중 하나를 고르게 뽑는 채점기": no_taste(S),
            "Maia, 평균 손실": R.separate(S, FOUR_MAIA)[1],
        }
        for label, score in rows.items():
            low, high = share_interval(score, S, S.drawn)
            print(f"    {label}: {R.percent(R.pairs(score, S, S.drawn, True))} [{low:.0f}, {high:.0f}], {R.gap(score, S.drawn)} | 이기는 국면까지 {R.percent(R.pairs(score, S, S.all, True))}")
        print("    명제 1의 조건이 성립하는 쌍: 무승부 국면 %d/%d, 이기는 국면까지 %d/%d" % (*reversible(S, S.drawn), *reversible(S, S.all)))
        if name == "A":
            print("    Maia, 일치율, 탐색 10,000회: Leela − Maia", R.gap(S.judged("visits10000_A", same_move), S.drawn))


# ---------------------------------------------------------------- 일반 체스

def full_board():
    load = lambda name: json.loads((BOARD / f"{name}.json").read_text())
    agents = list(csv.DictReader(open(BOARD / "agents.csv", newline="")))
    points = {r["agent"]: float(r["points among all agents (%)"]) for r in agents}
    first = max(points, key=points.get)
    print("\n일반 체스: 쌍별 정확도 [95% 신뢰구간], AI 16개(data/full_board/table2.csv)")
    table = {(r["judges and rule"], r["agents"]): r for r in csv.DictReader(open(BOARD / "table2.csv", newline=""))}
    place = lambda column: sum(float(r[column]) > float(next(x for x in agents if x["agent"] == first)[column]) for r in agents) + 1
    for judge, panel in (("Maia", "four Maia"), ("Leela", "two Leela"), ("Stockfish", "Stockfish")):
        for rule, korean in (("same move", "일치율"), ("mean loss", "평균 손실")):
            r = table[judge + (" judges" if judge != "Stockfish" else "") + ", " + rule, "16 agents"]
            print(f"  {judge}, {korean}: {float(r['right pairs (%)']):.0f}% ({r['right pairs']}/{r['pairs']}) [{float(r['from (%)']):.0f}, {float(r['to (%)']):.0f}], 우승한 {first}는 {place(f'{panel}, {rule}')}위")
    print(f"  {first}의 승점 {points[first]:.1f}%")

    games = load("tournament_stockfish")["games"]
    strong, won = ("stockfish-1000", "stockfish-10000"), {}
    for white, black, _, result, _ in games:
        for one, other, score in ((white, black, (result + 1) / 2), (black, white, (1 - result) / 2)):
            if one in strong and other in LEELA:
                won.setdefault((one, other), []).append(score)
    print(f"  Stockfish의 두 설정이 Leela에게서 얻은 승점 {100 * np.mean([np.mean(x) for x in won.values()]):.0f}%")
    grade = lambda names, column: np.mean([float(r[column]) for r in agents if r["agent"] in names])
    print(f"  Leela 채점기의 일치율: Stockfish의 두 설정 {grade(strong, 'two Leela, same move'):.1f}, Leela {grade(LEELA, 'two Leela, same move'):.1f}")
    moves = load("moves")
    different = np.mean([len(set(x)) for x in zip(*moves.values())])
    print(f"  AI 16개가 둔 서로 다른 수 {different:.2f}개 × 25회 = 국면당 {25 * different:.0f}회, 경기 {len(load('tournament')['games']) + len(games):,}판, 국면 {len(moves[first]):,}개")

    # 탐색을 400회로 늘린 Maia 1900이 탐색 없이 두는 가장 강한 신경망을 이기고도 몇 위로 평가하는가
    judge, best = "maia-1900", max(NETWORKS, key=points.get)
    match = np.mean(load(f"match_{judge}_400_{best}")["points"])
    legal = []
    for *_, text in load("positions"):
        b = chess.Board()
        for u in text.split():
            b.push_uci(u)
        legal.append([m.uci() for m in b.legal_moves])
    with np.load(BOARD / f"visits400_{judge}.npz") as z:
        visits = np.split(z["visits"], np.cumsum([len(x) for x in legal])[:-1])
    agreement = {x: np.mean([(v[k.index(u)] == v.max()) / (v == v.max()).sum() for u, k, v in zip(moves[x], legal, visits)]) for x in NETWORKS if x != judge}
    print(f"  {judge}(400회)가 {best}에게서 얻은 승점 {100 * match:.0f}%, 일치율로 매긴 {best}의 순위 {sum(x > agreement[best] for x in agreement.values()) + 1}위/{len(agreement)}")


# ---------------------------------------------------------------- 빔 예측

KINDS = np.tile([0, 1, 2], 8)  # 다수결, 평균 전력, 번호 중앙값


def stored_beams():
    with np.load(beam.STORE / "knn_scores.npz") as z:
        return {k: z[k] for k in z.files}


def beams():
    k = stored_beams()
    print(f"\n빔 예측: 시나리오 9개의 평균. 측정 {k['measurements'].sum():,}개")
    print(f"  최적과 1 dB 이내인 빔이 둘 이상인 측정: 시나리오마다 {100 * k['several'].min():.0f}% 이상. 1위와 2위 빔의 차이(중앙값): {k['gap'].mean():.2f} dB")
    print("  직전의 최적 빔이 다음 측정에서 계속 1위 %.0f%%, 1 dB 이내 %.0f%%" % tuple(100 * k["stays"].mean(0)))
    networks = (np.load(beam.STORE / "nn_scores.npy"), np.load(beam.STORE / "nn_condition.npy"))
    for title, data, held in (("k-최근접 이웃 24개", k["scores"], k["condition"]), ("신경망 24개", *networks)):
        table = np.array([beam.share(d) for d in data])
        low, high = beam.interval(table)
        print(f"  {title}: 쌍별 정확도 [95% 신뢰구간]")
        for c, label in enumerate(beam.RULES):
            print(f"    {label}: {table[:, c].mean():.0f} [{low[c]:.0f}, {high[c]:.0f}]")
        beam.report_condition("    명제 1의 조건이 성립하는 예측기 쌍(%), 허용 기준별", held)
        gain = table[:, 2] - table[:, 3]
        print("    평균 손실(직전 측정) − 일치(현재 측정): %+.0f [%.0f, %.0f]" % (gain.mean(), *beam.interval(gain[:, None])[:, 0]))
        print(f"    실제 손실의 차이가 0.1 dB를 넘는 쌍만, 일치(현재 측정): {np.mean([beam.share(d, 0.1)[3] for d in data]):.0f}")
    data = k["scores"]
    i, j = np.triu_indices(24, 1)
    mixed = (KINDS[i] == 2) != (KINDS[j] == 2)
    right = lambda d: np.mean(((d[i, 4] - d[j, 4]) * (d[j, 0] - d[i, 0]))[mixed & (d[i, 0] != d[j, 0])] > 0)
    print(f"  중앙값 예측기와 다른 종류의 쌍, Top-1 일치율: {100 * np.mean([[right(d) for d in x] for x in data]):.0f}%")
    extra = np.array([np.mean([d[d[:, 4].argmax(), 0] - d[:, 0].min() for d in x]) for x in data])
    print(f"  Top-1로 골랐을 때의 추가 손실: 평균 {extra.mean():.2f} dB(시나리오별 최대 {extra.max():.2f} dB)")
    m = data[8].mean(0)
    best, rank = m[:, 0].argmin(), lambda x: int((x > x[m[:, 0].argmin()]).sum()) + 1
    print(f"  시나리오 9의 실제 1위(예측기 {best + 1}번): Top-1로 {rank(m[:, 4])}위, 직전 측정의 평균 손실로 {rank(m[:, 3])}위")


# ---------------------------------------------------------------- 그림

MM = 1 / 25.4
OLD, NEW, DARK, GRAY, LIGHT, RULE = "#7B3294", "#00703C", "#222222", "#666666", "#F2F2F2", "#AAAAAA"
ORANGE, BLUE, RED = "#C8620F", "#2166AC", "#B2182B"


def set_style():
    for path in font_manager.findSystemFonts():
        if Path(path).name in ("NanumBarunGothic.ttf", "NanumBarunGothicBold.ttf"):
            font_manager.fontManager.addfont(path)
    names = set(font_manager.get_font_names())
    latin = [x for x in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if x in names][:1]
    korean = [x for x in ("NanumBarunGothic", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR") if x in names][:1]
    if not korean:
        print("한글 글꼴을 찾지 못해 그림의 한글이 깨질 수 있다. 나눔바른고딕을 설치하면 논문과 같아진다.")
    mpl.rcParams.update({"font.family": latin + korean, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.unicode_minus": True, "legend.frameon": False, "savefig.bbox": "standard",
                         "savefig.dpi": 600, "pdf.fonttype": 42})


def canvas(width, height):
    """밀리미터 단위의 그림판과, 축과 글자를 밀리미터로 놓는 함수"""
    fig = plt.figure(figsize=(width * MM, height * MM))
    axes = lambda x, y, w, h, **k: fig.add_axes([x / width, y / height, w / width, h / height], **k)
    text = lambda x, y, s, **k: fig.text(x / width, y / height, s, **{"va": "center", "ha": "left", "fontsize": 8, **k})
    line = lambda x1, x2, y, w: fig.add_artist(Line2D([x1 / width, x2 / width], [y / height] * 2, color=RULE, lw=w))
    return fig, axes, text, line


def figure1(width=83.75, height=47.0):
    """동등한 답이 둘인 문제 둘: (a) 커넥트포 국면과 한 채점기의 탐색, (b) 60 GHz 빔 측정 하나"""
    record = np.fromfile(G.POSITIONS / "connect4_random.set", np.uint8).reshape(-1, 72)[3920]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "position.set"
        record.tofile(file)
        visits = G.rows("exp1/connect4_az_7", "search", file, 100)[0].reshape(3, 7)[1]
        value = G.rows("exp1/connect4_az_7", "separate", file, 25)[0][:7]
    stones = [int(x) for x in record[:16].view("<u8")]
    has = lambda side, c, r: stones[side] >> (7 * c + r) & 1
    loss, power = value.max() - value, stored_beams()["example"]
    weaker = -10 * np.log10(power / power.max())
    others = lambda x: np.sort(x)[2]
    assert visits.argmax() == 3 and loss.argmin() == 3 and weaker.argmin() == 25 and np.argsort(weaker)[1] == 26

    fig, axes, text, line = canvas(width, height)
    text(0.3, height - 1.9, "(a) 커넥트포: 흑이 이기는 수가 둘 (가치: 승 1, 패 −1)", fontweight="bold")
    text(0.3, height - 24.9, "(b) 60 GHz 실측 빔: 최적과 거의 같은 빔이 하나 더", fontweight="bold")
    ax = axes(1.0, height - 22.4, 21.5, 18.5, xlim=(-0.6, 6.6), ylim=(-0.6, 5.6), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-0.55, -0.55), 7.1, 6.1, fc=LIGHT, ec=GRAY, lw=0.6))
    for c in range(7):
        for r in range(6):
            if has(0, c, r) or has(1, c, r):
                ax.add_patch(Circle((c, r), 0.4, fc=DARK if has(0, c, r) else "white", ec=DARK, lw=0.5 if has(0, c, r) else 0.7))
            else:
                ax.add_patch(Circle((c, r), 0.06, fc="#BBBBBB", ec="none"))
    for name, c, color in (("a", 3, ORANGE), ("b", 4, BLUE)):
        r = sum(has(0, c, k) or has(1, c, k) for k in range(6))
        ax.add_patch(Circle((c, r), 0.45, fc="white", ec=color, lw=1.3))
        ax.text(c, r - 0.04, name, ha="center", va="center", fontsize=8, fontweight="bold", color=color)
    ax = axes(9.4, 6.7, 16.2, 12.1)
    number = np.arange(20, 34)
    ax.bar(number, 100 * (power / power.max())[number - 1], color=[{26: ORANGE, 27: BLUE}.get(k, "#BDBDBD") for k in number], width=0.78)
    ax.set(ylim=(0, 124), yticks=[0, 50, 100], xticks=[20, 26, 33], xlim=(19.3, 33.7))
    ax.set_xlabel("빔 번호", labelpad=0.2, fontsize=7.5)
    ax.set_ylabel("전력 (%)", labelpad=0.8, fontsize=7.5)
    ax.tick_params(pad=1.5, labelsize=7)
    for name, x, color in (("a", 25.6, ORANGE), ("b", 27.5, BLUE)):
        ax.text(x, 101, name, ha="center", va="bottom", fontsize=8, fontweight="bold", color=color)

    def table(top, step, rows):
        for x, name, color in ((58.3, "a", ORANGE), (68.0, "b", BLUE), (78.3, "그 외", GRAY)):
            text(x, top, name, ha="center", color=color, fontweight="normal" if color == GRAY else "bold")
        for n, (name, a, b, other) in enumerate(rows, 1):
            color = OLD if name.startswith("기존") else NEW if name.startswith("제안") else DARK
            look = {"color": color, "fontweight": "normal" if color == DARK else "bold"}
            if color == OLD:
                line(28.6, width - 0.3, top - step * n + step / 2, 0.5)
            for x, s, ha in ((28.6, name, "left"), (58.3, a, "center"), (68.0, b, "center"), (78.3, other, "center")):
                text(x, top - step * n, s, ha=ha, **look)

    table(height - 5.2, 4.0, [("실제 결과", "승", "승", "패"), ("채점기의 탐색", f"{visits[3]:.0f}회", f"{visits[4]:.0f}회", f"{np.sort(visits)[-3]:.0f}회"),
                              ("기존: 일치율", "정답", "오답", "오답"), ("제안: 손실", "0", f"{loss[4]:.2f}", f"≥{others(loss):.2f}")])
    table(height - 28.9, 4.1, [("측정 전력 (dB)", "0", f"−{weaker[26]:.2f}", f"≤−{others(weaker):.2f}"), ("기존: Top-1 일치율", "정답", "오답", "오답"),
                               ("제안: 손실 (dB)", "0", f"{weaker[26]:.2f}", f"≥{others(weaker):.2f}")])
    return fig


def figure2(width=175.0, height=51.0):
    """실제 실력과 채점 결과: 체스 AI 16개(Maia 채점기)와 빔 예측기 24개(시나리오 9)"""
    agents = list(csv.DictReader(open(BOARD / "agents.csv", newline="")))
    column = lambda name: np.array([float(r[name]) for r in agents])
    share = {r["judges and rule"]: float(r["right pairs (%)"]) for r in csv.DictReader(open(BOARD / "table2.csv", newline="")) if r["agents"] == "16 agents"}
    family, points = np.array([r["family"] for r in agents]), column("points among all agents (%)")
    data = stored_beams()["scores"][8]
    m, pairs = data.mean(0), beam.share(data)
    panels = [  # 왼쪽 끝, 실제 실력, 채점 결과, 쌍별 정확도, 규칙, 채점기, 세로축(이름, 범위, 눈금), 표시(자리, 정렬)
        (10.3, points, column("four Maia, same move"), share["Maia judges, same move"], "(a)", "기존: 일치율", "채점기: Maia 신경망", ("일치율 (%)", (43.5, 76.5), (50, 60, 70)), (1.0, 0.93, "right")),
        (55.0, points, -column("four Maia, mean loss"), share["Maia judges, mean loss"], "(b)", "제안: 평균 손실", "채점기: 같은 Maia 신경망", ("평균 손실 (승점 %)", (3.65, 1.2), (3.5, 2.5, 1.5)), (1.0, 0.10, "right")),
        (99.0, m[:, 0], 100 * m[:, 4], pairs[3], "(c)", "기존: 일치율", "정답: 최적 빔 하나만", ("Top-1 일치율 (%)", (28.2, 38.2), (30, 33, 36)), (0.03, 0.85, "left")),
        (143.6, m[:, 0], -m[:, 3], pairs[2], "(d)", "제안: 평균 손실", "직전 측정으로 채점", ("평균 손실 (dB)", (2.09, 1.53), (2.0, 1.8, 1.6)), (1.0, 0.10, "right")),
    ]
    chess_look = [("Maia", "o", BLUE, 4.4), ("Leela", "s", ORANGE, 4.1), ("Stockfish", "^", DARK, 5.0)]
    beam_look = [("다수결", "o", "#4D4D4D", 4.3), ("평균 전력", "s", "#A6A6A6", 4.3), ("번호 중앙값", "^", "white", 4.3)]
    fig, axes, text, line = canvas(width, height)
    w, y0, h = 31.0, 12.6, 22.6
    for x0, truth, grade, right, letter, rule, judge, (label, limits, ticks), (x, y, ha) in panels:
        ax, board = axes(x0, y0, w, h), truth is points
        for n, (name, marker, face, size) in enumerate(chess_look if board else beam_look):
            use = family == name if board else KINDS == n
            ax.plot(truth[use], grade[use], marker, ms=size, mfc=face, mec="white" if board else DARK, mew=0.4 if board else 0.6, ls="none", zorder=3)
        ax.set(xlim=(9, 107) if board else (1.73, 1.005), xticks=[25, 50, 75, 100] if board else [1.6, 1.4, 1.2], ylim=limits, yticks=ticks)
        ax.set_xlabel("대국 승점 (%)" if board else "실제 전력 손실 (dB)", labelpad=1.2)
        ax.set_ylabel(label, labelpad=1.5)
        best, better = truth.argmax() if board else truth.argmin(), -grade if "손실" in rule else grade
        place = int((better > better[best]).sum()) + 1
        ax.plot(truth[best], grade[best], "o", ms=9.5, mfc="none", mec=RED, mew=1.1, zorder=4, clip_on=False)
        ax.text(x, y, f"실제 1위{chr(10) if ha == 'left' else ' '}→ {place}위", transform=ax.transAxes, fontsize=8, color=RED, fontweight="bold", ha=ha, va="center", linespacing=1.25)
        bold = {"fontweight": "bold", "fontsize": 8.5}
        text(x0 - 9.3, height - 7.6, letter, **bold)
        text(x0 - 4.3, height - 7.6, rule, color=OLD if rule.startswith("기존") else NEW, **bold)
        text(x0 + w, height - 7.6, f"쌍의 {right:.0f}%", ha="right", color=OLD if rule.startswith("기존") else NEW, **bold)
        text(x0 - 4.3, height - 11.4, judge, fontsize=7.5, color=GRAY)
    for first, last, left, title, look in ((0, 1, 1.0, "체스 AI 16개 (실력: 12,000판의 승점)", chess_look), (2, 3, 89.7, "60 GHz 빔 예측기 24개 (실력: 실측 전력 손실)", beam_look)):
        end = panels[last][0] + w
        text((left + end) / 2, height - 2.1, title, ha="center", fontweight="bold", fontsize=8.5)
        line(left, end, height - 4.5, 0.6)
        edge = {"mec": "white", "mew": 0.4} if first == 0 else {"mec": DARK, "mew": 0.6}
        handles = [Line2D([], [], ls="none", marker=marker, ms=size, mfc=face, label=name, **edge) for name, marker, face, size in look]
        fig.legend(handles=handles, fontsize=7.5, ncol=3, loc="center", bbox_to_anchor=((panels[first][0] + end) / 2 / width, 1.8 / height), handletextpad=0.1, columnspacing=1.6, borderaxespad=0)
    return fig


if __name__ == "__main__":
    endgames()
    full_board()
    beams()
    if "numbers" not in sys.argv[1:]:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Rectangle

        import two_games as G

        set_style()
        for name, draw in (("fig1", figure1), ("fig2", figure2)):
            fig = draw()
            for kind in ("png", "pdf"):
                fig.savefig(REPO / "figures" / f"kics2027_{name}.{kind}")
            plt.close(fig)
        print("\n그림: figures/kics2027_fig1, kics2027_fig2(png, pdf)")

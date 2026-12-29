"""KICS 2027 동계종합학술발표회 학부논문의 체스 숫자를 출력하고, 그림 1–3을 figures/에 그린다.

저장된 탐색 결과를 읽으므로 1분 안팎이면 끝난다. 그림 1(a)는 탐색 한 번을 다시 하므로 gcc가 필요하다.
보드게임 숫자는 own_search.py, entropy.py, remedies.py가 출력한다.

  python code/kics2027.py
"""

import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle
from scipy import stats

import chess_results as R
import two_games as G
from chess_results import FOUR_MAIA, IS_LEELA, LEELA, MAIA, NETWORKS, gap, interval, lead, load_table, pairs, same_move, separate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures"
TOP = NETWORKS.index("lc0-591226")  # 실제 정답률 1위인 신경망
A, B, C = (R.Set(x) for x in "ABC")  # A: 1차 국면, B: 새로운 국면, C: 추가 국면(Stockfish)


# ---------------------------------------------------------------- 숫자
def rank(score):
    return int((score > score[TOP]).sum()) + 1


def rho(score, S):
    return stats.spearmanr(score.mean(1), S.accuracy.mean(1)).statistic


def share(score, S, use=None):
    """쌍별 정확도: 실제 정답률이 다른 모든 신경망 쌍 가운데 그 순서를 맞힌 비율. use: 쓸 국면(없으면 전부)"""
    right, total = pairs(score, S, S.all if use is None else use, every=True)
    return f"{100 * right / total:.1f}% ({right}/{total})"


def bootstrap(S, score, n=10_000):
    """쌍별 정확도와 순위상관의 95% 신뢰구간: 신경망을 고정하고 국면을 다시 뽑는다"""
    rng, N, (i, j) = np.random.default_rng(0), score.shape[1], np.triu_indices(len(NETWORKS), 1)
    out = []
    for _ in range(n):
        k = rng.integers(0, N, N)
        t, s = S.accuracy[:, k].mean(1), score[:, k].mean(1)
        true, seen = t[i] - t[j], s[i] - s[j]
        use = np.abs(true) > 1e-9
        out.append((100 * np.mean(seen[use] * true[use] > 0), stats.spearmanr(s, t).statistic))
    low, high = np.percentile(out, [2.5, 97.5], axis=0)
    return f"쌍 [{low[0]:.0f}, {high[0]:.0f}]%, 순위상관 [{low[1]:.2f}, {high[1]:.2f}]"


def judge_accuracy(S, judges):
    table = load_table(f"visits100_{S.name}", S.positions)
    return [100 * np.mean([same_move(n)[r == r.max()].sum() for n, r in zip(table[x], S.results)]) for x in judges]


def played_only(S, judges=FOUR_MAIA, name="separate25_B"):
    """둔 수만 탐색할 때의 점수: 최선의 가치 대신, 모든 채점기가 채점하는 신경망들의 평균을 기준으로 삼는다"""
    tables, common, out = load_table(name, S.positions), [x not in judges for x in NETWORKS], []
    for x in judges:
        v = S.score(tables[x])
        v -= v[common].mean(0)
        v[NETWORKS.index(x)] = np.nan
        out.append(v)
    return np.nanmean(out, 0)


def part(score, use):
    """일부 신경망만 쓸 때의 쌍별 정확도(%)"""
    x, t = score.mean(1)[use], B.accuracy.mean(1)[use]
    return 100 * np.mean([(x[a] - x[b]) * (t[a] - t[b]) > 1e-12 for a in range(len(x)) for b in range(a) if t[a] != t[b]])


def numbers(same, tolerance, loss):
    print("정답이 둘 이상인 국면: 1차 %.0f%%, 새로운 %.0f%%" % (100 * (A.right > 1).mean(), 100 * (B.right > 1).mean()))
    print("\n[새로운 국면] Maia 채점기 4개의 정답률(%):", np.round(judge_accuracy(B, FOUR_MAIA), 2))
    assert int(B.accuracy.mean(1).argmax()) == TOP
    print("실제 정답률 1위 %s %.2f%%: 일치 채점 %.1f점으로 %d위, 평균 손실로 %d위"
          % (NETWORKS[TOP], 100 * B.accuracy.mean(1)[TOP], 100 * same.mean(1)[TOP], rank(same.mean(1)), rank(loss.mean(1))))
    for x in FOUR_MAIA:
        s = B.judged("visits100_B", same_move, [x]).mean(1)
        print(f"  채점기 {x} 하나만: 나머지 12개 중 {int(np.nansum(s > s[TOP])) + 1}위")
    for name, use in (("정답이 하나뿐인", B.right == 1), ("정답이 둘 이상인", B.right > 1), ("최선이 무승부인(논문에는 없음)", B.drawn)):
        s, t = same[:, use].mean(1), B.accuracy[:, use].mean(1)
        print(f"  {name} 국면 {use.sum():,}개: 일치 채점 {100 * s[TOP]:.1f}점으로 {rank(s)}위, 실제 정답률 {100 * t[TOP]:.2f}%로 {rank(t)}위")
    for name, s in (("일치 채점", same), ("+개별 탐색", tolerance), ("+평균 손실", loss)):
        print(f"  {name}: 쌍별 정확도 {share(s, B)}, 순위상관 {rho(s, B):.2f}, 95% 신뢰구간 {bootstrap(B, s)}")
    print("평균 손실이 순서를 틀린 쌍:")
    t, s = B.accuracy.mean(1), loss.mean(1)
    for a, b in combinations(range(len(NETWORKS)), 2):
        if t[a] != t[b] and (s[a] - s[b]) * (t[a] - t[b]) <= 0:
            print(f"  {NETWORKS[a]}와 {NETWORKS[b]}: 정답률 차이 {100 * abs(t[a] - t[b]):.2f}%p")
    right = B.accuracy == 1
    print("손실: 정답 %.3f, 오답 %.2f" % (-np.nanmean(loss[right]), -np.nanmean(loss[~right])))
    distinct = np.mean([len({row[k] for row in B.chosen}) for k in range(len(B.results))])
    print("신경망 13개가 둔 서로 다른 수 %.2f개 × 25회 = %.1f회, 둔 수만 탐색한 쌍별 정확도 %s" % (distinct, 25 * distinct, share(played_only(B), B)))
    others = lambda x: np.array(NETWORKS) != x
    print("채점기를 하나만 쓸 때:", ", ".join(f"{part(B.judged('visits100_B', same_move, [x]), others(x)):.0f}% → {part(separate(B, [x])[1], others(x)):.0f}%" for x in FOUR_MAIA))
    print("1위 신경망을 뺄 때: %.0f%% → %.0f%%" % (part(same, others(NETWORKS[TOP])), part(loss, others(NETWORKS[TOP]))))
    leela = B.judged("visits100_B", same_move, LEELA)
    leela_loss = played_only(B, LEELA, "separate25_B_played")
    print("채점기를 Leela 4개로 바꿀 때(둔 수만 탐색): %s → %s, 실제 1위는 일치 채점으로 %d위, 평균 손실로 %d위"
          % (share(leela, B), share(leela_loss, B), rank(leela.mean(1)), rank(leela_loss.mean(1))))

    print("\n[이길 수 있는 국면에서 Stockfish와 둔 120판] 승수 | 승리를 한 번도 놓치지 않은 판 | 그중 끝내지 못한 판")
    games = R.read("games_won")
    wins = [sum(r["network"] == x and r["result"] == "win" for r in games) for x in NETWORKS]
    kept = [[r["result"] for r in games if r["network"] == x and not r["first lost at move"]] for x in NETWORKS]
    for x, w, k in sorted(zip(NETWORKS, wins, kept), key=lambda row: -len(row[2])):
        print(f"  {x:10} {w:3} | {len(k):3} | {len(k) - k.count('win'):2}")
    top = kept[TOP]
    print("  실제 1위가 끝내지 못한 판:", ", ".join(f"{k} {top.count(k)}" for k in ("repeat", "fifty", "unfinished")))
    for name, scores in (("새로운", (B.accuracy, same, loss)), ("1차", (A.accuracy, A.judged("visits100_A", same_move), separate(A, FOUR_MAIA)[1]))):
        print(f"  {name} 국면의 점수와 승수의 순위상관(논문에는 없음): 정답률 %.2f, 일치 채점 %.2f, 평균 손실 %.2f"
              % tuple(stats.spearmanr(s.mean(1), wins).statistic for s in scores))

    print("\n[1차 국면과 추가 국면]")
    engine = {S.name: R.stockfish(S) for S in (A, C)}
    four, leela = A.judged("visits100_A", same_move), A.judged("visits100_A", same_move, LEELA)
    for name, s, S in (("Leela 채점기, 1차", leela, A), ("Stockfish의 최선 수, 1차", engine["A"]["best"], A), ("Stockfish의 최선 수, 추가", engine["C"]["best"], C)):
        print(f"  {name}: 실제 1위를 {rank(s.mean(1))}위로 평가, Leela − Maia {gap(s, S.all)}")
    for name, S in (("1차", A), ("추가", C)):
        x = engine[S.name]
        print(f"  최선이 무승부인 {name} 국면 {S.drawn.sum()}개, Stockfish(최선 수의 정답률 {100 * x['right']:.1f}%): "
              f"일치 {share(x['best'], S, S.drawn)}, 손실 {share(x['loss'], S, S.drawn)}")
    print("  최선이 무승부인 국면, 10,000회: Leela − Maia", gap(A.judged("visits10000_A", same_move), A.drawn), "실제", gap(A.accuracy, A.drawn))
    print("  일치 채점 100회", share(four, A), "| 500회", share(A.judged("visits500_A", same_move), A))
    print("  선호를 없앤 탐색(Maia 9개, 같은 수, 100회): Leela − Maia", gap(A.judged("visits100_A_equal", same_move, MAIA), A.all), "실제", gap(A.accuracy, A.all))

    print("\n표 1(일치 채점 | +개별 탐색 | +평균 손실)")
    table = [("Maia 4개, 새로운 국면", B, same, tolerance, loss), ("Maia 4개, 1차 국면", A, four, *separate(A, FOUR_MAIA)),
             ("Leela 4개, 1차 국면", A, leela, *separate(A, LEELA))]
    table += [(f"Stockfish 19, {n}", S, *(engine[S.name][k] for k in ("best", "tolerance", "loss"))) for n, S in (("1차 국면", A), ("추가 국면(표에는 없음)", C))]
    for name, S, *scores in table:
        print(f"  {name}:", " | ".join(share(s, S) for s in scores), f"| 실제 1위는 {rank(scores[0].mean(1))}위 → {rank(scores[-1].mean(1))}위")


# ---------------------------------------------------------------- 그림
CM = 1 / 2.54
MAIA_COLOR, LEELA_COLOR, DARK, GRAY = "#2166AC", "#C8620F", "#222222", "#6B6B6B"
OLD, NEW = "#7B3294", "#00783C"  # 일치 채점, 제안 기법
SMALL, LARGE = 8.5, 9  # 그림 2, 3의 글자 크기(pt): 눈금과 범례, 축 제목. 본문은 9pt


def set_style():
    for path in font_manager.findSystemFonts():
        if Path(path).name in ("NanumBarunGothic.ttf", "NanumBarunGothicBold.ttf"):
            font_manager.fontManager.addfont(path)
    names = set(font_manager.get_font_names())
    latin = [x for x in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if x in names][:1]
    korean = [x for x in ("NanumBarunGothic", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR") if x in names][:1]
    if not korean:
        print("한글 글꼴을 찾지 못해 그림의 한글이 깨질 수 있다. 나눔바른고딕을 설치하면 논문과 같아진다.")
    mpl.rcParams.update({"font.family": latin + korean, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.unicode_minus": True, "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42})


def save(fig, name):
    for kind in ("png", "pdf"):
        fig.savefig(OUT / f"kics2027_{name}.{kind}")


def example(fig, x0, width, bottom, height):
    """그림 1(a): 이기는 수가 둘인 커넥트포 국면(저장소의 fig1_position과 같은 국면)과 한 채점기의 탐색"""
    judge = "exp1/connect4_az_7"
    record = np.fromfile(REPO / "data/positions/connect4_random.set", np.uint8).reshape(-1, 72)[3920]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "position.set"
        record.tofile(file)
        prior, visits, _ = G.rows(judge, "search", file, 100)[0].reshape(3, 7)
        value = np.ravel(G.rows(judge, "separate", file, 100)[0])[:7]
    columns = (3, 4)  # a, b
    stones = [int(x) for x in record[:16].view("<u8")]
    has = lambda side, c, r: stones[side] >> (7 * c + r) & 1
    W, H = fig.get_size_inches()
    board = 0.44 * width
    tall = board * W / H * 6 / 7
    ax = fig.add_axes([x0, bottom + (height - tall) / 2 - 0.005, board, tall], xlim=(-0.6, 6.6), ylim=(-0.6, 5.6), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-0.55, -0.55), 7.1, 6.1, fc="#F3F3F3", ec=GRAY, lw=0.6))
    for c in range(7):
        for r in range(6):
            if has(0, c, r) or has(1, c, r):
                ax.add_patch(Circle((c, r), 0.4, fc=DARK if has(0, c, r) else "white", ec=DARK, lw=0.6 if has(0, c, r) else 0.7))
            else:
                ax.add_patch(Circle((c, r), 0.06, fc="#BBBBBB", ec="none"))
    for name, c in zip("ab", columns):
        r = sum(has(0, c, k) or has(1, c, k) for k in range(6))
        ax.add_patch(Circle((c, r), 0.44, fc="#FFF3B0", ec=DARK, lw=1.0))
        ax.text(c, r - 0.03, name, ha="center", va="center", fontsize=8, fontweight="bold")
    ax = fig.add_axes([x0 + board + 0.012, bottom, width - board - 0.012, height], xlim=(0, 1), ylim=(0, 7))
    ax.axis("off")
    each = lambda form, x: [form(x[c]) for c in columns]
    best = max(value[c] for c in columns)
    table = [("", "a", "b", DARK, True), ("실제 결과", "승", "승", DARK, False),
             ("신경망의 선호", *each(lambda v: f"{100 * v:.0f}%", prior), DARK, False), ("탐색 100회", *each(lambda v: f"{v:.0f}회", visits), DARK, False),
             ("기존: 일치 채점", *each(lambda v: "정답" if v == visits.max() else "오답", visits), OLD, True),
             ("개별 탐색의 가치", *each(lambda v: f"{v:.2f}", value), DARK, False),
             ("제안: 손실", *each(lambda v: "0" if v == best else f"{best - v:.2f}", value), NEW, True)]
    print("\n그림 1(a):", "; ".join(f"{name} {a}, {b}" for name, a, b, *_ in table[2:]))
    for i, (name, a, b, color, bold) in enumerate(table):
        style = dict(va="center", fontsize=7.5, color=color, fontweight="bold" if bold else "normal")
        for x, text, side in ((0.0, name, "left"), (0.69, a, "center"), (0.92, b, "center")):
            ax.text(x, 6.5 - i, text, ha=side, **style)
    for y in (6.0, 3.0, 2.0, 1.0):
        ax.plot([0, 1], [y, y], color="#BBBBBB", lw=0.5, clip_on=False)


def scatter(ax, x, y):
    ax.plot(x[~IS_LEELA], y[~IS_LEELA], "o", ms=4.4, mfc=MAIA_COLOR, mec="white", mew=0.4, zorder=3)
    ax.plot(x[IS_LEELA], y[IS_LEELA], "D", ms=4.6, mfc=LEELA_COLOR, mec="white", mew=0.4, zorder=4)
    ax.set_xlim(94.4, 100.1)
    ax.set_xticks([95, 96, 97, 98, 99, 100])
    ax.set_xlabel("실제 정답률 (%)", labelpad=1.5)


def figure1(same, loss):
    fig = plt.figure(figsize=(17.4 * CM, 4.75 * CM))
    bottom, height = 0.205, 0.665
    example(fig, 0.004, 0.375, 0.10, 0.79)
    true, score, lost = 100 * B.accuracy.mean(1), 100 * same.mean(1), -loss.mean(1)
    note = dict(fontsize=7.5, va="center", ha="right", fontweight="bold", color=LEELA_COLOR,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=LEELA_COLOR, shrinkA=1, shrinkB=3))
    ax = fig.add_axes([0.449, bottom, 0.217, height])
    scatter(ax, true, score)
    ax.set_ylim(38, 75)
    ax.set_yticks([40, 50, 60, 70])
    ax.set_ylabel("일치 채점 점수 (%)", labelpad=1.5)
    ax.annotate(f"실제 1위 → {rank(score)}위", (true[TOP], score[TOP]), xytext=(100.05, 49.3), **note)
    ax.text(96.55, 69.0, "Maia 9개", color=MAIA_COLOR, fontsize=7.5, va="center")
    ax.text(96.75, 60.6, "Leela 4개", color=LEELA_COLOR, fontsize=7.5, va="center")
    ax.text(100.05, 73.6, f"순위상관 \u2212{abs(rho(same, B)):.2f}", ha="right", va="center", fontsize=8, fontweight="bold", color=OLD)
    ax = fig.add_axes([0.774, bottom, 0.212, height])
    scatter(ax, true, lost)
    ax.set_ylim(0.0715, 0.0345)
    ax.set_yticks([0.04, 0.05, 0.06, 0.07])
    ax.set_ylabel("평균 손실 (위쪽이 우수)", labelpad=2.5)
    ax.annotate(f"실제 1위 → {rank(-lost)}위", (true[TOP], lost[TOP]), xytext=(100.05, 0.0535), **note)
    ax.text(94.55, 0.0362, f"순위상관 {rho(loss, B):.2f}", ha="left", va="center", fontsize=8, fontweight="bold", color=NEW)
    for x, letter, title, color in ((0.004, "(a)", "같은 정답, 두 가지 채점(커넥트포, 흑 차례)", DARK),
                                    (0.400, "(b)", "기존: 일치 채점", OLD), (0.708, "(c)", "제안: 개별 탐색 + 평균 손실", NEW)):
        fig.text(x, 0.955, letter, fontsize=8.5, va="center", ha="left", fontweight="bold")
        fig.text(x + 0.031, 0.955, title, fontsize=8.5, va="center", ha="left", color=color, fontweight="bold")
    save(fig, "fig1")


def figure2(same, loss):
    groups = [("1", 1, 1), ("2–3", 2, 3), ("4–8", 4, 8), ("9 이상", 9, 99)]
    uses = [(B.right >= low) & (B.right <= high) for _, low, high in groups]
    fig = plt.figure(figsize=(8.3 * CM, 4.0 * CM))
    ax = fig.add_axes([0.155, 0.33, 0.835, 0.65])
    ax.tick_params(labelsize=SMALL)
    ax.axhspan(-31, 0, color="#F0F0F0", lw=0, zorder=0)
    ax.axhline(0, color=GRAY, lw=0.6, zorder=1)
    print("\n그림 2: Leela − Maia [95% 신뢰구간], 정답의 개수 1, 2–3, 4–8, 9 이상")
    for score, label, style, shift in ((B.accuracy, "실제 차이", dict(fmt="D-", color=DARK, ms=4.2), -0.10),
                                       (same, "일치 채점이 본 차이", dict(fmt="o-", color=OLD, ms=4.8), 0.0),
                                       (loss, "평균 손실의 차이(×\u2212100)", dict(fmt="s--", color=NEW, ms=4.2, mfc="white"), 0.10)):
        y = np.array([interval(lead(score, use)) for use in uses])
        print(f"  {label}:", ", ".join("%+.1f [%+.1f, %+.1f]" % tuple(v) for v in y))
        ax.errorbar(np.arange(4) + shift, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], lw=1.1, elinewidth=0.8, capsize=0, label=label, zorder=3, mew=0.9, **style)
    ax.set_xticks(range(4), [f"{g[0]}\n({use.sum():,})" for g, use in zip(groups, uses)])
    ax.set_xlim(-0.4, 3.35)
    ax.set_ylim(-29.5, 12)
    ax.set_yticks([-20, -10, 0, 10])
    ax.set_xlabel("정답의 개수 (괄호 안은 국면 수)", labelpad=1.5, fontsize=LARGE)
    ax.set_ylabel("Leela \u2212 Maia (%p)", labelpad=1, fontsize=SMALL)
    ax.text(-0.30, -26.6, "회색: 순서가 뒤집힌 영역", fontsize=8, color=GRAY, va="center")
    ax.legend(loc="lower left", bbox_to_anchor=(0.012, 0.10), fontsize=8, handlelength=1.9, labelspacing=0.3, borderaxespad=0.1)
    save(fig, "fig2")


def figure3():
    """엔트로피 계수만 다른 PPO 신경망(게임당 45개)의 자기 탐색 점수와 실제 정답률"""
    table = G.read_csv("entropy.csv")
    fig = plt.figure(figsize=(8.3 * CM, 3.35 * CM))
    print("\n그림 3: 자기 탐색 점수의 순위상관")
    for x0, game, title in ((0.115, "connect4", "커넥트포"), (0.585, "othello", "오셀로")):
        top, true, own = np.array([[float(r[k]) for k in ("top probability", "accuracy", "own search 100")] for r in table if r["game"] == game]).T
        print(f"  {title}({len(top)}개): 확신과 {stats.spearmanr(own, top).statistic:.2f}, 정답률과 {stats.spearmanr(own, true).statistic:.2f}")
        ax = fig.add_axes([x0, 0.31, 0.405, 0.55])
        ax.tick_params(labelsize=SMALL)
        ax.plot(top, own, "o", ms=3.6, mfc=OLD, mec="white", mew=0.3, zorder=4, label="자기 탐색 점수")
        ax.plot(top, true, "D", ms=3.0, mfc=DARK, mec="white", mew=0.3, zorder=3, label="실제 정답률")
        ax.set_xlim(30, 94)
        ax.set_xticks([40, 60, 80])
        ax.set_ylim(63, 90)
        ax.set_yticks([65, 75, 85])
        ax.set_title(title, fontsize=LARGE, pad=2.5, fontweight="bold")
        if game == "connect4":
            ax.set_ylabel("%", labelpad=0, rotation=0, y=0.92, fontsize=SMALL)
            ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.05), fontsize=SMALL, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
        else:
            ax.set_yticklabels([])
    fig.text(0.55, 0.065, "정책이 한 수에 준 평균 확률, 즉 확신 (%)", ha="center", va="center", fontsize=LARGE)
    save(fig, "fig3")


if __name__ == "__main__":
    same = B.judged("visits100_B", same_move)
    tolerance, loss = separate(B, FOUR_MAIA)
    numbers(same, tolerance, loss)
    set_style()
    figure1(same, loss)
    figure2(same, loss)
    figure3()
    print("\n그림 1–3을 figures/에 저장했다.")

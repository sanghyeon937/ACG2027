"""실측 60 GHz 빔 예측에서 채점 규칙 비교: KICS 2027 논문의 표 1, 그림 1(b), 그림 2(c)와 (d), Ⅱ장 4절.

DeepSense 6G 시나리오 1–9(기지국 빔 64개의 수신 전력과 차량의 GPS 위치, 측정 22,828개)를 쓴다. 데이터는 이 저장소에
들어 있지 않으므로 먼저 받는다(CC BY-NC-SA 4.0, J. Morais et al., ICC 2023).

  git clone --depth 1 https://github.com/jmoraispk/Position-Beam-Prediction
  python code/beam_prediction.py Position-Beam-Prediction/Gathered_data_DEV   # 1분 안팎

모든 예측기의 점수와 그림 1(b)의 측정 하나를 data/beam/knn_scores.npz에 저장한다. kics2027.py가 이 파일을 읽으므로,
데이터를 받지 않아도 논문의 숫자와 그림을 다시 만들 수 있다.

예측기: 차량의 위치만 보고 빔을 고르는 k-최근접 이웃 24개. 가까운 학습 측정 K개(3–80, 8가지)에서
  다수결(최적 빔으로 가장 자주 나온 빔), 평균 전력(평균 수신 전력이 가장 큰 빔), 중앙값(최적 빔 번호의 중앙값)을 고른다.
실제 순위: 시험 측정에서 최적 빔보다 잃은 수신 전력(dB)의 평균.
채점 규칙: 최적 빔 하나만 인정하는 일치율(Top-1)과, 최적 빔과 1 dB 이내를 모두 정답으로 본 비율(3GPP TR 38.843의 허용 기준).
  평균 손실을 같은 측정으로 재면 실제 순위와 정의상 같으므로, 같은 주행의 직전 측정으로 채점한 일치율, 1 dB 이내, 평균 손실도 비교한다.
명제 1의 조건: 최적 빔과 1 dB 이내인 빔을 정답으로 보면 Top-1의 채점기는 틀리지 않는다. 두 예측기가 서로 다른 정답을 낸 비율이
  정답률의 차이보다 큰 쌍을 센다. 허용 기준을 0.5 dB와 2 dB로 바꾸어도 센다.
사전 기준 없이 나중에 더한 사후 확인이다.
"""

import sys
from pathlib import Path

import numpy as np

SCENARIOS, KS, TOLERANCE, TRAIN = range(1, 10), (3, 5, 8, 13, 20, 30, 50, 80), 1.0, 0.6
TOLERANCES = (0.5, TOLERANCE, 2.0)  # 명제 1의 조건을 확인하는 허용 기준(dB)
STORE = Path(__file__).resolve().parent.parent / "data" / "beam"
EXAMPLE = 1011  # 그림 1(b)에 쓴 시나리오 1의 측정
RULES = ("직전 측정, 일치", "직전 측정, 1 dB 이내", "직전 측정, 평균 손실", "현재 측정, 일치", "현재 측정, 1 dB 이내")


def load(folder, s):
    """수신 전력(측정 × 빔 64개), 위치(위도, 경도), 주행 번호"""
    read = lambda name: [np.load(f, allow_pickle=False) for f in sorted(Path(folder).glob(f"scenario{s}_{name}_1-*.npy"))]
    return read("unit1_pwr_60ghz")[0], (read("unit2_loc_cal") or read("unit2_loc"))[0], read("seq_index")[0]


def split(drive, seed, by_drive):
    rng = np.random.default_rng(seed)
    if by_drive:  # 학습에 쓴 주행은 시험에 쓰지 않는다
        order = rng.permutation(np.unique(drive))
        train = np.isin(drive, order[: round(TRAIN * len(order))])
        return np.where(train)[0], np.where(~train)[0]
    order = rng.permutation(len(drive))
    return order[: int(TRAIN * len(order))], order[int(TRAIN * len(order)):]


def neighbours(x, power, train, test):
    """k-최근접 이웃 예측기 24개가 고른 빔"""
    best = power.argmax(1)
    distance = ((x[test][:, None] - x[train][None]) ** 2).sum(2)
    near = np.argsort(distance, 1, kind="stable")[:, : max(KS)]
    label, relative = best[train][near], (power[train] / power[train].max(1, keepdims=True))[near]
    row, out = np.arange(len(test)), []
    for k in KS:
        votes, first = np.zeros((len(test), power.shape[1])), np.full((len(test), power.shape[1]), 1e9)
        np.add.at(votes, (row[:, None], label[:, :k]), 1)
        for j in range(k - 1, -1, -1):
            first[row, label[:, j]] = j  # 표가 같으면 더 가까운 이웃의 빔
        out += [(votes - 1e-6 * first).argmax(1), relative[:, :k].mean(1).argmax(1), np.rint(np.median(label[:, :k], 1)).astype(int)]
    return out


def grade(now, before, chosen):
    """실제 손실의 평균과, 다섯 규칙의 점수(클수록 좋다)"""
    row = np.arange(len(now))
    lost = lambda p: 10 * np.log10(p.max(1) / p[row, chosen])
    a, b = lost(now), lost(before)
    return [a.mean(), (b == 0).mean(), (b <= TOLERANCE).mean(), -b.mean(), (a == 0).mean(), (a <= TOLERANCE).mean()]


def condition(now, chosen):
    """허용 기준마다, 명제 1의 조건 d > δ가 성립하는 예측기 쌍의 비율(정답률이 다른 쌍 가운데)
    d: 두 예측기가 서로 다른 정답을 낸 측정의 수, δ: 두 예측기가 맞힌 측정 수의 차이"""
    row, (i, j) = np.arange(len(now)), np.triu_indices(len(chosen), 1)
    lost = np.array([10 * np.log10(now.max(1) / now[row, c]) for c in chosen])
    other, out = np.array([chosen[a] != chosen[b] for a, b in zip(i, j)]), []
    for tolerance in TOLERANCES:
        right = lost <= tolerance
        count = right.sum(1)
        apart, different = np.abs(count[i] - count[j]), (right[i] & right[j] & other).sum(1)
        out.append((different > apart)[apart > 0].mean())
    return out


def pairs(score, loss, clear=0.0):
    """예측기 쌍 가운데 실제 손실의 순서를 맞힌 비율(%)"""
    i, j = np.triu_indices(len(score), 1)
    true = loss[j] - loss[i]
    use = np.abs(true) > clear
    return 100 * np.mean(((score[i] - score[j]) * true)[use] > 0)


def run(folder, s, seeds, by_drive=False):
    """나눔 × 예측기 × (실제 손실, 규칙 다섯 개의 점수)와, 나눔 × 허용 기준의 명제 1이 성립하는 쌍의 비율"""
    power, place, drive = load(folder, s)
    follows = np.r_[False, drive[1:] == drive[:-1]]  # 같은 주행에 직전 측정이 있는 측정만 채점한다
    scores, held = [], []
    for seed in range(seeds):
        train, test = split(drive, 1000 * s + seed, by_drive)
        low, high = place[train].min(0), place[train].max(0)
        x = (place - low) / (high - low)
        test = test[follows[test]]
        chosen = neighbours(x, power, train, test)
        scores.append([grade(power[test], power[test - 1], c) for c in chosen])
        held.append(condition(power[test], chosen))
    return np.array(scores), np.array(held)


def share(data, clear=0.0):
    return np.mean([[pairs(d[:, c], d[:, 0], clear) for c in range(1, 6)] for d in data], 0)


def interval(values, n=10_000):
    """시나리오 아홉 개를 다시 뽑은 95% 신뢰구간"""
    rng = np.random.default_rng(0)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean(0) for _ in range(n)])
    return np.percentile(means, [2.5, 97.5], axis=0)


def report(title, data, clear=0.0):
    table = np.array([share(d, clear) for d in data])
    low, high = interval(table)
    print(f"\n{title}\n  " + " | ".join(RULES))
    for s, row in zip(SCENARIOS, table):
        print(f"  시나리오 {s}: " + " | ".join(f"{x:.0f}" for x in row))
    print("  평균: " + " | ".join(f"{m:.0f} [{a:.0f}, {b:.0f}]" for m, a, b in zip(table.mean(0), low, high)))
    gain = table[:, 2] - table[:, 0]
    print(f"  평균 손실 − 일치(직전 측정): {gain.mean():+.0f} [{', '.join('%+.0f' % x for x in interval(gain[:, None])[:, 0])}], {(gain > 0).sum()}/9 시나리오에서 양수")
    return table


def report_condition(title, held):
    table = 100 * np.array([h.mean(0) for h in held])
    low, high = interval(table)
    print(f"{title}: " + " | ".join(f"{t:g} dB {m:.1f} [{a:.0f}, {b:.0f}]" for t, m, a, b in zip(TOLERANCES, table.mean(0), low, high)))


def main():
    folder = sys.argv[1]
    print("시나리오: 측정 수, 최적과 1 dB 이내인 빔이 둘 이상인 비율과 그 평균 개수(잡음을 뺀 값), 직전 최적 빔이 지금도 최적인 비율과 1 dB 이내인 비율")
    counts, several, gap, stays = [], [], [], []
    for s in SCENARIOS:
        power, _, drive = load(folder, s)
        counts.append(len(power))
        near = lambda p: (10 * np.log10(p / p.max(1, keepdims=True)) >= -TOLERANCE).sum(1)
        a, b = near(power), near(np.maximum(power - power.min(1).mean(), 1e-12))
        several.append((a > 1).mean())
        ranked = np.sort(power, 1)
        gap.append(np.median(10 * np.log10(ranked[:, -1] / ranked[:, -2])))
        k = np.where(drive[1:] == drive[:-1])[0] + 1
        before = power[k - 1].argmax(1)
        lost = 10 * np.log10(power[k].max(1) / power[k, before])
        stays.append([(lost == 0).mean(), (lost <= TOLERANCE).mean()])
        print(f"  {s}: {len(power):,}, {100 * (a > 1).mean():.0f}%, {a.mean():.1f}개({100 * (b > 1).mean():.0f}%, {b.mean():.1f}개), {100 * (lost == 0).mean():.0f}%, {100 * (lost <= TOLERANCE).mean():.0f}%")
    print(f"  모두 {sum(counts):,}개")

    print("  1위와 2위 빔의 전력 차이(중앙값): 시나리오별 " + ", ".join(f"{x:.2f}" for x in gap) + f" dB, 평균 {np.mean(gap):.2f} dB")
    print("  직전의 최적 빔이 지금도 최적인 비율과 1 dB 이내인 비율의 평균: %.0f%%, %.0f%%" % tuple(100 * np.mean(stays, 0)))

    data, held = zip(*(run(folder, s, 20) for s in SCENARIOS))
    STORE.mkdir(exist_ok=True)
    np.savez_compressed(STORE / "knn_scores.npz", scores=np.array(data), measurements=counts, several=several, gap=gap, stays=stays,
                        condition=np.array(held), example=load(folder, 1)[0][EXAMPLE])
    report_condition("\n명제 1의 조건이 성립하는 예측기 쌍(%)", held)
    report("논문의 숫자: 실제 손실의 순서를 맞힌 예측기 쌍(%), 학습과 시험을 무작위로 나눔 20회", data)
    report("실제 손실의 차이가 0.1 dB를 넘는 쌍만", data, 0.1)
    data, held = zip(*(run(folder, s, 20, by_drive=True) for s in SCENARIOS))
    report("주행 단위로 나눔 20회", data)
    report_condition("  명제 1의 조건이 성립하는 예측기 쌍(%)", held)


if __name__ == "__main__":
    main()

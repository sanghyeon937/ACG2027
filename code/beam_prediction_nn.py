"""실측 60 GHz 빔 예측의 추가 확인: 예측기를 k-최근접 이웃 대신 신경망 24개로 바꾸어도 채점 규칙의 차이가 나타나는가?

beam_prediction.py와 같은 데이터, 같은 학습/시험 나눔, 같은 채점 규칙을 쓴다. 예측기만 바꾼다.
  신경망: 차량 위치(2차원) -> 은닉층 2개(ReLU, 폭 32 또는 128) -> 출력, Adam(학습률 0.003), 배치 256
  학습 목표 3가지: 분류(최적 빔 번호, 교차 엔트로피), 전력 회귀(빔 64개의 상대 전력, 제곱 오차; 가장 큰 빔을 고름),
                   번호 회귀(최적 빔 번호를 하나의 수로, 제곱 오차; 반올림)
  학습량 4가지: 20, 60, 180, 540 에폭.  3 x 2 x 4 = 24개
numpy만 쓴다. 사전 기준 없이 더한 사후 확인이다. 점수를 data/beam/nn_scores.npy에,
명제 1의 조건이 성립하는 예측기 쌍의 비율을 nn_condition.npy에 저장한다.

  python code/beam_prediction_nn.py Position-Beam-Prediction/Gathered_data_DEV [나눔 횟수, 기본 5] [프로세스 수, 기본 2]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import beam_prediction as B

EPOCHS, WIDTHS, KINDS = (20, 60, 180, 540), (32, 128), ("분류", "전력 회귀", "번호 회귀")
BEAMS, BATCH, RATE = 64, 256, 3e-3


def train(x, target, kind, width, seed):
    """정해진 에폭마다 그때의 가중치를 돌려준다"""
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], width, width, BEAMS if kind != "번호 회귀" else 1]
    w = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
    b = [np.zeros(n, np.float32) for n in sizes[1:]]
    if kind != "분류":
        b[-1] = target.mean(0).astype(np.float32) * np.ones(sizes[-1], np.float32)
    p = w + b
    m, v, t, out = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p], 0, {}
    for epoch in range(1, max(EPOCHS) + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            k = order[start : start + BATCH]
            h = [x[k]]
            for i in range(3):
                z = h[-1] @ p[i] + p[3 + i]
                h.append(np.maximum(z, 0) if i < 2 else z)
            if kind == "분류":
                e = np.exp(h[3] - h[3].max(1, keepdims=True))
                e /= e.sum(1, keepdims=True)
                e[np.arange(len(k)), target[k]] -= 1
            else:
                e = 2 * (h[3] - target[k])
            g, grads = e / len(k), [None] * 6
            for i in (2, 1, 0):
                grads[i], grads[3 + i] = h[i].T @ g, g.sum(0)
                if i:
                    g = (g @ p[i].T) * (h[i] > 0)
            t += 1
            for q, d, a, c in zip(p, grads, m, v):
                a += 0.1 * (d - a)
                c += 0.001 * (d * d - c)
                q -= RATE * (a / (1 - 0.9**t)) / (np.sqrt(c / (1 - 0.999**t)) + 1e-8)
        if epoch in EPOCHS:
            out[epoch] = [q.copy() for q in p]
    return out


def apply(p, x):
    h = np.maximum(x @ p[0] + p[3], 0)
    h = np.maximum(h @ p[1] + p[4], 0)
    return h @ p[2] + p[5]


def networks(x, power, train_set, test_set, seed):
    best = power.argmax(1)
    relative = (power / power.max(1, keepdims=True)).astype(np.float32)
    middle, scale = x[train_set].mean(0), x[train_set].std(0)
    z, out = ((x - middle) / scale).astype(np.float32), []
    for n, kind in enumerate(KINDS):
        target = {"분류": best, "전력 회귀": relative, "번호 회귀": (best[:, None] / BEAMS).astype(np.float32)}[kind]
        for width in WIDTHS:
            stages = train(z[train_set], target[train_set], kind, width, 100 * seed + 10 * n + WIDTHS.index(width))
            for epoch in EPOCHS:
                y = apply(stages[epoch], z[test_set])
                out.append(np.clip(np.rint(y[:, 0] * BEAMS), 0, BEAMS - 1).astype(int) if kind == "번호 회귀" else y.argmax(1))
    return out


def one(job):
    folder, s, seed = job
    power, place, drive = B.load(folder, s)
    follows = np.r_[False, drive[1:] == drive[:-1]]
    train_set, test_set = B.split(drive, 1000 * s + seed, False)
    test_set = test_set[follows[test_set]]
    chosen = networks(place, power, train_set, test_set, 1000 * s + seed)
    return [B.grade(power[test_set], power[test_set - 1], c) for c in chosen], B.condition(power[test_set], chosen)


def main():
    folder, splits, processes = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5, int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = [(folder, s, seed) for s in B.SCENARIOS for seed in range(splits)]
    with ProcessPoolExecutor(processes) as pool:
        scores, held = zip(*pool.map(one, jobs))
    data, held = np.array(scores).reshape(len(B.SCENARIOS), splits, 24, 6), np.array(held).reshape(len(B.SCENARIOS), splits, -1)
    B.STORE.mkdir(exist_ok=True)
    np.save(B.STORE / "nn_scores.npy", data)
    np.save(B.STORE / "nn_condition.npy", held)
    B.report(f"신경망 예측기 24개, 무작위로 나눔 {splits}회: 실제 손실의 순서를 맞힌 예측기 쌍(%)", data)
    B.report("실제 손실의 차이가 0.1 dB를 넘는 쌍만", data, 0.1)
    B.report_condition("\n명제 1의 조건이 성립하는 예측기 쌍(%)", held)
    print("\n예측기 종류별 평균: 실제 손실(dB), Top-1 정확도(%), 1 dB 이내(%)")
    for n, kind in enumerate(KINDS):
        part = data[:, :, 8 * n : 8 * n + 8].mean((0, 1, 2))
        print(f"  {kind}: {part[0]:.2f}, {100 * part[4]:.0f}, {100 * part[5]:.0f}")


if __name__ == "__main__":
    main()

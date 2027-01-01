# 틀리지 않는 채점기도 AI 모델의 순위를 뒤집는다

이 저장소에는 아래 논문의 코드, 학습한 신경망, 국면, 대국, 결과와 사전 기준이 있다.

> 안상현: **틀리지 않는 채점기도 AI 모델의 순위를 뒤집는다: 체스와 60 GHz 빔 예측에서 본 일치율 평가의 편향과 평균 손실 기반 해법.** 2027년도 한국통신학회(KICS) 동계종합학술발표회 학부논문경진대회 투고 원고.
>
> Sanghyeon An: *Even a Judge That Is Never Wrong Can Reverse the Ranking of AI Models: Agreement Bias and a Mean-Loss Remedy in Chess and 60 GHz Beam Prediction.*

AI 모델은 흔히 강한 AI나 정답표가 고른 답과 일치하는 비율로 평가된다. 정답이 여럿이면 이 점수는 실력뿐 아니라 채점기와 취향이 얼마나 비슷한지도 재므로, 한 번도 틀리지 않는 채점기도 모델의 순위를 뒤집을 수 있다. 같은 채점기가 모델이 낸 답을 하나씩 따로 평가해 평균 손실로 비교하면 순위가 복원된다. 논문은 이것을 정답을 아는 체스 엔드게임, 12,000판의 대국으로 실력을 잰 체스 AI 16개, 실측 60 GHz 빔 예측에서 확인한다.

<img src="figures/kics2027_fig1.png" width="560" alt="동등한 답이 둘인 두 문제. 커넥트포 국면에서 a와 b는 모두 이기지만 일치율은 b를 오답으로 본다. 60 GHz 실측에서 빔 a와 b의 전력 차이는 0.03 dB뿐이지만 Top-1 일치율은 b를 오답으로 본다. 손실은 두 답을 거의 같게 본다.">

<img src="figures/kics2027_fig2.png" width="980" alt="실제 실력과 채점 결과의 산점도 넷. 체스 AI 16개는 Maia의 일치율에서 쌍의 28%, 평균 손실에서 97%가 옳은 순서이다. 60 GHz 빔 예측기 24개는 Top-1 일치율에서 70%, 직전 측정의 평균 손실에서 90%가 옳은 순서이다.">

## 논문의 숫자 확인하기

```
git clone --depth 1 https://github.com/sanghyeon937/KICS2027
cd KICS2027
pip install -r requirements.txt
python code/kics2027.py
```

`kics2027.py`는 저장된 탐색 결과와 점수를 읽어 논문의 숫자를 나오는 순서대로 출력하고, 그림 1과 2를 `figures/`에 다시 그린다(1분 안팎). 그림 1(a)는 탐색을 다시 하므로 gcc가 필요하다(Windows에서는 WSL). `python code/kics2027.py numbers`는 숫자만 출력한다. Python 3.12 이상이면 되고 GPU는 필요 없다.

| 논문의 위치 | 저장된 값을 만든 명령 |
|---|---|
| 엔드게임: Ⅱ장 4절 첫 문단, 표 1 | `python code/perfect_judges.py`, `python code/chess_results.py`가 같은 숫자를 따로 계산한다 |
| 일반 체스: 표 1, 그림 2(a)와 (b), 12,000판의 대국 | `python code/chess_full_board.py report`, `python code/chess_full_board_checks.py table` |
| 한계: 탐색하는 신경망을 평가할 때의 62%와 94% 이상 | `python code/chess_searching_checks.py` |
| 빔 예측: 표 1, 그림 1(b), 그림 2(c)와 (d), Ⅱ장 4절 | `python code/beam_prediction.py 데이터_폴더` |
| 빔 예측: 신경망 예측기의 81%와 89% | `python code/beam_prediction_nn.py 데이터_폴더`(코어 2개로 5분 안팎) |

빔 예측의 실측 데이터(DeepSense 6G)는 들어 있지 않으며, 받는 법은 `code/beam_prediction.py`의 첫머리에 있다.

`kics2027.py`와 빔 예측을 뺀 스크립트의 출력, `data/README.md`, `criteria/`에 나오는 Sect., Fig., Table 번호는 이 논문이 아니라, 같은 실험을 더 길게 정리했으나 투고하지 않은 영문 원고의 번호다. 그 원고에는 커넥트포와 6×6 오셀로 실험도 있다(`own_search.py`, `entropy.py`, `remedies.py`, `direct_games.py`).

## 사전 기준과 사후 분석

`criteria/`에는 결과를 보기 전에 적은 기준 72개와 그 판정(61개 충족, 11개 미충족), 원래 계획서가 있다([개요](criteria/README.md)). 시각을 증명하는 제3자의 기록은 없다.

- 일반 체스 실험의 기준 12개는 모두 충족했다. 이 실험은 두 번 했다. 첫 실행에서는 신경망에 잘못된 입력을 주어 캐슬링을 거의 하지 않았으므로 결과를 버리고 다시 했으며, 기준은 두 번 모두 충족했다.
- 명제, 오답을 제거한 채점기, 엔드게임의 쌍별 집계, 빔 예측은 기준에 없던 사후 분석이다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `code/` | 위의 스크립트와 데이터를 만든 프로그램 |
| `data/` | 학습한 신경망 218개, 모든 수의 정확한 결과가 적힌 국면, 체스 탐색 결과, Stockfish의 가치, 리그전의 모든 대국([형식](data/README.md)) |
| `data/beam/` | 빔 예측기 48개의 점수([형식](data/beam/README.md)) |
| `results/` | 에이전트의 점수 |
| `figures/` | 논문의 그림(`kics2027_`로 시작하는 파일)과 영문 원고의 그림 |
| `criteria/` | 사전 기준과 계획서 |

## 데이터 다시 만들기

| 데이터 | 프로그램 |
|---|---|
| 체스 신경망과 엔드게임 테이블 받기 | `code/chess_download.py` |
| 엔드게임 국면 | `code/chess_positions.py` |
| 체스 신경망의 수와 탐색 | `code/chess_search.py` |
| Stockfish: 최선 수, 가치, 대국 | `code/chess_stockfish.py`, `code/chess_replay.py` |
| 일반 체스: 리그전, 국면, 채점, 경기(코어 1개로 4시간 안팎) | `code/chess_full_board.py`, 명령은 [계획 9](criteria/plans_english/plan9_full_board_again.md)의 끝에 있다 |
| 일반 체스: 탐색하는 신경망의 리그전과 채점(코어 1개로 20시간 안팎) | `code/chess_searching_networks.py`, 명령은 [계획 11](criteria/plans_english/plan11_searching_networks.md)의 끝에 있다 |
| 커넥트포와 오셀로: 규칙, 정확한 결과, 학습, 탐색 | `code/two_games.c`, `code/train.py` |

사용법은 각 프로그램의 첫머리에 있다. 학습은 반올림의 작은 차이도 키우므로 프로세서나 컴파일러가 다르면 같은 시드에서도 신경망이 조금 달라진다. 논문의 숫자는 저장된 신경망으로 확인한다.

## 인용

[`CITATION.cff`](CITATION.cff)에 있다. GitHub의 *Cite this repository*에서 BibTeX로 볼 수 있다.

## 라이선스

`data/beam/`을 뺀 모든 파일은 [MIT](LICENSE)이다. `data/beam/`은 [DeepSense 6G](https://www.deepsense6g.net)의 측정에서 계산한 것이므로 원본과 같은 CC BY-NC-SA 4.0을 따른다. 체스 신경망([Maia](https://github.com/CSSLab/maia-chess), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)), 엔드게임 테이블([python-chess](https://github.com/niklasf/python-chess)), [Stockfish 19](https://stockfishchess.org), DeepSense 6G의 원본 데이터는 들어 있지 않으며 각자의 라이선스를 따른다.

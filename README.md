# 정답률 99% AI 채점기의 순위 역전

이 저장소에는 아래 논문의 코드, 학습한 신경망, 국면, 결과와 사전 기준이 있다.

> 안상현: **정답률 99% AI 채점기의 순위 역전: 일치율 기반 게임 AI 평가의 편향 분석과 개별 탐색 기법.** 2027년도 한국통신학회(KICS) 동계종합학술발표회 학부논문경진대회 투고 원고.
>
> Sanghyeon An: *Ranking Reversal by a 99%-Accurate AI Judge: Bias of Agreement-Based Game AI Evaluation and a Separate-Search Remedy.*

정답을 모르는 문제에서는 강한 AI의 답과 일치하는 비율로 다른 AI를 평가하곤 한다. 논문은 정답을 정확히 계산할 수 있는 커넥트포, 6×6 오셀로, 기물 4개의 체스 엔드게임에서 이 방식을 검증한다. 정답이 여럿이면 채점기는 자신이 선호하는 정답만 인정하므로, 거의 항상 옳은 채점기도 순위를 뒤집을 수 있다. 공통 채점기가 각 수를 따로 탐색해 평균 손실로 비교하면 순위가 복원된다.

<img src="figures/kics2027_fig1.png" width="820" alt="왼쪽: 이기는 수가 a와 b 둘인 커넥트포 국면. 채점기는 a를 더 많이 방문해 b를 오답으로 처리한다. 가운데와 오른쪽: 체스 신경망 13개의 실제 정답률과, 일치 채점 점수(순위상관 −0.72) 및 평균 손실(순위상관 0.99).">

## 논문의 숫자 확인하기

```
git clone --depth 1 https://github.com/sanghyeon937/KICS2027
cd KICS2027
pip install numpy scipy matplotlib
python code/kics2027.py
```

| 논문의 위치 | 명령 |
|---|---|
| 체스: Ⅱ장 3, 4절, 표 1의 1–4행, 그림 1–3 | `python code/kics2027.py` |
| Ⅱ장 3절의 두 학습 방식 200쌍과 4절 (i) | `python code/own_search.py` |
| Ⅱ장 3절의 엔트로피 계수(75.1–75.6%, 17.9%p, 순위상관 0.01과 0.99) | `python code/entropy.py` |
| 표 1의 보드게임 행, 4절의 700회 비교와 선호를 없앤 보정 | `python code/remedies.py` |
| 요약과 Ⅲ장의 빔 예측(69%, 92%) | `python code/beam_prediction.py 데이터_폴더` |

처음 네 명령은 저장된 점수와 탐색 결과를 읽으며 각각 1분 안팎이 걸린다. 빔 예측의 실측 데이터(DeepSense 6G)는 들어 있지 않으며, 받는 법은 `code/beam_prediction.py`의 첫머리에 있다. 그림 1은 탐색 한 번을 다시 하므로 gcc가 필요하다(Windows에서는 WSL). Python 3.11 이상이면 되고 GPU는 필요 없다. 숫자를 확인한 패키지 버전은 `requirements.txt`에 있다.

`kics2027.py`를 뺀 스크립트의 출력, `data/README.md`, `criteria/`에 나오는 Sect., Fig., Table 번호는 이 논문이 아니라, 같은 실험을 더 길게 정리했으나 투고하지 않은 영문 원고의 번호다. `own_search.py`, `entropy.py`, `remedies.py`, `direct_games.py`에 `--run`을 붙이면 모든 에이전트를 신경망부터 다시 채점한다(코어 2개로 1–30분).

## 폴더

| 폴더 | 내용 |
|---|---|
| `code/` | 위의 스크립트와 데이터를 만든 프로그램 |
| `data/` | 학습한 신경망 218개, 모든 수의 정확한 결과가 적힌 국면, 체스 탐색 결과, Stockfish의 가치와 대국([형식](data/README.md)) |
| `results/` | 에이전트의 점수 |
| `figures/` | 논문의 그림(`kics2027_`로 시작하는 파일)과 영문 원고의 그림 |
| `criteria/` | 결과를 보기 전에 적은 기준 50개와 그 결과, 원래 계획서([개요](criteria/README.md)). 논문의 쌍별 정확도와 순위상관은 이 기준에 없던 사후 분석이다. |

## 데이터 다시 만들기

| 데이터 | 프로그램 |
|---|---|
| 커넥트포와 오셀로: 규칙, 정확한 결과, 학습, 탐색 | `code/two_games.c` |
| 학습과 국면(모든 설정과 시드) | `code/train.py` |
| 체스 신경망과 엔드게임 테이블 받기 | `code/chess_download.py` |
| 체스 국면 | `code/chess_positions.py` |
| 체스 신경망의 수와 탐색 | `code/chess_search.py` |
| Stockfish: 최선 수, 가치, 대국 | `code/chess_stockfish.py` |
| 대국을 다시 두어, 이긴 국면을 끝까지 지켰는지 확인 | `code/chess_replay.py` |

사용법은 각 프로그램의 첫머리에 있다. 체스 프로그램에는 `requirements.txt`의 마지막 세 패키지가 필요하다. 학습은 반올림의 작은 차이도 키우므로 프로세서나 컴파일러가 다르면 같은 시드에서도 신경망이 조금 달라진다. 논문의 숫자는 저장된 신경망으로 확인한다.

## 전체 기록

실험은 처음에 다른 프로그램으로 실행했다. 여기 있는 프로그램은 더 짧고 읽기 쉽게 고친 것이며, 탐색과 점수와 대국이 같음을 확인했다. 원래 프로그램, 첫 체스 실험, 논문에 싣지 않은 추가 확인은 [이 저장소의 이전 상태](https://github.com/sanghyeon937/KICS2027/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996)에 있다. `--depth 1` 없이 복제하면 전체 이력을 받는다.

## 인용

[`CITATION.cff`](CITATION.cff)에 있다. GitHub의 *Cite this repository*에서 BibTeX로 볼 수 있다.

## 라이선스

이 저장소의 모든 파일은 [MIT](LICENSE)이다. 체스 신경망([Maia](https://github.com/CSSLab/maia-chess), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)), 엔드게임 테이블([python-chess](https://github.com/niklasf/python-chess)), [Stockfish 19](https://stockfishchess.org), 빔 예측의 실측 데이터([DeepSense 6G](https://www.deepsense6g.net))는 들어 있지 않으며 각자의 라이선스를 따른다.

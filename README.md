# 틀리지 않는 심판도 AI의 순위를 뒤집는다

이 저장소에는 아래 논문의 코드, 학습한 신경망, 국면, 대국, 결과와 사전 기준이 있다.

> 안상현: **틀리지 않는 심판도 AI의 순위를 뒤집는다: 일치율 평가의 편향과 대안.** 2027 동계 대학생 IT논문경진대회(한국정보기술진흥원) 투고 원고.
>
> Sanghyeon An: *Even a Perfect Judge Can Reverse the Ranking of AI Agents.*

정답을 모르는 문제에서 AI는 흔히 강한 AI의 선택과 일치하는 비율로 채점된다. 정답이 여럿이면 심판의 선택에 취향이 생기고, 취향이 닮은 AI가 유리해진다. 그래서 전혀 틀리지 않는 심판도 순위를 뒤집을 수 있다. 논문은 그 조건을 증명하고 체스 종반전, 에이전트 16개의 12,000국, Connect Four와 6×6 Othello에서 확인한다.

- **일치율:** 사람의 기보로 학습한 Maia 심판은 에이전트 쌍의 28%만 바른 순서로 놓았다.
- **평균 손실:** 둔 수를 하나씩 따로 탐색해 비교하면 Maia, Leela, Stockfish 심판이 각각 97%, 94%, 96%를 바른 순서로 놓았다.
- **한계:** 채점받는 신경망도 둘 때마다 탐색하면 Maia 심판은 평균 손실로도 62%에 그쳤다(Leela 95%, Stockfish 94%).

<img src="figures/kr/fig1_position.png" width="640" alt="이기는 수가 a와 b 둘인 Connect Four 국면. 심판은 두 수의 가치를 거의 같게 보지만 a를 더 많이 방문해 b를 오답으로 채점한다.">

이기는 수는 *a*와 *b*뿐이다. 심판은 두 수의 가치를 거의 같게 보지만, 신경망이 *a*를 선호해 *b*를 오답으로 채점한다.

## 논문의 숫자 확인하기

```
git clone --depth 1 https://github.com/sanghyeon937/perfect-judge
cd perfect-judge
pip install numpy scipy matplotlib chess
python code/perfect_judges.py --table-only
```

| 논문의 위치 | 명령 |
|---|---|
| Ⅰ장 1절: 그림 1, *b*를 둔 에이전트 11개 | `python code/figures_kr.py` (영문 원고 그림은 `python code/figures.py`) |
| Ⅱ장 4절: 실수를 없앤 심판, 표 2의 종반전 열 | `python code/perfect_judges.py --table-only` (전체 지표는 `--table-only` 없이 실행) |
| Ⅱ장 4절: Maia 심판의 정답률 98~99%, 하나도 맞히지 못한 36쌍 | `python code/chess_results.py` |
| Ⅱ장 4절: 따름정리 1의 조건 | `python code/corollary_check.py` |
| Ⅱ장 5절: 우승자 14위, Leela 심판의 13.1점, Maia 1900의 76%와 8위. Ⅱ장 7절: Maia 1100의 94%와 11%, 국면당 탐색 77회 | `python code/chess_full_board.py report` |
| Ⅱ장 5절: 28%, 36%와 95%, 승점 90%, 표 2의 '16개 전부' 열 | `python code/chess_full_board_checks.py table` |
| Ⅱ장 6절: 엔트로피 계수, 그림 3 | `python code/entropy.py` |
| Ⅱ장 6절: 200쌍의 자기 채점과 공통 심판 | `python code/own_search.py` |
| Ⅱ장 7절: 국면 100개의 84%와 26% | `python code/chess_full_board_checks.py smaller` |
| Ⅱ장 7절: 표 2의 '탐색형 12개' 열 | `python code/chess_searching_checks.py` |
| Ⅱ장 7절: 옛 엔진(21개 에이전트)의 85% | `python code/chess_old_programs.py report` |

위 명령은 모두 저장된 점수, 탐색 결과, 대국만 읽으므로 GPU와 `onnx`/`onnxruntime`이 필요 없으며, 하나에 몇 초에서 길어야 1~2분 걸린다(`python code/perfect_judges.py`를 `--table-only` 없이 처음 실행할 때만 GitHub에서 종반전 정답표 70개 파일을 한 번 내려받는다). Python 3.12 이상이면 되고, `requirements.txt`에는 숫자를 확인한 패키지 버전이 있다. 그림 1은 탐색을 다시 하므로 gcc가 필요하다(Windows에서는 WSL).

스크립트의 설명과 출력, `data/README.md`, `criteria/`에 나오는 *the paper*와 Sect., Fig., Table 번호는 이 논문이 아니라, 같은 실험을 더 길게 정리했으나 투고하지 않은 영문 초안의 것이다. `figures/`의 영문 그림과 `remedies.py`, `direct_games.py`도 그 초안의 것이며, 한국어 논문에 실린 그림 1~3은 `code/figures_kr.py`로 `figures/kr/`에 다시 그릴 수 있다. 저장소의 과거 커밋 기록이나 이전 릴리스(v1.0~v2.1)에 등장하는 다른 학회명(ACG 2027, KICS 2027)은 모두 실제로 투고하거나 발표하지 않은 초안 작업 당시의 임시 명칭이다.

## 사전 기준과 사후 분석

`criteria/`에는 결과를 보기 전에 적은 기준 72개와 그 판정(61개 충족, 11개 미충족), 원래 계획서가 있다([개요](criteria/README.md)). 시각을 증명하는 제3자의 기록은 없다.

- 체스 전체 실험의 기준 12개는 모두 충족했다. 이 실험은 두 번 했다. 첫 실행에서는 신경망에 잘못된 입력을 주어 캐슬링을 거의 하지 않았으므로 결과를 버리고 다시 했으며, 기준은 두 번 모두 충족했다.
- 명제와 따름정리, 실수를 없앤 심판, 단독 심판, 엔트로피 실험 등은 기준에 없던 사후 분석이다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `code/` | 위의 스크립트와 데이터를 만든 프로그램 |
| `data/` | 학습한 신경망 218개, 모든 수의 정확한 결과가 적힌 국면, 체스 탐색 결과, Stockfish의 가치, 리그전의 모든 대국([형식](data/README.md)) |
| `results/` | 에이전트의 점수 |
| `figures/` | 영문 초안의 그림과 한국어 논문 그림(`figures/kr/`) |
| `criteria/` | 사전 기준과 계획서 |

## 데이터 다시 만들기

| 데이터 | 프로그램 |
|---|---|
| Connect Four와 Othello: 규칙, 정확한 결과, 학습, 탐색 | `code/two_games.c` |
| 학습과 국면(모든 설정과 시드) | `code/train.py` |
| 체스 신경망과 종반전 정답표 받기 | `code/chess_download.py` |
| 종반전 국면 | `code/chess_positions.py` |
| 체스 신경망의 수와 탐색 | `code/chess_search.py` |
| 종반전의 Stockfish: 최선수, 가치, 대국 | `code/chess_stockfish.py`, `code/chess_replay.py` |
| 체스 전체: 리그전, 국면, 채점, 대국(코어 1개로 4시간 안팎) | `code/chess_full_board.py`, 명령은 [계획 9](criteria/plans_english/plan9_full_board_again.md)의 끝에 있다 |
| 체스 전체: 옛 엔진(코어 1개로 2시간 안팎) | `code/chess_old_programs.py`, 명령은 [계획 10](criteria/plans_english/plan10_old_programs.md)의 끝에 있다 |
| 체스 전체: 탐색하는 신경망의 리그전과 채점(코어 1개로 20시간 안팎) | `code/chess_searching_networks.py`, 명령은 [계획 11](criteria/plans_english/plan11_searching_networks.md)의 끝에 있다 |

사용법은 각 프로그램의 첫머리에 있다. 학습은 반올림의 작은 차이도 키우므로 프로세서나 컴파일러가 다르면 같은 시드에서도 신경망이 조금 달라진다. 논문의 숫자는 저장된 신경망으로 확인한다. 처음에 쓴 프로그램과 첫 체스 실험은 [이 저장소의 이전 상태](https://github.com/sanghyeon937/perfect-judge/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996)에 있다.

## 인용

[`CITATION.cff`](CITATION.cff)에 있다. GitHub의 *Cite this repository*에서 BibTeX로 볼 수 있다.

## 라이선스

이 저장소의 모든 파일은 [MIT](LICENSE)이다. 체스 신경망([Maia](https://github.com/CSSLab/maia-chess), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)), 종반전 정답표([python-chess](https://github.com/niklasf/python-chess)), [Stockfish 19](https://stockfishchess.org)는 들어 있지 않으며 각자의 라이선스를 따른다.

# ALDock 한국어 안내

[English](README.md) · [설치](docs/installation.md) · [논문 재현](docs/reproduction.md) · [새 표적 설정](docs/targets.md) · [선정 방법](docs/methods.md)

ALDock은 이전 회차에서 얻은 도킹 결과로 Chemprop D-MPNN 모델을 학습하고, 아직 평가하지 않은 화합물 중에서 다음 도킹 대상을 고릅니다. Vina가 생성한 포즈를 GNINA가 같은 좌표에서 채점합니다. 분자별 최고 CNNaffinity를 사용하며, 주형 조건을 충족한 포즈만 학습과 후보 선정에 활용합니다.

## 설치와 첫 실행

Linux x86-64에서 `uv` 또는 `venv`를 지원하는 CPython 3.10을 사용합니다. 예제는 가상의 점수를 사용하므로 GPU, 표적 구조, 공급자 라이브러리가 필요 없습니다.

```bash
git clone https://github.com/jyryu3161/al_code.git
cd al_code
./install.sh --profile cpu
source .venv/bin/activate
aldock demo runs/demo-cpu
aldock screen configs/primary.yml plan
```

`plan`은 설정을 읽고 표적별 요청 수와 구매 우선순위 수를 표시합니다. 도킹은 시작하지 않습니다. `./scripts/ci.sh`로 설치와 재시작 절차를 함께 검사할 수 있습니다.

## 논문 결과 재현

Zenodo용으로 준비한 `ALDock-data-v1.zip`을 풀지 않고 `downloads/`에 둡니다. 데이터 공개 DOI는 아직 발급되지 않았습니다. [원본 파일 해시](paper/SHA256SUMS)와 다르면 재현 절차가 중단됩니다.

```bash
./install.sh --profile paper
./reproduce.sh --out runs/paper
```

`runs/paper/verification.json`에서 검증 결과를 확인합니다. `assignments.csv`는 표적별 30개, `priority.csv`는 그중 구매 1순위 10개를 담습니다. `tables/`에 본문 표 1개와 보충표 6개, `figures/`에 본문 그림 4개가 생성됩니다. 기존 결과가 있는 폴더에는 덮어쓰지 않습니다.

전체 예측값에서 다음 회차에 선택한 화합물 순서를 확인하고 UMAP도 다시 계산하려면 두 번째 파일 `ALDock-pools-v1.zip`을 같은 경로에 둡니다.

```bash
./reproduce.sh --pools downloads/ALDock-pools-v1.zip --refit-umap --out runs/full-replay
```

[Docker에서 오프라인으로 재현](docs/reproduction.md#replay-in-a-container)할 수도 있습니다. 세 번째 파일 `ALDock-models-v1.zip`과 CPU 환경을 사용하면 `python paper/check_models.py`로 모델 150개를 복원하고, 논문용 구조가 남아 있는 후보 1,961개의 모델별 예측값 9,805개를 검증합니다.

위 명령은 저장한 기록으로 결과를 검증합니다. 처음부터 도킹과 모델 학습을 반복하려면 같은 버전의 원본 라이브러리, 표적별 구조, 초기 패널과 외부 실행 파일이 필요합니다.

| 표적 | 도킹 요청 | GNINA 채점 성공 | 최종 순위 대상 | 군집 대표 | 구매 1순위 |
| --- | ---: | ---: | ---: | ---: | ---: |
| STK33 | 65,536 | 60,743 | 17,438 | 30 | 10 |
| MAP2K4 | 65,536 | 62,039 | 10,622 | 30 | 10 |

표적별 상위 1,000개를 30개 군집으로 나눠 각 군집에서 CNNaffinity가 가장 높은 화합물을 1개씩 뽑았습니다. 이 30개를 다시 점수순으로 정렬해 상위 10개를 구매 1순위로 지정했습니다. 이 단계에서는 군집을 다시 나누지 않습니다. 두 표적의 예비 후보에 같은 제품이 1개 있어 60개 배정은 총 59개 제품입니다. 1순위 20개 제품은 모두 서로 다릅니다.

단순 점수 상위 10개와 겹치는 제품은 STK33 7개, MAP2K4 9개입니다. 군집 대표를 선택하면 유사한 화합물에 집중되는 정도가 줄어들지만 높은 점수의 일부 후보가 제외됩니다. 어느 방식의 실험 적중률이 더 높은지는 측정 결과가 있어야 판단할 수 있습니다.

## 다른 표적에 적용

```bash
aldock init my-screen --target TARGET_X
aldock screen my-screen/screen.yml plan
```

`my-screen/inputs/`에 `library.csv`, `receptor.pdbqt`, `reference.sdf`를 준비합니다. CSV의 열 이름과 순서는 `Catalog ID,smiles`입니다. 기준 리간드는 수용체와 같은 좌표계의 3차원 분자 한 개여야 하며 기준 수소결합 잔기가 있어야 합니다. 기본 예제에서는 초기 128개와 이후 3회에 걸쳐 64개씩, 총 320개를 요청합니다.

```bash
aldock screen my-screen/screen.yml check --inputs-only
```

[설치 안내](docs/installation.md)에 따라 실행 파일을 준비합니다. [설정 예제](configs/target.yml)를 참고해 실행 장치, 탐색 가중치, 모델 설정, 주형 조건, 군집 수와 구매 수를 조정한 뒤 [단계별 안내](docs/targets.md)에 따라 진행합니다. 먼저 소규모로 설정을 검증하고 전체 실행에 필요한 비용을 확인하세요.

```bash
aldock screen my-screen/screen.yml check
aldock screen my-screen/screen.yml prepare
aldock screen my-screen/screen.yml run --through 0
aldock screen my-screen/screen.yml run
aldock screen my-screen/screen.yml audit --deep
```

`run --through 0`부터 실제 도킹이 시작됩니다. 같은 설정으로 `run`을 다시 실행하면 저장한 기록을 확인하고 이어서 진행합니다. 실험 설계나 입력이 바뀌면 새 작업 폴더를 사용합니다. 표적 구조에 따라 주형 조건의 타당성이 달라지므로 기준 포즈와 조건을 사전에 검토하세요.

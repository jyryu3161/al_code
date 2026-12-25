# ALDock 사용 안내

표적별로 AutoDock Vina로 결합 포즈를 만들고, 포즈의 좌표를 고정한 채 GNINA로 각각 재채점한다. **Chemprop D-MPNN 5개**가 예측하는 값은 분자별 최대 CNNaffinity다. 이전 회차에 도킹하고 주형 검증을 통과한 분자로 모델을 학습한다. 매 회차 아직 요청하지 않은 적격 분자 전체를 예측한 후 다음 도킹 명단을 결정한다.

[영문 안내](README.md) · [실험 재현](docs/reproduction.md) · [방법과 해석](docs/methods.md) · [비교 실험](docs/comparisons.md) · [파일 검증](docs/files.md)

## CPU에서 동작 확인

다음 예제는 임의로 만든 구조 80개와 인공 점수를 사용한다. 공급사 파일이나 도킹 프로그램 없이 D-MPNN 학습, 예측 및 반복 선택을 확인할 수 있다. 예제 출력은 연구 결과에 포함하지 않는다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints/analysis.txt '.[graph,research,dock,test]'
aldock demo runs/demonstration
```

## 연구 실행

기본 명령은 `aldock study`다. [연구 설정 파일](examples/study/study.json)은 CUDA 환경과 AutoDock Vina 1.2.7, GNINA 1.3.3을 사용한다. CPU 설치와 구분해 GPU에 맞는 PyTorch를 설치한다. 상용 라이브러리, 표적 입력과 외부 실행 파일의 준비 절차는 [재현 안내](docs/reproduction.md)에 정리했다.

```bash
aldock catalogue inputs/Enamine_screening_collection_202512.csv runs/catalogue \
  --reference STK33 inputs/reference_STK33.sdf \
  --reference MAP2K4 inputs/reference_MAP2K4.sdf --jobs 8
aldock graphs runs/catalogue --jobs 8 --batch-size 512
aldock study examples/study/study.json start
aldock study examples/study/study.json run --workers 16
aldock audit-study examples/study/study.json --deep
```

| 단계 | 적용 기준 |
| --- | --- |
| 라이브러리 | Enamine 원본 행 순서를 유지한다. 유효 구조를 확인하고 동일한 연결 구조를 하나로 합친다. 표적별 주형 유사도와 원소 기준을 적용한다. |
| 초기 4,096개 | STK33은 참조 구조 패널과 무작위 추출을 결합한다. MAP2K4는 모두 무작위 추출한다. 이전 실험 여부를 조회하지 않는다. |
| 포즈 | 참조 리간드 중원자의 질량중심에 20 Å 입방체를 두고 Vina로 최대 3개 포즈를 만든다. |
| 학습 자료 | GNINA의 최고점 포즈를 기준으로 공통 부분구조의 정렬 후 RMSD와 수소결합 잔기 유사도를 검사한다. |
| 획득 | 예측 평균과 표준편차를 각각 남은 전체 집합에서 정규화한다. 큰 평균과 큰 불확실성에 높은 순위를 준다. |
| 갱신 | 15회 동안 매회 4,096개를 요청한다. 주형 통과분 중 최대 2,048개를 학습에 추가한다. 시도한 분자는 실패를 포함해 다시 요청하지 않는다. |
| 선정 | 표적별로 분자별 최대 CNNaffinity가 높은 순서로 1,000위까지 동점을 포함해 군집화한다. 30개 군집에서 각각 점수가 가장 높은 분자 한 개를 실험 대상으로 정한다. 동점이면 공급자 ID 문자열이 앞선 분자를 고른다. |

Vina 최저 에너지와 최대 CNNaffinity의 순위를 같은 비중으로 평균한 값은 비교표에만 남긴다. 표적별 요청은 초기분을 포함해 65,536건이며 두 표적의 합계는 131,072건이다. 외부 참조 패널에만 있는 분자는 실험 명단에 올리지 않는다. 두 표적은 독립적으로 선정하므로 동일 공급자 구조가 두 명단에 모두 포함될 수 있다. 계산을 마치고 명단의 해시를 남긴 후 이전 실험과 대조할 수 있다.

CNNaffinity는 계산 모델의 예측값이다. 실험에서의 결합, 기능 저해 또는 선택성은 별도로 측정해야 한다. 공통 부분구조의 중첩은 일부 구조의 모양을 평가한다. 단백질 좌표계에서 포즈가 얼마나 일치하는지는 정렬 전 RMSD로 따로 확인한다.

### 획득 회차와 가중치

0.1.3부터 연구 설정의 `stop_after`로 초기 도킹 이후의 마지막 획득 회차를 정한다. 이 연구에서는 중간 결과를 확인한 후 주 선별을 15회로 조정했다. 원래 회차당 감소폭을 유지하기 위해 표적별 설정의 `cycles`는 20으로 둔다. 주 선별의 탐색 가중치는 0.8에서 시작해 회차마다 약 0.0316씩 낮춘다. STK33 독립 비교의 동적 탐색은 0.8에서 시작해 회차마다 약 0.0429씩 낮춘다. `--through`는 한 번의 실행을 지정한 회차에서 일시 중단하는 데 쓴다.

### 포즈별 수소결합 판정

0.1.1부터 리간드의 수소와 결합한 원자를 Meeko의 두 인덱스 기록으로 확인한다. 공여 원자에는 원래 기준에 따라 질소, 산소와 황만 포함한다. 예를 들어 인에 결합한 수소는 좌표에 보존하고 공여자 계산에서 제외한다. [원자 대응과 주형 기준](docs/methods.md#structural-checks)에 수용체 처리와 오류 검사를 정리했다.

## 비교와 검증

`aldock ablate`는 고정 표본에서 동적 탐색, 예측 평균 단독, 주형 미적용, 무작위 선택과 중원자 수 순서를 비교한다. 0.1.2부터 각 모델의 획득 방향은 학습 목표로 결정한다. 분자별 최대 CNNaffinity가 클수록 높은 순위를 부여한다.

`aldock benchmark`는 같은 분할에서 D-MPNN, MC 드롭아웃 MLP, 랜덤 포리스트, XGBoost, 릿지 회귀를 비교한다. `aldock replay`는 점수가 모두 알려진 별도 표본에서 획득 전략을 평가한다. YAML 파일을 사용하는 `aldock run`과 `aldock verify`는 지문 기반 비교 모델의 예제용이다.

상용 구조, 실험 결과, 체크포인트와 실행 파일은 저장소에 포함하지 않는다. 프로토콜의 출처와 범위는 [방법 문서](docs/methods.md)에서 확인할 수 있다.

### 도킹을 여러 장비로 나누는 경우

같은 파일을 공유하는 환경에서는 `aldock study 설정파일 dock --cycle 1 --shard 0 3`처럼 원래 대기열을 세 부분으로 나눌 수 있다. 장비별로 첫 번째 숫자만 0, 1, 2로 바꾼다. 모든 조각이 끝나면 한 장비에서 `score`와 `check`를 실행한다. 중단 후 다시 시작할 때도 입력 순서에 따른 담당 분자는 같다. [분할 실행 예시와 재시작 절차](docs/reproduction.md#distributing-the-vina-queue)를 참고한다.

# Experiment Environment

> 팀원이 같은 실험 환경을 재현하기 위한 설치 방법과 주의사항입니다. 프로젝트 개요는 [README.md](../README.md)를 참고하세요.

## 1. 요약

| 항목 | 내용 |
| --- | --- |
| Python | **3.12** (`.python-version`, `pyproject.toml`의 `requires-python = "==3.12.*"`) |
| 패키지 관리 | [uv](https://docs.astral.sh/uv/) — `pyproject.toml`로 의존성을 선언하고 `uv.lock`으로 정확한 버전을 고정 |
| pip 사용자용 | `requirements.txt` (`uv.lock`에서 export한 파일이므로 직접 수정하지 않음) |
| 환경 검증 | `scripts/check_env.py` |
| 검증 환경 | Linux (WSL2), RTX 4080 SUPER, `torch 2.15.0+cu132`에서 전체 검사 통과 (2026-11-28) |

**Python 3.12를 선택한 이유**: shap, numpy, scipy의 최신 버전이 Python 3.12 이상을 요구합니다. 반면 LFTK(2023년)와 pykan(2024년)은 마지막 배포가 오래되었고 의존성을 선언하지 않으므로, 최신 Python(3.14)에서는 호환성을 보장할 수 없습니다. 두 패키지의 동작은 3.12에서 직접 검증했습니다.

## 2. 설치

### uv 사용 (권장)

```bash
# uv 설치: https://docs.astral.sh/uv/getting-started/installation/
git clone <repo-url> && cd <repo-dir>
uv sync                                  # .venv 생성 + uv.lock 기준 설치 (Python 3.12 자동 설치)
uv run python scripts/check_env.py       # 환경 검증
```

스크립트는 `uv run python <script>`로 실행하거나, `source .venv/bin/activate` 후 실행합니다.

### pip 사용

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

### 검증 결과 예시

`Environment check passed.`가 출력되면 정상입니다. GPU가 없으면 `device cpu`로 표시되며, Phase A 규모(feature 수십 개)에서는 CPU로도 실험할 수 있습니다.

## 3. 의존성 변경 규칙

1. `uv add <package>` (개발용이면 `uv add --dev <package>`)로 추가합니다. `pyproject.toml`과 `uv.lock`이 함께 갱신됩니다.
2. `requirements.txt`를 다시 생성합니다.

   ```bash
   uv export --format requirements-txt --no-hashes --no-dev -o requirements.txt
   ```

3. `uv run python scripts/check_env.py`로 검증합니다.
4. 세 파일(`pyproject.toml`, `uv.lock`, `requirements.txt`)을 **같은 커밋**에 포함합니다. 커밋 메시지 prefix는 `chore:`를 사용합니다.

> 의존성 버전이 바뀌면 같은 config로도 결과가 달라질 수 있습니다. 실험 기록의 `env` 필드([PHASE_A §10.3](PHASE_A.md#103-metajson-필수-항목-제안))에 주요 패키지 버전을 남겨 주세요.

## 4. 주요 패키지와 용도

| 패키지 | 버전 | 용도 |
| --- | --- | --- |
| `torch` | 2.15.0 | MLP, KAN 학습 |
| `pykan` | 0.2.8 | KAN (Liu et al., 2025 공식 구현) |
| `spacy` + `en-core-web-sm` | 3.8.18 / 3.8.0 | 토큰화, 품사 태깅, dependency parse |
| `lftk` | 1.0.9 | Handcrafted linguistic feature (220개) |
| `wordfreq` | 3.1.1 | 희귀어 비율 등 직접 구현하는 빈도 feature 후보 |
| `scikit-learn` | 1.9.1 | Logistic regression, 전처리, 평가 지표 |
| `interpret-core` | 0.7.8 | GAM 후보: Explainable Boosting Machine |
| `pygam` | 0.12.0 | GAM 후보: spline 기반 GAM |
| `shap`, `captum` | 0.54.1 / 0.9.0 | MLP post-hoc 설명 (SHAP, Integrated Gradients 등) |
| `datasets` | 5.2.0 | Hugging Face Hub 데이터셋 로딩 |

GAM 라이브러리는 두 후보를 모두 설치했으며, 최종 선택은 `TODO`입니다 ([PHASE_A §5.2](PHASE_A.md#52-gam)). 참고로 `pygam`의 `LogisticGAM`은 binary 분류 전용이므로, 다중 클래스 task(OneStopEnglish 등)에는 EBM이 더 적합할 수 있습니다.

## 5. 알려진 주의사항

### 5.1 pykan이 `./model/`에 파일을 기록함

pykan 0.2.8은 기본값으로 `auto_save=True`, `ckpt_path='./model'`을 사용하며, `fit()`, `refine()`, `prune()`을 호출할 때마다 checkpoint와 `history.txt`를 기록합니다.

- `KAN(..., auto_save=False)`로 생성해도 **`refine()`과 `prune()`이 반환하는 새 모델은 `auto_save=True`로 고정**되어 있습니다 (`kan/MultKAN.py` 내부에서 하드코딩). 이 상태에서 `ckpt_path` 디렉토리가 없으면 `FileNotFoundError`가 발생합니다.
- 호출 뒤에 `model.auto_save = False`로 바꾸는 방법도 소용이 없습니다. `prune()`은 값을 반환하기 전에 새 모델에서 이미 기록을 시도하기 때문입니다.
- **권장 방법**: KAN을 생성할 때 `ckpt_path`를 실험별 run 디렉토리로 지정합니다.

```python
model = KAN(width=[d, h, C], grid=5, k=3, seed=seed, device=device,
            ckpt_path=f"checkpoints/{exp_id}/kan")   # checkpoints/는 .gitignore 대상
```

안전장치로 `.gitignore`에 `model/`과 `checkpoints/`를 포함해 두었습니다.

### 5.1a pykan과 zero-inflated 입력: 반드시 지켜야 할 설정 (2026-11-28 확인)

Phase A feature 대부분은 값이 0인 샘플이 많아(quantile 변환 후 −1에 몰림) pykan의 몇몇 기본 동작과 충돌합니다. 아래 설정은 `configs/phase_a/models/kan.yaml`에 고정되어 있습니다.

| 문제 | 증상 | 원인 | 대응 |
| --- | --- | --- | --- |
| Adaptive grid update | `fit()` 첫 step부터 loss가 NaN | `update_grid=True`(기본값)가 grid를 샘플 분위수에 맞추면서 knot이 한 점 근처에 몰림 (간격 0.008) | `update_grid=False` (입력이 이미 quantile 정규화되어 uniform grid로 충분) |
| CUDA에서 `refine()` | Grid extension 직후 출력이 NaN | `refine()`이 최소제곱으로 새 계수를 맞추는데, CUDA의 torch least squares는 full rank를 가정함. 데이터가 없는 구간 때문에 rank-deficient가 됨 | **KAN은 CPU에서 학습** (CPU에서는 정상 동작 확인) |
| CUDA에서 `prune()` | `stack expects a non-empty TensorList` | 위 NaN 이후 hidden node가 모두 제거됨 | CPU 사용으로 해결 |
| `fit()`의 regularization 기본값 | Sparsity가 적용되지 않음 | `lamb` 기본값이 0이며, `lamb_l1`·`lamb_entropy`는 상대 비중일 뿐임 | `lamb`를 명시적으로 지정 |

또한 pykan `fit()`에는 early stopping이 없으므로, Phase A는 같은 손실(데이터 손실 + `lamb × get_reg(...)`)을 직접 계산하는 학습 루프를 사용합니다 (`src/phase_a/models/kan.py`).

### 5.2 pykan의 기본 grid 범위는 `[-1, 1]`

`KAN(grid_range=[-1, 1])`이 기본값입니다. Phase A의 feature는 quantile 변환으로 [-1, 1]에 맞춰지므로([PHASE_A §4.6](PHASE_A.md#46-feature-normalization)), 기본 grid 범위를 그대로 사용할 수 있습니다. 학습 데이터에 맞춰 grid를 갱신하는 기능(`update_grid` 관련 옵션)의 동작은 KAN 학습 단계에서 확인합니다. (`TODO`)

### 5.3 LFTK에서 제공하지 않는 feature와 사용 시 주의사항

LFTK 1.0.9의 feature 220개(12개 family)를 확인한 결과는 다음과 같습니다.

| Feature 후보 | LFTK 제공 여부 | 대안 |
| --- | --- | --- |
| Sentence length | 제공 (`wordsent`, `avgwordsent` family) | — |
| 단어 빈도 | **평균**만 제공 (SUBTLEX-US Zipf: `a_subtlex_us_zipf_pw` 등) | — |
| Rare-word ratio | 미제공 | `wordfreq` Zipf < 3.0 기준으로 직접 계산 (구현됨) |
| Mean dependency length | 미제공 | spaCy dependency parse로 직접 계산 (구현됨) |
| Hate-lexicon count | 미제공 | HurtLex v1.2 범주별로 직접 계산 (구현됨) |

**`round_decimal=None` 주의**: `lftk.Extractor.customize(round_decimal=None)`은 내부에서 `round(x, None)`이 되어 모든 값을 **정수로 반올림**합니다. 반드시 `round_decimal=6`처럼 자릿수를 지정하세요.

**속도**: LFTK는 문서당 약 57ms(HateXplain 게시글 기준)가 걸립니다. `scripts/extract_features.py`는 process pool로 병렬 처리하며, 전체 4개 데이터셋 추출에 약 6분이 걸립니다(28코어 기준).

### 5.4 Hugging Face `datasets` 5.x와 loading script

`datasets` 4.0 이후 버전은 Python loading script로 정의된 데이터셋을 지원하지 않는 것으로 알려져 있습니다. 데이터셋에 따라 Hub의 Parquet 변환본을 사용하거나 원 출처에서 직접 내려받아야 할 수 있습니다. 데이터셋별 로딩 방법은 데이터 준비 단계에서 확인합니다. (`TODO`)

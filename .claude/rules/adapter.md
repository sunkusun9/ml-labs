---
paths:
  - "mllabs/adapter/**"
  - "mllabs/sampler/**"
  - "mllabs/nn/**"
  - "tests/test_adapter*.py"
  - "tests/test_nn.py"
  - "tests/test_sampler.py"
---

## Adapter 인터페이스
- `get_params(params, logger)`: 모델 생성 파라미터
- `get_fit_params(data_dict, params, logger)`: fit 파라미터 — base: X/y를 `unwrap()` 후 반환
- `get_process_data(data)`: `process()` 입력 데이터 변환 — base: `unwrap(data)`
  - `LightGBMAdapter`: polars→pandas 변환 (LightGBM polars 미지원); `early_stopping` dict 수락 → 내부에서 `lgb_early_stopping` 콜백으로 변환 (params에 콜백 인스턴스를 넣을 수 없으므로 이 dict 형태가 유일한 지정 방법)
  - `CatBoostAdapter`: `_catboost_supports_polars()` (>=1.3.0) 기반 분기 — 구버전이면 polars→pandas (`get_fit_params`도 동일 적용)
- **`eval_set`의 sample weight**: `sample_weight` edge가 있으면 train 쪽은 원래도 `fit_params['sample_weight']`로 갔지만, `eval_mode`(`'valid'`/`'both'`)가 만드는 `eval_set`의 validation 쪽은 지금까지 weight가 안 실렸다 — `valid_data['sample_weight']`를 아무도 안 읽었기 때문. 이제 셋 다 읽는다
  - **LightGBM/XGBoost**: `eval_set`과 같은 순서의 weight 리스트 — `ModelAdapter._eval_weight_list(train_w, valid_w, eval_mode)`(`_base.py`, 두 어댑터 공유)가 `'valid'`→`[valid_w]`, `'both'`→`[train_w, valid_w]`로 위치를 맞춰 만든다. 한쪽만 있으면 없는 자리는 `None`(그 eval_set만 uniform weight — 자리를 비우면 `eval_set`과 길이가 어긋나므로 그대로 유지). 양쪽 다 없으면 파라미터 자체를 안 만든다(`eval_sample_weight`/`sample_weight_eval_set`, 기존 무weight 동작과 100% 동일). LightGBM은 `fit_params['eval_sample_weight']`, XGBoost는 `fit_params['sample_weight_eval_set']`
  - **CatBoost**: 별도 weight 파라미터가 없다 — weight는 `Pool`에 귀속된 속성이라, train/valid 중 하나라도 weight가 있으면 `eval_set` 전체를 `Pool(X, y, weight=w)`(`w=None`도 허용, uniform) 리스트로 통일하고, 아무 쪽도 없으면 지금처럼 plain tuple 그대로 둔다(불필요하게 Pool을 안 만듦)
  - **`NNAdapter`(`mllabs.nn`)도 같은 공백을 갖고 있었다** — "mllabs.nn 패키지" 섹션 `fit`의 `eval_sample_weight` 참조
- `result_objs`: `{name: (callable, mergeable_bool)}`
- **`stack_evals_result(evals_result)`(`_base.py`)**: `{split: {metric: [iteration별 값]}}` → 하나의 stacked Series. XGBoost/LightGBM/CatBoost/NN 네 어댑터의 `_get_evals_result`가 전부 이걸 쓴다
  - **한 split 안에서 metric 곡선 길이가 달라도 된다** — 각 곡선을 `pd.Series`로 감싸므로 iteration 인덱스로 정렬되고 짧은 쪽은 NaN으로 패딩됨. (`pd.DataFrame({metric: list})`로 만들면 `ValueError: All arrays must be of the same length`) 실제 사례: CatBoost `eval_metric='AUC'` + early stopping에서 loss와 AUC의 기록 길이가 어긋남
  - **`.stack()` 뒤의 `.dropna()`는 명시적이어야 한다** — 패딩된 자리를 남길지 떨굴지가 pandas 버전에 따라 달라서, 기본값에 기대면 같은 코드가 환경에 따라 다른 모양을 낸다. 떨구는 쪽으로 고정: CatBoost는 AUC를 validation에만 기록해서 `(iter, 'AUC', 'learn')`이 전 iteration NaN인데, 이게 남으면 `ModelAttrCollector.get_attrs_agg`의 groupby/mean에 섞여 들어간다
  - 빈 `evals_result`는 빈 Series
- `__eq__`: `type(self) is type(other) and self.__dict__ == other.__dict__`
- `__hash__`: `id(self)` — set/dict 키로 사용 가능
- **adapter 지정 방식** (`set_grp`/`set_node`의 `adapter=`): `"module.ClassName"` 문자열 / `{"__ref__": ..., "__params__": {...}}` / `None`만 허용(**인스턴스는 `TypeError`**) — **저장 시점엔 resolve 안 함**, `_node_processor.py`가 인스턴스 생성 시 `resolve_node_adapter(processor, adapter)`로 resolve
  - `resolve_node_adapter(processor, adapter_spec)`: `adapter_spec` 있으면 `resolve_instance(adapter_spec)`, 없으면 `get_adapter(processor)`(processor 클래스명 기반 디폴트 — 문자열이면 `rpartition('.')[-1]`로 bare/`"module.ClassName"` 둘 다 처리, 클래스/인스턴스면 `.__name__`/`.__class__.__name__`)
  - GPU 판정은 `needs_gpu(spec)`(`adapter/__init__.py`) 하나다 — 노드/Trial/Predictor 모두 job 생성 시점에 이름당 1회 판정해 `Job.need_gpu`에 박아 넣는다(executor 쪽엔 GPU 판정 캐시가 없다 — job 리스트가 이미 분류돼 있음)
  - **GPU 파라미터 주입도 같은 판정을 쓴다** — 각 어댑터의 `get_params`는 `gpu_id_list`가 있고 `get_gpu_usage(params) != GPU_NO`일 때만 `inject_gpu_id`를 부른다. CPU로 판정된 job도 GPU를 가진 프로세스에서 돌 수 있어서(단일 프로세스, 유휴 GPU 워커) 프로세스에 GPU가 있다는 것만으로는 근거가 안 된다
  - GPU를 받았는데 `need_gpu`인 job이 하나도 없으면 `_common.note_unused_gpu`가 `logger.info`로 알린다(기본 로거는 `warning`을 화면에 안 보여줘서)
- **CPU 스레드 분배(`n_threads`)**: `_execute_multi`가 `가용 코어 // 워커 수`(최소 1)를 `ProcessWorker`에 넘기고, `get_params(..., n_threads=)`로 어댑터에 닿는다. LightGBM/XGBoost는 `n_jobs`, CatBoost는 `thread_count`에 넣되 **사용자가 스레드 수를 (별칭으로라도) 지정했으면 안 건드린다**. 워커마다 전 코어를 잡으면 서로 밀어내 수십 배 느려지기 때문. 단일 프로세스는 `None` — 라이브러리 기본값 그대로. `get_fit_params`에는 안 넘어간다
- **레지스트리** (`adapter/__init__.py`): `MODEL_ADAPTERS`(모델명→인스턴스), `get_adapter(model_or_name)`. `NNAdapter`는 TF를 top-level import하므로 **지연 로드** — `_LAZY_ADAPTERS`(`NNClassifier`/`NNRegressor`)로 first-use 시 인스턴스화·캐시, 모듈 `__getattr__`로 `NNAdapter` 심볼 노출 → `import mllabs`가 TF를 끌어오지 않음

## Sampler (`sampler/` 패키지)
- **Sampler** (`_base.py`): 기본 클래스 — `sample(fit_params) → fit_params` 인터페이스
- **ImbLearnSampler** (`_imblearn.py`): imblearn `fit_resample` 래퍼
  - `__init__(sampler)`: imblearn sampler 인스턴스 주입
  - `sample(fit_params)`: `fit_params['X']`/`['y']`로 `fit_resample` 호출 후 X, y 교체하여 반환
  - `sample_weight`가 있으면 sampler의 `sample_indices_`로 같이 고른다. 행을 새로 만드는 sampler(SMOTE류)는 그 속성이 없고 새 행의 weight를 알 수 없으므로 `ValueError`
- 사용법: node `params`에 `mllab_sampler` 키로 Sampler ref 지정 → `_node_processor`가 fit/fit_process 전에 `sample()` 호출; estimator에 전달 전 키 제거

## mllabs.nn 패키지
- `NNClassifier`, `NNRegressor`: sklearn-compatible TF/Keras 기반 추정기
  - pandas `Categorical` / polars `Categorical`/`Enum` dtype 자동 감지 → embedding 자동 생성
  - `embedding_dims`: `{col: dim}` dict로 per-column override
  - `head`: head factory 클래스 (default=`SimpleConcatHead`), `head_params`: head factory에 전달할 kwargs dict
  - `hidden`: `DenseHidden` 인스턴스 또는 dict (kwargs로 전달) 또는 None(기본값)
  - `fit(X, y, eval_set=None, callbacks=None, sample_weight=None, eval_sample_weight=None)`: constructor callbacks + fit callbacks + early stopping 순서로 합산
    - **`eval_sample_weight`**: `eval_set`의 (유일한) validation 쪽 weight — `_make_tf_dataset`이 `sample_weight`가 있으면 `(inputs, target, weight)` 3-tuple `tf.data.Dataset`을 만들고, Keras `Model.fit`은 `validation_data`로 받은 데이터셋이 3-tuple이면 val_loss/val_metrics에 그대로 적용한다. LightGBM/XGBoost의 `eval_sample_weight`/`sample_weight_eval_set`처럼 위치 리스트가 아니라 **배열 하나**인 이유는 NN의 `eval_set`이 애초에 항목 하나뿐이라서(그 셋엔 있는 `'both'`처럼 train을 두 번째 eval_set으로 넣는 개념 자체가 없음)
    - **`validation_fraction>0`(명시적 `eval_set` 없이 자동 분할)일 때도 같은 문제가 있었다** — `_split_val`이 `sample_weight`를 `train_idx`로만 슬라이스하고 `val_idx` 쪽은 버렸다. 이제 `sw_val`도 같이 잘라 `val_ds`에 넣는다. 이건 어댑터의 `valid_data`와 무관한, `NNEstimator` 자체의 train-pool 자동 분할 기능이라 별개 경로다
  - `random_state`: 검증 분할·셔플에 더해 weight 초기화·dropout까지 고정(`_seeded`). `set_random_seed`가 전역이라 numpy/python 상태는 fit 뒤에 되돌리지만 TF 전역 seed는 남는다
  - `best_epoch_`: early stopping이 찾은 epoch(쓰지 않았으면 마지막 epoch)
  - 문자열 범주의 결측은 `[UNK]`로 바꿔 넣어 `StringLookup`의 OOV 자리로 간다
  - `evals_result_`: `{'train': {metric: [...]}, 'valid': {metric: [...]}}` (history 저장)
  - Pickle: `__getstate__`/`__setstate__` — weights만 저장, `col_info_` 기반 architecture 재빌드
- 컴포넌트: `SimpleConcatHead`, `FTTransformerHead`, `DenseHidden`, `LogitOutput`, `BinaryLogitOutput`, `RegressionOutput`
  - `FTTransformerHead`: Feature Tokenizer + Transformer head
    - cat embedding → d_model projection, cont feature → per-feature learned (w, b) tokenization
    - CLS token prepend + N × FTBlock (pre-LN, MHA + FFN/GELU, residual dropout) → CLS token 반환
    - 파라미터: `d_model=192`, `n_heads=8`, `n_layers=3`, `ffn_factor=4/3`, `attention_dropout=0.2`, `ffn_dropout=0.1`, `residual_dropout=0.0`
- `NNAdapter` (`adapter/_nn.py`): eval_set 전달(+ `valid_data['sample_weight']`가 있으면 `eval_sample_weight`도) + `_ProgressCallback` (epoch 진행률 로깅) + `evals_result` result_obj

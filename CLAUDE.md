# CLAUDE 동작
니가 구사한 코드는 왠만한 건 다 파악 가능해. 주석은 나중에 한꺼번에 만들꺼야, 만들지마
함수나 메소드 가이드도 나중에 할꺼야.

작업 관리는 GitHub Issues로 한다. TODO.md 같은 파일은 만들지 마라.
Git 관련 내용(커밋 메시지, PR, 이슈 코멘트)은 영어로 작성한다.
커밋 메시지에 "Co-Authored-By" 넣지 마라. PR에 "Generated with Claude Code" 같은 광고성 메시지 넣지 마라.

코드 검증은 `tests/`에서 적절한 `.py`를 찾아 테스트 케이스를 추가하여 진행한다. `python -c` 같은 임시 실행은 하지 않는다.

`gh issue view <num>`는 반드시 `--json`을 붙인다 (없으면 exit code 1). 예: `gh issue view 40 --json title,body,comments`

## 이 문서와 `.claude/rules/`
- **여기에는 모든 작업에 필요한 것만 둔다.** 모듈 하나의 설명은 아래 표의 `.claude/rules/{주제}.md`에 쓴다. 200줄을 넘기지 않는다
- rules 파일은 맨 위 `paths`에 맞는 파일을 Read/Edit/Write로 열 때만 읽힌다. **`grep`이나 `sed`로만 본 코드에는 안 읽히므로, 고치거나 설계를 말하기 전에 직접 연다**
- 본문의 `"..." 섹션`이 다른 파일에 있으면 `grep -rn '^#.*이름' .claude/rules`로 찾는다
- 모듈을 만들거나 옮기면 `paths`와 아래 표도 고친다. 파일 하나는 3만 자를 넘기지 않는다 (너무 크면 앞부분만 읽힌다)
- **현재 구조만 기술한다.** 변경 이력·날짜·"예전엔 이랬다"는 git log와 GitHub Issues의 몫이다. 설계 근거(왜 이 모양인가)는 현재 코드를 이해하는 데 필요할 때만 현재형으로 남긴다

# mllabs

## 아키텍처 개요
```
Project(path, cache_maxsize)         경로·데이터·캐시 소유 + 관리 목록
  ├─ datasets ──DataStore──►          이름별 버전 데이터셋 (data/). Experimenter/Trainer/Collector가 이름+버전으로 바인딩
  ├─ code ──CodeStore──►             직접 만든 클래스·함수의 버전 (code/). 정의에 `project.<이름>.<클래스>`로 쓴다
  ├─ pipeline ──build()──► Pipeline 프로젝트당 하나. 빌더가 워킹카피, build가 publish
  │              draft()──► Pipeline 같은 스냅샷, 등록 안 함 (채택 불가)
  ├─ analysis ──metric(exp, col)──► MetricAnalyzer  수집된 결과를 읽어 요약·비교 (저장 없음)
  │           ──stacking(exp, col)─► StackingAnalyzer  블렌드 채점
  ├─ issues / findings / probes      할 일과 진행 / 알아낸 것 / 빠른 실험의 코드와 결과
  ├─ content / artifacts             글과 코드로 된 문서 하나 / 밖에 내놓는 완성품
  ├─ TrialStore                     Trial 정의 + 실행 이력 (프로젝트 전역 — 결과 비교가 목적)
  ├─ ProjectStore                   이름 목록만 (experimenters / trainers / vars)
  ├─ experimenters{name: Experimenter}   CV 실험 (exp/{name}/) — Trial을 평가
  │    ├─ ExperimenterStore         meta + splitter + pipeline.pkl (이 Experimenter만)
  │    ├─ NodeStore                 노드 아티팩트 + 실행 이력 (이 Experimenter만)
  │    └─ Collectors ──CollectorStore──► Collector 정의 → 재조립. CollectHist가 수집 이력
  └─ trainers{name: Trainer}        전체 데이터 학습 (trainers/{name}/) — Predictor를 학습
       ├─ TrainerStore              meta + splits + pipeline.pkl (이 Trainer만)
       ├─ NodeStore 둘              노드용 / Predictor용
       ├─ PredictorStore            Predictor 정의 (이 Trainer만 — 비교할 일이 없어서)
       └─ to_inferencer() ──► Inferencer  학습된 processor를 새 데이터에 적용. 프로젝트가 저장하지 않는다
```

- **노드**는 전처리이고 Pipeline에 담기는 유일한 종류다. **Trial**(평가받는 후보)과 **Predictor**(Trainer가 학습하는 결정)는 Pipeline 밖에 있다. 셋 다 `ProcessorSpec` 하나로 실행된다
- **Experimenter/Trainer는 Project 없이 열 수 있다** — 자기에 대한 것은 전부 그 디렉토리 안에 있다(`load_experimenter(path, datastore)` / `load_trainer(path, datastore)`). 예외는 `DataStore`의 데이터셋과 `CodeStore`의 코드이고, 열 때 주입받는다

## 어디서나 지킬 것
- **정의에는 산 객체를 넣지 않는다.** `processor`는 `"module.Class"` 문자열, `adapter`와 params 속 객체는 문자열이나 `{"__ref__": ..., "__params__": {...}}`. 실제 값으로 푸는 것은 실행할 때다
- **edges는 DSL 문자열이다.** DataSource를 가리킬 땐 컬럼 이름을 직접 쓴다(`{a, b}`)
- **이름이 식별자이고, 같은지는 값으로 비교한다.** 해시나 전역 변경 번호를 두지 않는다
- **`set_grp`/`set_node`는 변경이 있으면 전체 필드를 대입한다.** 유지할 필드도 다시 준다
- **Trial은 아티팩트를 남기지 않는 기록이다.** 버전이 바뀌어도 끝난 Trial을 지우거나 다시 돌리지 않는다
- **저장은 바로 한다.** 컴포넌트마다 write-through라 `Project.save()`가 없다. 여러 개를 바꿀 땐 전부 검사한 뒤에 쓴다
- Experimenter/Trainer 디렉토리를 바꾸는 작업은 lock을 잡고, 조회는 lock 없이 디스크에서 읽는다
- 저장 형식이 바뀌어도 마이그레이션을 만들지 않는다
- 테스트에서 문자열로 가리킬 processor는 `tests/mock.py`에 둔다

## 코드와 설명의 자리
모듈은 따로 적지 않으면 `mllabs/` 아래다.

| `.claude/rules/` | 다루는 것 | 코드 |
|---|---|---|
| `project.md` | Project, 레지스트리 | `_project.py` `_project_store.py` `_runs.py` |
| `pipeline.md` | 빌더와 Pipeline, ProcessorSpec, edges DSL, 컬럼 selector, 버전, staleness, lazy resolution | `_pipeline.py` `_pipeline_store.py` `_edge_dsl.py` `col.py` `_describer.py` `_serialize.py` |
| `trial.md` | Trial과 생성기, TrialStore, 재현 가능 상태, 버전 스탬프 | `_trial.py` `_trial_store.py` |
| `experimenter.md` | Experimenter, 노드/Trial 상태, 기록 조회, 작업 lock, OS 로그 | `_experimenter.py` `_runner.py` `_records.py` `_lock.py` `_os_log.py` |
| `trainer.md` | Trainer, Predictor, Inferencer | `_trainer.py` `_predictor.py` `_predictor_store.py` `_inferencer.py` |
| `execution.md` | 노드 아티팩트, fold별 데이터 흐름, Processor, 단일/멀티 실행 | `_store.py` `_flow.py` `_node_processor.py` `_executor.py` `_tracker.py` |
| `data.md` | DataStore, 캐시, 데이터 바인딩과 버전 이동 | `_data_store.py` `_cache.py` |
| `code.md` | 프로젝트 코드의 버전과 import | `_code.py` |
| `collector.md` | Connector, Collector, 분석기 | `_connector.py` `collector/` `analysis/` |
| `adapter.md` | Adapter, Sampler, 신경망 | `adapter/` `sampler/` `nn/` |
| `records.md` | 이슈, finding, 콘텐츠, Artifact, probe, 참조(`@kind:name`) | `_issues.py` `_findings.py` `_content.py` `_artifacts.py` `_probes.py` `_refs.py` `_view.py` `_text_records.py` `_files.py` |
| `support.md` | DataWrapper, 직렬화, 공용 함수, 내장 processor와 filter | `_data_wrapper.py` `_serialize.py` `_common.py` `_directory_store.py` `_logger.py` `processor/` `filter/` |
| `storage.md` | 디스크의 파일 배치 | `*_store.py` `_runs.py` |
| `mllabd.md` | 서버, `mllabs` 명령, 화면, 에이전트 파일 | `/mllabd/` `/mllabs_client.py` |

## 패키지 정보
- PyPI 패키지명: `ml-labs`, Python 패키지: `mllabs/`, `mllabd/`, 모듈 `mllabs_client.py`. setuptools, Python >=3.10
- optional deps: `xgboost`, `lightgbm`, `catboost`, `shap`, `polars`, `tensorflow`, `parquet`, `server`, `all`, `dev`
- 릴리즈: `v*` 태그 push → GitHub Actions (`publish.yml`) → 테스트(3.10/3.11/3.12) → mllabd 화면 빌드 → build → PyPI 자동 배포 (OIDC)

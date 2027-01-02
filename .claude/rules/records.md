---
paths:
  - "mllabs/_issues.py"
  - "mllabs/_refs.py"
  - "mllabs/_findings.py"
  - "mllabs/_content.py"
  - "mllabs/_artifacts.py"
  - "mllabs/_probes.py"
  - "mllabs/_view.py"
  - "mllabs/_text_records.py"
  - "mllabs/_files.py"
  - "tests/test_issues.py"
  - "tests/test_findings.py"
  - "tests/test_content.py"
  - "tests/test_artifacts.py"
  - "tests/test_probes.py"
  - "tests/test_text_records.py"
---

### Issues (`_issues.py`) / 참조 (`_refs.py`)
가설 → Trial → 결론을 잇는 기록. **`issue.md`가 원본이고 db는 없다** — 판단은 다시 계산할 수 없으므로 db 스키마와 무관한 파일로 두고, 손으로 고쳐도 된다. `prj/`는 전부 `.gitignore` 대상이다.

- `project.issues`: `add(title, body, files)` → 번호 / `note` / `close(id, status, conclusion)` / `reopen(id, reason)` / `edit(id, old, new)`(정확히 한 번 나오는 부분만 치환, 이미 본문에 있던 참조는 모르는 종류(`@bob:x`)라도 다시 검사하지 않는다 — `replace_refs(known=)`) / `get` → `Issue` / `list(status=, ref=)` → dict 리스트 / `file(id, name)` → 경로 / `check()` → 깨진 참조·파일·상태
- 상태는 `open`/`supported`/`rejected`/`inconclusive`. 노트·결론은 본문 끝에 시각 제목을 달아 이어 붙이고, 앞의 내용은 `edit`로만 바뀐다. 머리말 값은 JSON이고 모르는 키는 보존한다
- **본문의 `@kind:name`이 곧 연결이다** — 별도 링크 테이블이 없고 `list(ref=)`가 파일을 훑는다. 종류: `trial`/`issue`/`data`/`pipeline`/`node`/`exp`/`trainer`/`collector`/`predictor`/`file`/`probe`/`finding`/`section`/`artifact`/`code`. 코드 블록·인라인 코드 안은 무시. ASCII 이름이 아니면 `@trial:{이름}`
- **쓸 때 검사하고 버전을 박는다**(`ProjectRefs.pin`): `@data:train` → `@data:train/v1`, `@node:std` → `@node:std/v3`(최신 published). 안 박으면 옛 결론이 새 데이터·새 정의에 대한 말이 된다. 나중에 지워진 대상은 본문에 남고 `check()`가 보고한다
- `Project.resolve('@trial:b16')`: 참조 → 객체. 모든 store를 보는 건 Project뿐이라 여기 있다
- **종류 하나의 뜻은 `_refs.py`의 클래스 하나다**(`KINDS`) — 있는지 확인하고 버전을 박는 `pin`, 객체를 꺼내는 `get`, 이 대상을 포함하는 더 넓은 대상들을 주는 `wider`(버전 없는 이름, probe 결과의 실행 번호. `list(ref=)`가 쓴다). 종류를 추가하면 mllabd의 `SHOWN`(`app.py`), `refs.js`의 `refHref`, `notebooks.py`의 `REF`도 고쳐야 하고, 빠뜨리면 테스트가 실패한다
- **`{{probe:이름/키}}`, `{{probe:이름/번호/키}}`는 쓸 때 값으로 바뀐다**(`probe_value`): 번호가 없으면 성공한 것 중 최신 실행이다(`@probe:이름`은 성공 여부와 무관하게 최신). 제목과 결론에선 바뀌지 않는다. 표는 한 줄을 혼자 차지해야 하고 50행까지, 숫자·문자열은 문장 안에. 출처 `@probe:이름/번호`가 같이 적힌다. 볼 때가 아니라 쓸 때 바꾸므로 `issue.md`만으로 읽힌다
- **`@probe:이름/번호/키`는 결과 하나를 가리킨다**(`split_probe`, 번호가 없으면 성공한 최신 실행). 왼쪽 끝에서 시작해 한 줄에 혼자 있으면 mllabd가 그 자리에 차트·그림·표·값을 펼친다 — 글로 바꿀 수 없는 그래프를 위한 것이라 본문에는 참조만 남는다. 이슈와 finding은 서버가 글을 그 줄에서 나눠 보내고(`split_results` → `parts`), 콘텐츠는 `ref` 블록이다
- 첨부(`files={이름: 값}`): 경로·Figure(`savefig`)·DataFrame(CSV). 본문엔 이름만 쓰면 `files/이름` 링크가 되고, 안 쓴 파일은 끝에 붙는다. 이슈 안에서 이름 재사용은 거부
- 쓰기는 `issues/__lock`을 잡는다 — 노트 하나도 파일 전체를 다시 쓰므로, 안 그러면 동시에 쓴 쪽이 사라진다. 금방 끝나는 일이라 `LOCK_WAIT`(10초)까지 기다린다

### Findings (`_findings.py`)
알아낸 것 하나가 `findings/{id}.md` 하나 — 결론 한 줄(`conclusion`), `status`, `tags` + 본문(근거, 열린 질문). 이슈는 시간순으로 쌓이고, finding은 **지금 맞다고 보는 것**으로 고쳐 쓴다(이전 내용은 안 남는다).

- `project.findings`: `add(conclusion, text, tags, status)` → 번호 / `update(id, ...)`(준 것만 바꾼다) / `edit(id, old, new)` / `get` → `Finding` / `list(status=, tag=, ref=)`(본문 없이 결론만) / `search(words)`(단어가 다 있는 것과 해당 줄) / `check()`. 삭제 메소드는 없다
- 상태는 `tentative`/`confirmed`/`overturned`. 뒤의 둘은 결론이나 본문에 참조가 하나는 있어야 하고, 뒤집을 땐 본문을 새로 줘야 한다
- 저장 형식, 참조 고정, `{{probe:}}`는 이슈와 같은 함수를 쓴다. 첨부는 없다
- 이슈와 finding은 닫지 않은 코드 블록을 거부한다(`closed_code`) — 이슈는 뒤에 노트가 이어 붙어서, 열린 블록이 그 참조까지 코드로 삼킨다. 코드 블록이 시작하는 규칙은 `_refs.FENCE` 하나를 콘텐츠와 같이 쓴다
- **글로 남기는 기록이 함께 쓰는 함수**: `_text_records.py`(머리말, `{{probe:}}` 값, 한 번만 나오는 글 바꾸기, 깨진 참조)와 `_files.py`(번호 목록 `numbered`, 임시 파일을 거쳐 쓰는 `write_text`/`write_json`, 파일 이름 규칙). `_files.py`는 아무것도 import하지 않아서 `CodeStore`도 쓴다

### Content (`_content.py`)
프로젝트당 하나인, 순서 있는 문서. 정의·코드·결과는 프로젝트에 두고 콘텐츠는 참조로 가리킨다 — 한 줄에 혼자 있는 참조는 "여기에 이걸 펼친다", 문장 안의 참조는 언급이다. 목적에 맞는 코드와 표로 완성하는 건 Artifact를 만드는 에이전트의 몫이라 기록을 코드로 바꾸는 규칙을 라이브러리에 두지 않는다. 기록으로 가리킬 수 없는 코드는 직접 쓸 수 있다. 전체를 읽지 않고 필요한 곳만 읽고 고치는 것이 목적이라 모든 메소드가 절이나 블록 단위다.

- `project.content`: `toc(name=, depth=)`/`read(name, block=)` → `Section`·`Block`/`search(words)`(단어가 다 든 블록과 해당 줄)/`check()`, `set_title`/`add`/`update`/`move`/`remove`(목차), `write`/`edit`/`replace`/`insert`/`drop`(내용 — **바뀐 블록 번호를 돌려준다**)
- 저장은 프로젝트 폴더 **옆**의 `{폴더 이름}_content/`: `content.json`(제목 + 목차 트리)과 절마다 `{name}.md`. git에 남기려고 `prj/` 밖에 두고, 이름에 폴더 이름을 넣어 나란한 두 프로젝트가 같은 콘텐츠를 가리키지 않게 한다. lock은 `{prj}/__lock`이라 콘텐츠 폴더에는 안 생긴다
- `load(text)`: 글 하나로 여러 절을 끝에 추가한다(`parse_sections`) — `# [이름] 제목`에서 `#`의 수가 깊이, 바로 아래 `> 요약`. 전부 검사한 뒤에 쓰고, 이미 있는 이름은 거부한다
- 절은 변하지 않는 이름으로, 블록은 절 안의 번호로 가리킨다. 목차 번호는 위치에서 계산한다
- 블록은 세 종류다(`parse_blocks`): 왼쪽 끝에서 시작하는 ` ```python `이 `code`, 왼쪽 끝에서 시작해 한 줄에 혼자 있는 참조가 `ref`, 그 사이가 `text`. 읽은 형태 그대로 쓴다 — 코드 블록을 코드 없는 글로 `replace`하면 거부한다
- 쓸 때 이슈처럼 참조를 검사하고 버전을 박으며, 코드는 문법만 검사한다. `{{probe:}}`는 바꾸지 않는다

### Artifacts (`_artifacts.py`)
프로젝트가 밖에 내놓는 완성품 — 콘텐츠로 만든 노트북 묶음, 임베딩 표, 모델 파일. 올리는 일이 publish다. 이 문서의 다른 곳과 코드(`ArtifactStore`)에서 "아티팩트"는 노드의 `obj.pkl`/`result.pkl`이고 이것과 무관하다.

- `project.artifacts`: `publish(items, title=, to=, note=, sources=)` → `Artifact` / `get(id, version=None)` / `versions(id)` / `list()`(최신 버전만). `to=`는 그 id의 다음 버전이고 이전 버전은 그대로 남는다. 제목만 버전이 아니라 Artifact에 속한다(`artifact.json`). 삭제 메소드는 없다
- `artifacts/{id}/v{n}/`: `record.json` + `files/`. 임시 폴더에 다 쓴 뒤 lock을 잡고 이름을 바꾸므로 일부만 올라가는 일이 없다
- 형식은 `_writer`가 정한다: DataFrame은 Parquet, 배열은 `.npy`, 그림은 PNG, 단순 값은 JSON(NaN과 무한대는 `null`), 경로(문자열도)는 복사. **pickle은 쓰지 않는다** — mllabs 없이도 열려야 해서. 그 밖의 값은 거부
- `sources`는 참조고 다른 글처럼 버전을 박는다. `@section:`은 버전이 없어서 그 절과 아래 절들의 내용을 `record.json`에 같이 남기고, `outdated`가 지금 내용과 비교한다
- 라이브러리는 콘텐츠를 파일로 바꾸는 규칙을 갖지 않는다 — 만드는 건 에이전트의 몫이다

`Project.describe(title=, description=)`는 `project.md`에 프로젝트 소개를 쓴다(준 것만 바꾼다). `title`/`description` property로 읽는다. `status()`에는 제목만 나온다.

### Probes (`_probes.py`)
Trial이 아닌 빠른 실험의 코드·인자·결과를 프로젝트에 남긴다. 함수는 `def f(prj, **인자)`이고 `{이름: 값}`을 돌려준다.

- `project.probes`: `run(name, func=None, **params)` → `Probe`(실패하면 기록하고 다시 던진다) / `run_many(name, func=None, params=[...])` → 리스트(차례로 실행, 실패해도 계속) / `get(name, number=None)` / `list(name=None)` / `names()`. `func`를 생략하면 최신 기록의 코드를 쓴다. 소스 문자열도 받는다(함수 하나만)
- `probes/{name}/{n}/`: `code.py` + `record.json`(상태·인자·시각·에러·단순 값) + `files/`(pickle/PNG/복사한 파일). 실행마다 새 번호, 덮어쓰지 않는다. 삭제 메소드는 없다
- **저장한 코드가 곧 실행한 코드다** — 넘겨받은 함수가 아니라 소스를 빈 네임스페이스에서 `exec`한 것을 부른다. 그래서 바깥 이름은 안 보이고, 돌리기 전에 `symtable`로 찾아 한 번에 거부한다. 직접 만든 `.py`의 import도 거부(코드가 안 남으므로) — 설치 위치(site-packages, editable 설치의 소스 폴더)로 구분
- 같은 프로세스에서 돌므로 이미 import된 모듈은 다시 로딩되지 않고, 그 모듈의 전역 설정도 공유된다
- 저장할 수 없는 값 하나 때문에 나머지를 잃지 않는다 — 경고하고 그 값만 `not stored`
- **`view(값, 'line', x=, y=, hue=)`**(`_view.py`): 결과를 어떤 차트로 볼지 달아 둔다(선택). `record.json`의 그 값 옆에 `view`로 남고 `probe.views`로 읽는다 — `probe[key]`는 그대로 원래 값이다. 없는 열이면 경고하고 view만 뺀다
  - 그리는 코드는 여기 없다 — 차트 이름은 mllabd 화면의 것이라 이름이 맞는지는 검사하지 않는다. 열 이름은 `as_table`이 정한다(인덱스는 `index`, 전부 문자열, MultiIndex는 ` / `로 이음) — 검사와 화면에 보내는 데이터(`table_data`, 5,000행까지 샘플)가 같이 쓴다
- 참조는 `@probe:name` → `@probe:name/3`(쓸 때의 최신 번호), 결과 하나는 `@probe:name/3/key`

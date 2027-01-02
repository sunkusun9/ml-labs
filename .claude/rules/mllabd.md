---
paths:
  - "mllabd/**"
  - "mllabs_client.py"
  - "tests/test_mllabd.py"
  - "tests/test_jobs.py"
  - "tests/test_agent_files.py"
---

## mllabd (프로젝트 서버)
`mllabd ./prj`(`python -m mllabd`). 조회와 이슈 쓰기는 서버가 직접 하고, 실행은 작업 프로세스에 맡긴다. `mllabs`는 이 패키지를 모른다. 한 프로젝트에 서버는 하나다(`jobs/__lock`).

- **`jobs.py`**(서버 쪽)/**`process.py`**(작업 프로세스): 프로젝트를 연 채로 유지되는 프로세스 하나가 작업을 하나씩 차례로 실행한다. 종류는 `build`/`exp`/`probe` — 전용 명령이 없는 일은 전부 probe로 한다(함수가 열려 있는 `prj`를 받는다)
  - 첫 작업 때 띄우고, 죽거나 `restart()`면 다음 작업이 새로 띄운다. 고친 코드는 재시작해야 반영된다
  - 기록은 `jobs/{n}/job.json` + `log.txt`. 상태는 `queued`/`running`/`done`/`failed`/`stopped`(사용자가 멈춤)/`interrupted`(서버가 끝남). 서버가 시작할 때 남아 있는 앞의 둘은 `interrupted`로 바꾼다
  - 중단은 SIGINT, `STOP_WAIT`초 안에 안 끝나면 프로세스 그룹째 kill(워커까지). 새 세션(`setsid`)이라 터미널의 Ctrl+C는 서버만 받는다. 파이프가 닫히면 스스로 끝나므로 서버가 죽어도 남지 않는다
  - `JobLogger`를 `DefaultLogger`의 공유 인스턴스로 끼운다 — probe 안에서 부른 `prj.exp()`도 진행 상황이 보인다
  - 실행과 프로젝트 코드 쓰기(`/api/code/*`)는 토큰이 있어야 한다(Origin만으로는 안 된다 — 같은 컴퓨터의 다른 사용자가 꾸며낼 수 있어서)

- `app.py`: FastAPI. `open_project`가 `project.db`를 확인한 뒤 `Project`를 연다(`Project(path)`는 없는 경로를 만들어 버리므로, 새로 만드는 건 `mllabd DIR --create`뿐). Experimenter를 열면 데이터셋을 읽으므로 어느 화면도 열지 않는다
  - 핸들러는 전부 `async def` — `Project`를 한 스레드에서만 쓰기 위해서다. `/api/env`(`environment.py`)만 `def`다: `Project`를 안 쓰고 `nvidia-smi`를 기다린다
  - `127.0.0.1`에서만 듣고, 다른 Host와 다른 Origin의 쓰기를 거부한다. 본문의 HTML은 실행하지 않고, 래스터 이미지가 아닌 첨부의 주소는 내려받기만 한다
- 표는 30행 30열까지 보내고(`viewer.py`의 `TABLE_ROWS`/`TABLE_COLUMNS`), 화면에서 고르면 주소의 `rows`/`columns`로 더 받는다(1,000행 300열까지). 터미널에 보내는 `/api/show`는 100행이다
- `viewer.py`: `view_file(path, render)` — 파일 하나를 보여줄 내용(JSON)으로 바꾼다. 이슈·probe·아티팩트의 파일 주소에 `/view`를 붙이면 나온다. 종류(`text`/`table`/`markdown`/`notebook`/`image`/`binary`)만 정하고 꾸미는 건 화면의 몫이다. 노트북의 HTML 출력은 표의 태그와 글자만 다시 써서 내보내고, 표가 아니면 같이 저장된 글자로 대신한다
- `records.py`: Trial·Experimenter·파이프라인·프로젝트 코드·데이터셋·Trainer 조회. 각 store와 `ExperimenterRecords`만 읽는다(`project.experimenters`는 데이터를 읽으므로 쓰지 않는다). `leaderboard`(와 `project.status()`)만 Collector를 조립하고 나머지는 안 한다 — metric 함수의 모듈이 서버에 없어도 화면은 나와야 한다. 참조 하나를 조회로 바꾸는 건 `app.py`의 `SHOWN`이다(종류 → 함수. `Project.resolve`는 Experimenter를 열어서 안 쓴다)
- `__main__.py`: 떠 있는 동안 `{prj}/__server.json`(주소·토큰·pid, 0600)을 둔다. 토큰이 틀리면 401 — 남은 파일이 다른 프로젝트의 서버를 가리켜도 그 답을 쓰지 않게. 읽기는 토큰 없이도 된다(브라우저). 쓰기는 맞는 토큰(명령)이나 같은 Origin(브라우저)이 있어야 한다
- **`mllabs_client.py`**(명령 `mllabs`): 서버에 묻고, 이슈를 쓰고, 작업을 맡기는 터미널 명령. 조회는 모든 종류가 `ls`/`show`를 쓰고, `issue`/`finding`/`code` 아래에는 거기에만 있는 동작만 둔다. 표준 라이브러리만 쓰고 `mllabs`를 import하지 않으며(시작이 느려지므로 패키지 밖의 모듈), 프로젝트를 직접 열지 않는다. `--json`은 서버의 답 그대로, 실패는 stderr와 종료 코드 1
- **`agent/`**: ML Agent의 프롬프트(`agents/ml-agent.md`)와 스킬(`skills/`). `mllabs agent install`이 작업 폴더의 `.claude/`로 복사한다 — 원본은 여기고, 이 저장소의 `.claude/`에 설치된 사본은 git에 없다. 설치한 내용의 해시를 `mllabs-agent.json`에 남겨서, 그 뒤에 사용자가 고친 파일은 `--force` 없이는 덮어쓰지 않는다. 명령을 바꾸면 여기 적힌 명령도 고친다(`tests/test_agent_files.py`가 이름만 확인한다)
- `frontend/`: React + Vite + Mantine(JSX, 해시 라우팅), 화면 언어는 영어. `npm run build`가 `mllabd/static/`에 쓴다 — git에는 없고 패키지에는 들어가므로, 소스로 쓸 땐 한 번 빌드해야 한다
  - 차트는 `visuals.js`의 `VISUALS`에 이름으로 등록한다 — 이름, 받는 설정, 처음 설정, ECharts option을 만드는 함수. 하나 더하면 화면의 선택 목록에도 나온다. ECharts는 `Chart.jsx`에서만 import해서 차트를 처음 열 때 불러온다
  - 파이프라인 그래프의 자리는 `graphLayout.js`가 정한다 — 가로는 노드의 깊이, 세로는 그룹마다 따로 쓰는 구역이라 그룹의 네모에는 그 그룹의 노드만 들어간다. 상위 그룹은 빌드한 Pipeline에 없어서 서버가 `v{n}_builder.db`에서 읽는다
  - 계속 늘어나는 목록(이슈·finding·작업·probe·Trial·아티팩트)은 `common.jsx`의 `usePages`로 30행씩 나눈다. 서버는 전부 보내고 화면에서 자른다 — 검색과 개수가 전체를 대상으로 해야 해서다. 쪽 번호는 그때의 필터와 같이 `sessionStorage`에 남아서, 기록을 보고 돌아오면 그 쪽이고 필터가 다르면 첫 쪽이다
  - 표의 행·열 수를 고르는 건 `Sized.jsx` 하나가 맡는다. 화면 하나의 에러는 `App.jsx`의 `Boundary`가 받아서 메뉴는 남는다
  - 파일 주소로 가는 링크는 어느 화면에 있든 `FileWindow.jsx`가 클릭을 받아 창으로 연다. `download`가 붙은 링크는 그대로 내려받는다. 코드는 `Source.jsx`로 그리고, highlight.js는 코드를 처음 보일 때 불러온다
  - 글에 펼친 결과는 설정(표/차트 선택, 차트 설정)을 숨기고 그린다. `ChartSettings.jsx`의 스위치 하나가 finding·이슈·콘텐츠에 같이 적용되고 `localStorage`에 남는다. probe 화면은 언제나 설정을 보인다
- `markdown.py`: 모든 글을 HTML로 바꾸는 `render` 하나. `$...$`/`$$...$$`는 `<code class="math">`로 내보내고 `formulas.js`가 KaTeX로 그린다(수식이 있을 때만 불러온다). 못 읽는 수식은 코드로 남는다. markdown-it 플러그인을 쓰지 않는 이유는 글이 숫자로 끝나면 맨 앞의 수식을 놓쳐서다
- 테스트는 `tests/test_mllabd.py`(API와 `mllabs` 명령), `tests/test_jobs.py`(작업 프로세스). 화면은 `frontend/test/`를 `npm test`(Node 내장 러너)로 돌린다 — 외부 패키지는 맞다고 보고 직접 짠 계산만 확인하며, CI에 브라우저는 없다. 그래서 확인할 계산은 JSX와 패키지를 import하지 않는 `.js`(`refs.js`, `format.js`, `visuals.js`, `graphLayout.js`)에 둔다

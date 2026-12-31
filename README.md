# Picky

AI Agent와 SO-101 로봇팔을 이용한 자연어 기반 pick & place 프로젝트입니다. 웹에서 상품을 요청하면 Gemini Robotics ER 2로 상품을 식별하고, SO-101으로 집어 배출구에 전달하는 서비스를 목표로 합니다.

**팀원은 작업을 시작하기 전에 [Git 협업 가이드](GITGUIDE.md)를 반드시 읽어 주세요.**

웹 기본 화면, API 상태 확인, Agent 초기화와 별도로 MuJoCo에서 SO-101 작업을 실행하고 시연 데이터를 수집할 수 있습니다.

## Conda 설치

이 문서는 Agent(에이전트), LeRobot, MuJoCo를 함께 실행하는 Conda 환경을 기준으로 합니다. [Miniforge 공식 설치 안내](https://github.com/conda-forge/miniforge#install)에서 운영체제와 CPU에 맞는 설치 파일을 받으세요.

- **macOS**에서는 `.pkg` 설치 파일을 실행한 뒤 새 터미널을 엽니다.
- **Windows**에서는 `.exe` 설치 파일을 실행한 뒤 시작 메뉴에서 **Miniforge Prompt**를 엽니다.
- **Linux**에서는 `.sh` 설치 파일을 `bash`로 실행합니다. 설치 과정에서 셸 초기화를 선택한 뒤 새 터미널을 엽니다.

설치가 끝났거나 Conda가 이미 설치되어 있다면 다음 명령으로 확인합니다.

```sh
conda --version
```

## 저장소와 `picky` 환경 준비

Git이 설치된 터미널에서 저장소를 받습니다.

```sh
git clone --branch develop https://github.com/hnuu785/Picky.git
cd Picky
```

저장소 루트에서 `picky` 환경을 만들면 FastAPI, Gemini SDK, LeRobot과 로컬 시뮬레이션, 로봇 제어, Dataset(데이터셋) 패키지가 설치됩니다. LeRobot의 commit(커밋)은 [requirements.txt](requirements.txt)에, MuJoCo 버전은 [시뮬레이션 패키지 설정](picky-packages/sim/pyproject.toml)에 고정합니다.

```sh
conda env create -f environment.yml
conda activate picky
```

이미 `picky` 환경이 있다면 저장소 루트에서 `conda env update -n picky -f environment.yml`을 실행해 로컬 패키지와 의존성을 갱신합니다. 시뮬레이션을 이전 이름으로 설치했다면 `picky` 환경을 활성화한 뒤 `python -m pip uninstall picky-sim`으로 기존 패키지를 제거하고 갱신합니다.

## 빠른 시작

웹과 API는 Docker에서 실행됩니다. [Docker Compose](https://docs.docker.com/compose/install/)를 설치하고 Docker를 실행한 뒤, 저장소 루트에서 두 서비스를 함께 시작합니다.

```sh
docker compose up --build --wait
```

- 기본 포트에서 Picky 웹 화면은 <http://localhost:3000>에서 엽니다. 포트를 바꾸려면 루트 `.env`의 `PICKY_WEB_PORT`를 설정합니다.
- API 상태는 웹 주소에 `/api/health`를 붙여 확인합니다. `{"status":"ok"}`가 나오면 웹을 통한 API 연결도 정상입니다.

종료하려면 저장소 루트에서 `docker compose stop`을 실행합니다.

## 구성

| 경로 | 역할 | 실행 환경 |
| --- | --- | --- |
| `picky-fe/` | 웹 화면과 `/api` 요청 전달 | Next.js, Node.js 24, npm |
| `picky-be/` | API 서버 | FastAPI, Python 3.12 |
| [`picky-packages/agents/`](picky-packages/agents/README.md) | ACT, GPT, Gemini, SmolVLA의 모델별 코드와 문서, SO-101 공통 설정 | Conda `picky` |
| [`picky-packages/dataset/`](picky-packages/dataset/README.md) | 시연 수집, Dataset(데이터셋) 저장 및 공통 검증, Hugging Face Hub 동기화 | Python 패키지 `dataset` |
| [`picky-packages/sim/`](picky-packages/sim/README.md) | MuJoCo 장면과 에셋, 물리, 카메라, 성공 판정 | Python 패키지 `sim` |

시연 수집과 저장은 [dataset](picky-packages/dataset/README.md)에서 진행합니다. 소프트웨어 조작 방법은 [ACT 안내](picky-packages/agents/act/README.md), 장비와 준비 자세는 [공통 로봇 설정](picky-packages/agents/robot-config.json)에서 확인할 수 있습니다.

## Agent와 MuJoCo

저장소 루트에서 MuJoCo 장면이 로드되는지 확인합니다.

```sh
python -c "from sim.task import PickyTask; print(len(PickyTask().toys), 'toys')"
```

Agent를 확인하려면 루트에 `.env`가 없는 경우 [.env.example](.env.example)을 `.env`로 복사하고 `GEMINI_API_KEY`를 입력합니다. 키는 로컬 `.env`에 보관합니다.

```sh
python picky-packages/agents/gemini/main.py
```

Agent 명령은 클라이언트 초기화 결과를 출력한 뒤 종료합니다. `--robot`을 붙이면 LeRobot과 카메라, Serial(직렬 통신)용 Python 모듈도 불러옵니다. 두 실행 모두 `GEMINI_API_KEY`가 필요합니다.

## 웹과 API 소스 수정

Docker Compose를 중지한 다음, 저장소 루트에서 FastAPI 개발 서버를 시작합니다.

```sh
python -m uvicorn main:app --app-dir picky-be --reload --reload-dir picky-be
```

Node.js 24가 설치된 상태에서 다른 터미널을 열고, 저장소 루트에서 Next.js 개발 서버를 시작합니다.

```sh
cd picky-fe
npm ci
npm run dev
```

### SO-101과 카메라 연결

장비를 연결한 PC에서 `picky` 환경을 활성화한 뒤, 저장소 루트에서 포트와 카메라 ID를 확인합니다.

```sh
lerobot-find-port
lerobot-find-cameras opencv
```

카메라 명령이 저장한 테스트 프레임은 기본적으로 `outputs/captured_images/`에서 볼 수 있습니다. 장비 보정은 [LeRobot SO-101 안내](https://huggingface.co/docs/lerobot/so101)를, Leader(조작용 로봇 팔)로 시뮬레이션을 조작하는 방법은 [ACT 안내](picky-packages/agents/act/README.md#so-101-teleoperation원격-조작)를 참고합니다.

## LAN 배포와 서버 교체

현재 Docker Compose는 웹 화면과 FastAPI 상태 확인용 서버를 실행합니다. Gemini 초기화, 장비 점검, 시연 수집은 위 안내에 따라 별도로 실행합니다.

팀원에게 웹 화면을 공유하려면 서버의 루트 `.env`에 `PICKY_BIND_HOST=0.0.0.0`을 설정합니다. 방화벽에서 같은 네트워크의 웹 포트 접근을 허용한 뒤 `docker compose up --build --wait`를 실행합니다. 팀원은 `http://<서버-PC의-LAN-IP>:3000`으로 접속합니다. `PICKY_WEB_PORT`를 바꿨다면 해당 포트를 사용합니다.

웹과 API를 다른 PC로 옮길 때는 같은 Git commit(커밋)과 Docker를 준비하고 루트 `.env`에 접속 설정을 옮깁니다. 새 PC에서 Compose를 실행한 뒤 다른 PC에서 웹과 `/api/health`를 확인하고 새 주소를 공유합니다.

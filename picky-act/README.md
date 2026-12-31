# Picky ACT

SO-101이 봉제인형 12개 중 하나를 오른쪽 위 수거함으로 옮기는 MuJoCo 환경입니다. 인형은 모양이 고정된 Rigid Body(강체)입니다. 실물 SO-101 Leader(조작용 로봇 팔)로 MuJoCo의 Follower(추종 로봇 팔)를 움직일 수 있습니다. 연습 모드에서는 아무 인형이나 옮기면 됩니다. `--record`에서는 목표를 무작위로 뽑거나 한 종류로 고정하고, 목표 인형만 수거함에 넣은 시연을 ACT와 SmolVLA 학습용으로 저장합니다.

## 실행

기존 Picky 저장소의 Conda 환경에서 다음과 같이 실행합니다. 변환된 파일을 함께 제공하므로 다시 내려받을 필요가 없습니다.

```sh
conda activate picky
cd picky-act
python main.py
```

macOS에서는 실행기가 같은 환경의 `mjpython`으로 자동 전환합니다. 첫 화면은 일시 정지 상태입니다. 키보드를 영문으로 설정하고 MuJoCo 창에 포커스를 둡니다.

| 키 | 동작 |
| --- | --- |
| 2 | 오른쪽 위 손목 화면을 켜거나 끄기. 손목 화면이 전체 화면일 때는 상단 시점과 손목 화면을 함께 표시 |
| V | 전체 작업대, 상단, 손목, 인형 근접, 삼각대 포함 전경 순으로 전환 |
| F | 마우스로 회전하고 확대할 수 있는 자유 시점 |
| P | 물리 시뮬레이션 재생 또는 일시 정지 |
| R | 준비 자세를 다시 읽고 인형 배치와 로봇을 초기화. `--record`에서는 목표 설정도 다시 읽음 |

```sh
python main.py --camera Third-Cam
python main.py --camera wrist_cam
python main.py --render
python -m unittest -v
```

`python main.py --camera Third-Cam`으로 Leader 없이도 Picture-in-Picture(화면 속 화면) 배치를 확인할 수 있습니다. `--render`는 두 화면을 합치지 않고 다섯 시점을 각각 1600 × 1200으로 렌더링해 `outputs/`에 저장합니다. 테스트는 창을 열지 않습니다. 검증한 환경은 Python 3.12, MuJoCo 4.0.1, NumPy 2.2.6, Pillow 12.3.0입니다.

## SO-101 Teleoperation(원격 조작)

[config.json](config.json)에서 SO-101 Leader의 USB Serial Port(직렬 포트), Calibration ID(보정 파일 이름), 가상 Follower의 Ready Pose(준비 자세)를 설정합니다.

```json
{
  "port": "/dev/tty.usbmodem5B901500181",
  "leader_id": "pickagent_leader",
  "target_toy": "random",
  "huggingface": {
    "username": "",
    "dataset_name": "picky-plush",
    "private": true
  },
  "ready_pose_deg": {
    "shoulder_pan": -5,
    "shoulder_lift": -80,
    "elbow_flex": 20,
    "wrist_flex": 85,
    "wrist_roll": -90,
    "gripper": 23
  }
}
```

- `port`에는 `picky-act`에서 `python main.py --list-ports`로 확인한 장치 경로 전체를 입력합니다. `null`로 설정하면 USB 포트가 하나일 때 자동 선택합니다.
- `leader_id`에는 해당 Leader의 LeRobot 보정 파일 이름에서 `.json`을 빼고 입력합니다.
- `ready_pose_deg`의 여섯 값은 모두 Degree(도) 단위입니다. `gripper`도 MuJoCo 집게 각도를 입력합니다. 기본값 23°는 LeRobot의 0~100 범위에서 약 30에 해당합니다.
- 준비 자세를 바꾸려면 파일을 저장한 뒤 창에서 `R`을 누릅니다. 각도가 허용 범위를 벗어나면 설정을 수정하고 다시 `R`을 누릅니다. 포트나 ID를 바꾼 경우에는 다시 실행합니다.

SO-101 Leader에 전원과 USB를 연결하고 저장소 루트에서 실행합니다. 기존 `picky` 환경의 LeRobot을 사용합니다. 실물 Follower는 필요하지 않습니다.

```sh
conda activate picky
cd picky-act
python main.py --teleop
```

LeRobot의 기존 보정값과 모터의 보정값이 일치할 때만 Leader의 Torque(구동 토크)를 해제합니다. 실행 전에 팔을 손으로 받쳐 주세요. 보정값을 덮어쓰거나 실물 로봇에 위치 명령을 보내지 않습니다.

연결되면 `Third-Cam`을 큰 화면에, `wrist_cam`을 오른쪽 위에 띄웁니다. 손목 화면은 별도로 그리므로 큰 화면보다 조금 늦게 표시될 수 있습니다.

### 시연 시작 자세 맞추기

1. 연결 직후와 `R`로 초기화한 직후에는 Follower가 준비 자세에서 기다립니다. 이때 실물 Leader만 손으로 움직입니다.
2. 왼쪽 위에서 `Now`(현재 각도)를 `Goal`(목표 각도)에 맞춥니다. `Move`(남은 각도)는 목표에서 현재 값을 뺀 값입니다. 양수면 각도를 키우고 음수면 줄입니다. 집게는 MuJoCo 각도로 환산해 표시합니다.
3. 각 관절의 차이가 ±5° 이내이면 `OK`가 뜹니다. 여섯 관절을 맞춘 뒤 `P`로 추종을 시작합니다. `OK`는 참고 표시이며 차이가 커도 `P`를 누르면 현재 Leader 자세를 따라갑니다. 왼쪽 아래 `SO-101 live` 옆에는 입력 빈도가 표시됩니다.
4. `--teleop`에서 `P`는 추종만 시작합니다. 시연을 저장하려면 `--record`로 실행합니다.

- `2`로 손목 화면을 숨기거나 다시 켭니다. 상단 시점에서 `V`를 한 번 누르면 손목 화면이 커지고, 이때 `2`를 누르면 두 화면이 다시 함께 표시됩니다. `F`는 자유 시점입니다.
- `P`로 입력과 물리 시뮬레이션을 일시 정지하거나 재개합니다. 재개 시 현재 Leader 자세를 따라갑니다.
- 인형을 수거함에 넣어 성공하면 자동으로 멈춥니다. `R`로 초기화한 뒤 Leader를 다시 맞추고 `P`로 시작합니다.
- 창을 닫으면 연결이 종료됩니다. USB 통신이 끊어지면 원인을 출력하고 종료합니다.

이번 실행에만 다른 값을 쓰려면 `--port`나 `--leader-id`를 지정합니다. 지정한 항목만 `config.json`보다 우선합니다. 처음부터 손목 시점으로 보려면 `--camera wrist_cam`을 추가합니다.

```sh
python main.py --list-ports
python main.py --teleop --port /dev/cu.usbmodem1234 --leader-id pickagent_leader
```

보정 오류가 발생하면 포트와 ID가 해당 Leader의 것인지 확인합니다. 기본 파일은 `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/pickagent_leader.json`입니다. 파일이 없는 새 장비는 LeRobot에서 먼저 Calibration(보정)을 진행해야 합니다.

`teleop.py`는 LeRobot의 `get_action()`을 초당 최대 약 60회 호출합니다. 팔 관절 5개의 각도를 Degree(도)에서 Radian(라디안)으로 변환하고, 집게의 0~100 값을 닫힘부터 완전 열림까지의 범위에 대응시킵니다. 물리 계산마다 목표값의 변화 속도를 제한해 MuJoCo의 `data.ctrl`에 적용합니다. 접촉과 중력에 따라 실제 시뮬레이션 자세는 목표와 달라질 수 있습니다.

## ACT와 SmolVLA 시연 수집

### 목표 인형 선택

[config.json](config.json)의 최상위 항목 `target_toy`로 목표를 정합니다. 녹화 중 설정을 바꿔도 현재 목표는 유지됩니다. 파일을 저장하고 `R`을 누르면 다음 장면부터 새 설정을 적용합니다. 진행 중인 시연은 `R`을 누르면 폐기됩니다.

- `"target_toy": "random"`이 기본값입니다. 저장 대기 중인 성공까지 합산해 성공 횟수가 가장 적은 종류 중 하나를 무작위로 뽑습니다. 빈 Dataset(데이터셋)에서 이 설정으로만 수집하면 12번 성공할 때마다 종류별 개수가 같아집니다.
- `"target_toy": "bunny-plush"`로 설정하면 성공 횟수와 관계없이 매번 토끼를 지정합니다. 다른 인형을 지정하려면 아래 표의 값을 사용합니다.

| 인형 | `target_toy` | 인형 | `target_toy` |
| --- | --- | --- | --- |
| 토끼 | `bunny-plush` | 판다 | `panda-plush` |
| 공룡 | `dinosaur-plush` | 조각천 곰 | `patchwork-teddy-bear` |
| 코끼리 | `elephant-plush` | 펭귄 | `penguin-plush` |
| 여우 | `fox-plush` | 잠자는 고양이 | `sleepy-cat-plush` |
| 큰 곰 | `giant-teddy-bear` | 유니콘 | `unicorn-plush` |
| 문어 | `octopus-plush` | 고래 | `whale-plush` |

`target_toy`를 바꿔도 기존 시연은 분리되거나 걸러지지 않습니다. 토끼 전용 ACT 데이터를 따로 모으려면 실행 전에 `huggingface.dataset_name`을 `picky-bunny`처럼 새 이름으로 지정합니다. 로컬에서만 분리하려면 `python main.py --record --local-only --dataset-dir outputs/picky-bunny`로 실행합니다.

### 녹화 절차

`picky-act`에서 보정된 SO-101 Leader를 연결한 뒤 실행합니다. [requirements.txt](../requirements.txt)에 고정된 LeRobot과 함께 설치되는 Hugging Face Datasets를 사용합니다.

```sh
python main.py --record
```

1. 목표를 고정해도 매번 12종을 하나씩 무작위로 쌓습니다. 바구니 안에서 물리적으로 안정된 배치만 씁니다. 목표가 완전히 묻혀 있어도 그 배치로 시작합니다.
2. 왼쪽 아래의 `Target`(목표)과 `Third-Cam`의 청록색 모서리 표시를 확인합니다. 표시는 인형 중심을 가리키므로 그 위에 다른 인형이 보일 수 있습니다. `saved`는 해당 종류의 성공 횟수이고 `total`은 전체 성공 횟수입니다.
3. Leader를 Ready Pose(준비 자세)에 맞추고 `P`를 누릅니다. `REC`가 표시되면 지정된 인형을 꺼내 수거함에 내려놓습니다. 다른 인형을 바구니 안에서 치워도 됩니다. `P`로 일시 정지하고 재개할 수 있습니다. 정렬 시간과 일시 정지 시간은 기록에서 제외됩니다.
4. 목표 하나만 수거함 바닥에서 손을 뗀 채 0.3초간 안정되면 자동으로 멈추고 저장합니다. `Target delivered`(목표 도착)가 뜨면 `Saving`(저장 중)에도 `R`로 다음 시연을 시작할 수 있습니다. 저장이 끝나면 터미널에 `Saved episode`(저장 완료)가 표시됩니다. 창을 닫아도 대기 중인 성공 시연의 저장은 마칩니다.
5. 다른 인형을 수거함에 놓거나 여러 개를 함께 놓으면 실패로 멈춥니다. 진행 중 `R`을 누르거나 창을 닫아도 미완료 시연은 폐기합니다. 실패한 시연은 성공 횟수에 포함되지 않습니다. `R`로 새 장면을 시작합니다.

기본 경로는 `picky-act/outputs/picky-plush/`입니다. 같은 경로로 다시 실행하면 이전 성공 횟수를 읽고 다음 Episode(에피소드) 번호부터 이어서 저장합니다.

### Hugging Face Hub(원격 저장소) 연결

[config.json](config.json)의 `huggingface`에서 설정합니다. 설정은 실행할 때 읽습니다.

| 항목 | 동작 |
| --- | --- |
| `username` | 계정명 또는 쓰기 권한이 있는 조직 이름을 입력합니다. 비워 두거나 `--local-only`로 실행하면 업로드를 묻지 않고 로컬에만 저장합니다. |
| `dataset_name` | 기본값은 `picky-plush`입니다. Hub 경로는 `<username>/<dataset_name>`, 로컬 경로는 `outputs/<dataset_name>/`입니다. |
| `private` | `true`는 비공개, `false`는 공개입니다. 업로드할 때 기존 저장소의 공개 여부도 이 값에 맞춥니다. |

예를 들어 `username`이 `alice`이면 업로드 대상은 `alice/picky-plush`입니다. `private`이 `false`인 상태에서 업로드하면 기존에 올린 모든 영상과 기록도 공개됩니다. Hugging Face Access Token(접근 토큰)은 `config.json`에 넣지 마세요. 처음 한 번 쓰기 권한이 있는 계정으로 로그인합니다. 이미 로그인했거나 `HF_TOKEN` 환경 변수를 사용하는 경우에는 `hf auth whoami`로 계정을 확인하면 됩니다.

```sh
hf auth login
hf auth whoami
python main.py --record
```

1. 시작할 때 Hub와 로컬의 기록을 비교합니다. 같은 형식의 Picky Dataset이 Hub에만 있거나 Hub가 더 최신이면 필요한 파일을 내려받아 검증한 뒤 이어서 수집합니다. 이 단계에서는 Hub의 파일과 공개 설정을 변경하지 않습니다.
2. 창을 닫거나 `Ctrl+C`로 녹화를 종료하면 Leader 연결을 해제하고 남은 영상의 로컬 저장을 마칩니다. 로컬에 성공한 시연이 하나라도 있으면 터미널에서 업로드 여부를 묻습니다.
3. `[y/N]`에서 `y` 또는 `yes`를 입력할 때만 업로드합니다. 대소문자는 구분하지 않습니다. 이전에 보류한 시연까지 포함해 아직 올리지 않은 파일과 변경된 Metadata(메타데이터)를 전송하고 `private` 설정을 적용합니다. 저장소가 없으면 생성하고 기존 저장소의 `README.md`는 보존합니다.
4. 업로드를 건너뛰려면 `Enter`를 누르거나 `n`을 입력합니다. 다른 답을 입력하거나 질문에서 `Ctrl+C`를 누르거나 입력이 종료돼도 로컬 파일은 그대로 남고 Hub의 공개 설정은 유지됩니다.

양쪽에 같은 번호의 서로 다른 시연이 있으면 덮어쓰지 않습니다. 이때는 로컬 폴더를 보존하고, 새 `--dataset-dir`에서 Hub 기록을 내려받아 계속 수집할 수 있습니다. 동시에 여러 장비에서 같은 Dataset을 편집하면 충돌할 수 있습니다.

업로드를 보류했거나 전송에 실패했다면 다음 `--record` 종료 시 `y`를 선택할 수 있습니다. 아래 명령은 로봇 연결이나 추가 확인 없이 즉시 업로드합니다.

```sh
python main.py --upload
```

`--dataset-dir`은 로컬 경로만 변경합니다. 같은 Hub 저장소에 연결되므로 별도 실험은 `--local-only`를 붙이거나 `dataset_name`을 바꿉니다. 인터넷 없이 수집할 때는 최근에 동기화한 폴더를 사용하세요. `--seed`는 배치와 목표 추첨의 난수 초기값입니다. `random`에서는 같은 초기값을 써도 기존 성공 횟수에 따라 목표가 달라집니다. `--port`와 `--leader-id`도 사용할 수 있습니다.

```sh
python main.py --record --local-only
python main.py --record --local-only --dataset-dir outputs/trial-01 --seed 42
```

### 저장 데이터와 검증

시뮬레이션 시간 기준 20 FPS(초당 20프레임)로 현재 자세와 실행할 명령을 함께 기록합니다. 각 명령은 다음 프레임까지 50 ms 동안 유지하고 2 ms마다 기존 속도 제한을 적용합니다. 성공 후에만 기록된 자세로 두 영상을 생성합니다. 보는 시점을 바꾸거나 손목 화면을 꺼도 두 영상이 모두 저장됩니다. 안내 문구와 목표 표시는 영상에 들어가지 않습니다.

| LeRobot 항목 | 의미 |
| --- | --- |
| `observation.images.third_cam`, `observation.images.wrist_cam` | 같은 시점의 640 × 480 RGB 영상 두 개, H.264 |
| `observation.state` | MuJoCo Follower의 실제 관절 각도 6개 |
| `action` | 구동 범위에 맞춘 Leader 목표 각도 6개 |
| `applied_ctrl` | 해당 프레임 첫 물리 계산에 속도 제한을 적용한 제어값 6개 |
| `task` | 인형별 영어 지시문. 예시로 토끼는 `Pick up the bunny and put it in the collection bin.` |
| `target_id`, `scene_seed` | [demonstrations.py](demonstrations.py)의 `TOYS` 순서에 따른 0~11 번호와 해당 배치 생성용 난수 초기값 |
| `target_bbox` | Third-Cam에서 보이는 목표 영역의 Bounding Box(경계 상자). 왼쪽 위 원점 기준 `xmin, ymin, xmax, ymax`를 0~1로 정규화. 완전히 가려지면 네 값 모두 0 |
| `observation.environment_state` | 위 경계 상자 4개, 가시 여부 1개, 목표 종류를 나타내는 One-hot(한 자리만 1인 벡터) 12개의 총 17개 값 |
| `timestamp`, `frame_index`, `episode_index`, `task_index` | LeRobot이 관리하는 에피소드 내 시간과 각 인덱스 |

관절 순서는 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`입니다. 집게를 포함해 모두 Radian(라디안) 단위입니다. LeRobotDataset은 영상을 `videos/`, 수치 데이터를 `data/`, 영어 지시문과 통계를 `meta/`에 관리합니다.

```sh
python check_dataset.py
python check_dataset.py --policies
python check_dataset.py outputs/trial-01 --policies
```

기본 검사는 Hugging Face Datasets로 모든 프레임의 수치와 지시문을 확인하고 LeRobot으로 각 에피소드 양 끝의 두 영상과 Action Chunk(연속 동작 묶음)를 읽습니다. `--policies`는 작은 무작위 초기화 ACT의 Forward/Backward(순전파와 역전파), SmolVLA의 영상, 상태, 동작 입력 변환도 검사합니다. SmolVLA 가중치와 Tokenizer(토큰 변환기)는 불러오지 않습니다.

### 학습 시 유의사항

- 한 종류만 집는 ACT를 학습할 때는 해당 인형의 시연만 선택하고 모델 입력에서 `observation.environment_state`를 제외합니다. 학습과 추론 모두 두 카메라 영상과 관절값만 사용합니다. `target_toy`는 수집 목표만 정하므로 학습 입력은 별도로 설정해야 합니다. 경계 상자와 목표 정보는 Dataset에 그대로 저장됩니다.
- SmolVLA는 영어 `task`와 두 카메라, 관절값을 사용합니다. `lerobot/smolvla_base`로 Fine-tuning(미세 조정)할 때는 `--rename_map='{"observation.images.third_cam":"observation.images.camera1","observation.images.wrist_cam":"observation.images.camera2"}'`로 입력 이름을 맞춥니다.
- 로컬 학습용 LeRobot 설정은 `--dataset.repo_id=local/picky-plush --dataset.root=outputs/picky-plush --dataset.video_backend=pyav`입니다. 학습 환경에서는 `picky`를 활성화한 뒤 저장소 루트에서 아래 명령을 실행해 같은 LeRobot commit(커밋)의 `training`과 `smolvla` 의존성을 추가합니다. 수집과 검증에는 사전 학습 모델이 필요하지 않습니다.

  ```sh
  python -m pip install -r requirements.txt "lerobot[training,smolvla] @ git+https://github.com/huggingface/lerobot.git@c2a086e24fa20911bf060ee5cffbc0e1dbfd96ad"
  ```

## 배치와 성공 기준

- 로봇 베이스 중심이 원점입니다. 바구니 방향은 +Y, 로봇의 오른쪽은 +X, 높이는 +Z입니다.
- 전체 외곽은 220 × 220 mm입니다. L자형 바구니 벽은 70 mm, 바닥이 막힌 수거함 벽은 113 mm 높이입니다. 수거함의 안쪽 폭과 깊이는 각 96 mm입니다.
- 인형별 가장 긴 치수는 78~95 mm입니다. 각 인형은 자유롭게 움직이며 여러 개의 Convex Hull(볼록 껍질)로 충돌을 계산합니다. 질량과 마찰은 시뮬레이션용 가정값입니다.
- `Third-Cam`은 로봇 오른쪽 앞 삼각대의 높이 650 mm에서 바구니 쪽을 내려다봅니다. 수직 아래 방향에서 20° 기울여 로봇이 화면 아래쪽에, 수거함이 오른쪽 위에 보이도록 설정했습니다. 각도를 바꾸려면 `build_scene.py`의 `THIRD_TILT_DEG`를 수정한 뒤 `python build_scene.py`를 실행합니다. `wrist_cam`은 SO-101 손목 움직임을 따릅니다. 삼각대는 외형만 표현하며 충돌은 계산하지 않습니다.
- `task.py`의 `PickyTask.step()`은 2 ms씩 진행합니다. 인형이 로봇과 떨어져 수거함 바닥에 접촉하고 선속도 25 mm/s 이하, 각속도 1 rad/s 이하인 상태를 연속 0.3초 유지하면 인형 이름을 반환합니다. 그전에는 `None`을 반환합니다. 최초 성공은 `reset()`까지 유지됩니다.
- 성공 판정은 최종 배치만 확인합니다. 들어 올리는 동작이나 파지 이력은 검사하지 않습니다. 검증은 두 작업 지점의 정적 도달 가능성과 인형별 낙하 판정까지 수행했습니다.
- `PickyTask.reset()`은 `ready` Keyframe(준비 자세)에서 인형 배치를 복원하고 `config.json`의 최신 관절 각도를 적용합니다. `scene.xml`을 직접 사용하는 경우에는 `python build_scene.py`로 변경한 각도를 파일에 반영하고 `ready`를 불러옵니다.

## 파일과 재생성

- `assets/source/`에는 원본 GLB 12개가 있습니다.
- `assets/plush/`에는 인형별 OBJ, MTL, PNG, MuJoCo 재질과 충돌 형상을 담은 `materials.xml`이 있습니다. `catalog.json`에 원본 크기와 출처를 기록했습니다.
- `assets/so101/`에는 MuJoCo Menagerie 원본 모델, STL, 문서와 라이선스가 있습니다.
- `build_scene.py`의 `DROPS`에서 인형 크기와 초기 낙하 위치를, 상단의 상수에서 배치를 조정합니다. `python build_scene.py`로 `scene.xml`을 다시 만듭니다. 생성 중에는 벽을 임시로 높여 인형을 쌓고, 실제 높이로 돌려놓은 뒤 물리 시뮬레이션으로 안정화합니다. 실행할 때는 저장된 초기 장면을 복원합니다.

아래 명령은 원본이나 변환 결과를 다시 만들 때만 필요합니다. 내려받기 스크립트는 이미 존재하는 원본을 건너뜁니다. 변환은 별도 환경에서 V-HACD(볼록 분해)를 수행합니다.

```sh
python tools/download.py
uv run --python 3.12 --with vhacdx==0.1.1 --with numpy --with pillow python tools/convert.py
python build_scene.py
python -m unittest -v
python main.py --render
```

출처와 수정 내용은 [CREDITS.md](CREDITS.md)에 정리했습니다.

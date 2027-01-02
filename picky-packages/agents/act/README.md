# Picky ACT

[`sim`](../../sim/README.md)의 MuJoCo 작업대를 확인하고, 실물 SO-101 Leader(조작용 로봇 팔)로 가상 Follower(추종 로봇 팔)를 움직일 수 있습니다. 시연은 [dataset](../../dataset/README.md)에서 수집합니다.

## ACT inference

Picky 시연으로 학습한 ACT checkpoint의 경로를 지정하고 저장소 루트에서 실행합니다.

```sh
conda activate picky
python picky-packages/agents/act/inference.py \
  --checkpoint picky-packages/agents/act/outputs/train/picky-2/checkpoints/last
```

시작 배치, 실행 시간, device는 [MuJoCo 공통 옵션](../README.md#mujoco-inference)으로 조절합니다.

## 실행

[저장소 설치 안내](../../../README.md#저장소와-picky-환경-준비)에 따라 `picky` 환경을 설치하거나 갱신한 뒤 저장소 루트에서 실행합니다.

```sh
conda activate picky
cd picky-packages/agents/act
python main.py
```

macOS에서 MuJoCo 창을 여는 모드는 같은 환경의 `mjpython`으로 자동 전환합니다. 기본 실행은 일시 정지 상태로, `--teleop`은 Leader(조작용 로봇 팔) 자세 정렬 화면으로 시작합니다. 키보드를 영문으로 설정하고 MuJoCo 창에 포커스를 둡니다.

| 키 | 동작 |
| --- | --- |
| 2 | 오른쪽 위 손목 화면을 켜거나 끄기. 손목 화면이 전체 화면일 때는 상단 시점과 손목 화면을 함께 표시 |
| V | 전체 작업대, 상단, 손목, 인형 근접, 삼각대 포함 전경 순으로 전환 |
| F | 마우스로 회전하고 확대할 수 있는 자유 시점 |
| P | 물리 시뮬레이션 재생 또는 일시 정지 |
| R | 준비 자세를 다시 읽고 인형 배치와 로봇을 초기화 |

```sh
python main.py --camera Third-Cam
python main.py --camera wrist_cam
python main.py --render
```

`python main.py --camera Third-Cam`으로 Leader 없이도 Picture-in-Picture(화면 속 화면) 배치를 확인할 수 있습니다. `--render`는 두 화면을 합치지 않고 다섯 시점을 각각 1600 × 1200으로 렌더링해 `outputs/`에 저장합니다. 공통 로봇 제어 테스트는 [로봇 설정 안내](../README.md#공통-로봇-설정)를 참고합니다.

## SO-101 Teleoperation(원격 조작)

[공통 로봇 설정](../robot-config.json)에서 SO-101 Leader의 USB Serial Port(직렬 포트), Calibration ID(보정 파일 이름), 가상 Follower의 Ready Pose(준비 자세)를 설정합니다.

```json
{
  "port": "/dev/tty.usbmodem5B901500181",
  "leader_id": "pickagent_leader",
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

- `port`에는 `picky-packages/agents/act`에서 `python main.py --list-ports`로 확인한 장치 경로 전체를 입력합니다. `null`로 설정하면 USB 포트가 하나일 때 자동 선택합니다.
- `leader_id`에는 해당 Leader의 LeRobot 보정 파일 이름에서 `.json`을 빼고 입력합니다.
- `ready_pose_deg`의 여섯 값은 모두 Degree(도) 단위입니다. `gripper`도 MuJoCo 집게 각도를 입력합니다. 기본값 23°는 LeRobot의 0~100 범위에서 약 30에 해당합니다.
- 준비 자세를 바꾸려면 파일을 저장한 뒤 창에서 `R`을 누릅니다. 각도가 허용 범위를 벗어나면 설정을 수정하고 다시 `R`을 누릅니다. 포트나 ID를 바꾼 경우에는 다시 실행합니다.

SO-101 Leader에 전원과 USB를 연결하고 저장소 루트에서 실행합니다. 기존 `picky` 환경의 LeRobot을 사용합니다. 실물 Follower는 필요하지 않습니다.

```sh
conda activate picky
cd picky-packages/agents/act
python main.py --teleop
```

LeRobot의 기존 보정값과 모터의 보정값이 일치할 때만 Leader의 Torque(구동 토크)를 해제합니다. 실행 전에 팔을 손으로 받쳐 주세요. 보정값을 덮어쓰거나 실물 로봇에 위치 명령을 보내지 않습니다.

연결되면 `Third-Cam`을 큰 화면에, `wrist_cam`을 오른쪽 위에 띄웁니다. 손목 화면은 별도로 그리므로 큰 화면보다 조금 늦게 표시될 수 있습니다.

### 시연 시작 자세 맞추기

1. 연결 직후와 `R`로 초기화한 직후에는 Follower가 준비 자세에서 기다립니다. 이때 실물 Leader만 손으로 움직입니다.
2. 왼쪽 위에서 `Now`(현재 각도)를 `Goal`(목표 각도)에 맞춥니다. `Move`(남은 각도)는 목표에서 현재 값을 뺀 값입니다. 양수면 각도를 키우고 음수면 줄입니다. 집게는 MuJoCo 각도로 환산해 표시합니다.
3. 각 관절의 차이가 ±5° 이내이면 `OK`가 뜹니다. 여섯 관절을 맞춘 뒤 `P`로 추종을 시작합니다. `OK`는 참고 표시이며 차이가 커도 `P`를 누르면 현재 Leader 자세를 따라갑니다. `--teleop`에서는 왼쪽 아래 `SO-101 live` 옆에 입력 빈도가 표시됩니다.
4. 시연을 저장하려면 [dataset의 녹화 명령](../../dataset/README.md#녹화-절차)을 사용합니다.

- `2`로 손목 화면을 숨기거나 다시 켭니다. 상단 시점에서 `V`를 한 번 누르면 손목 화면이 커지고, 이때 `2`를 누르면 두 화면이 다시 함께 표시됩니다. `F`는 자유 시점입니다.
- `P`로 입력과 물리 시뮬레이션을 일시 정지하거나 재개합니다. 재개 시 현재 Leader 자세를 따라갑니다.
- 인형을 수거함에 넣어 성공하면 자동으로 멈춥니다. `R`로 초기화한 뒤 Leader를 다시 맞추고 `P`로 시작합니다.
- 창을 닫으면 연결이 종료됩니다. USB 통신이 끊어지면 원인을 출력하고 종료합니다.

이번 실행에만 다른 값을 쓰려면 `--port`나 `--leader-id`를 지정합니다. 지정한 항목만 `robot-config.json`보다 우선합니다. 처음부터 손목 시점으로 보려면 `--camera wrist_cam`을 추가합니다.

```sh
python main.py --list-ports
python main.py --teleop --port /dev/cu.usbmodem1234 --leader-id pickagent_leader
```

보정 오류가 발생하면 포트와 ID가 해당 Leader의 것인지 확인합니다. 기본 파일은 `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/pickagent_leader.json`입니다. 파일이 없는 새 장비는 LeRobot에서 먼저 Calibration(보정)을 진행해야 합니다.

`teleop.py`는 LeRobot의 `get_action()`을 초당 최대 약 60회 호출합니다. 팔 관절 5개의 각도를 Degree(도)에서 Radian(라디안)으로 변환하고, 집게의 0~100 값을 닫힘부터 완전 열림까지의 범위에 대응시킵니다. 물리 계산마다 목표값의 변화 속도를 제한해 MuJoCo의 `data.ctrl`에 적용합니다. 접촉과 중력에 따라 실제 시뮬레이션 자세는 목표와 달라질 수 있습니다.

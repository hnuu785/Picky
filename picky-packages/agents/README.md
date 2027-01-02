# Picky Agents

모델별 코드와 실행 안내입니다. 시뮬레이션은 [sim](../sim/README.md), 공통 시연 수집과 검증은 [dataset](../dataset/README.md)에 있습니다.

| 폴더 | 현재 역할 |
| --- | --- |
| [`act/`](act/README.md) | ACT와 SO-101 Teleoperation(원격 조작) |
| [`gpt/`](gpt/README.md) | GPT-6.3 Astra Direct Policy와 MuJoCo inference |
| [`gemini/`](gemini/README.md) | Gemini Robotics ER 2 클라이언트 초기화 |
| [`smolvla/`](smolvla/README.md) | SmolVLA |

## MuJoCo inference

[ACT](act/README.md#act-inference)와 [SmolVLA](smolvla/README.md#smolvla-inference)는 각 모델 폴더의 `inference.py`에서 checkpoint를 불러오고 MuJoCo에서 실행합니다. 각 명령의 `--checkpoint`에는 해당 모델의 로컬 checkpoint 또는 `pretrained_model` 폴더를 지정합니다.

Picky sim의 카메라 두 개와 SO-101 관절 상태를 사용합니다. 환경 상태를 받는 모델에는 녹화 때와 같은 목표 위치 정보도 제공합니다. 관절 목표는 20 Hz로 갱신하며, 수거함에 목표가 안정적으로 들어가면 성공으로 표시합니다.

- 기본 목표는 `bunny-plush`입니다. `--target`으로 인형을, `--seed 42`로 시작 배치를 지정합니다.
- MuJoCo 창에서 `V`는 고정 카메라를 순서대로 전환하고, `F`는 마우스로 회전하고 확대할 수 있는 자유 시점을 엽니다.
- `R`을 누르면 새 인형 배치에서 같은 checkpoint와 목표로 inference를 다시 시작합니다. 실행 중이나 결과 화면에서 사용할 수 있습니다.
- 기본 제한은 시뮬레이션 시간 60초입니다. `--seconds 30`으로 변경할 수 있습니다. 결과는 터미널과 MuJoCo 창에 표시하며, 창을 닫으면 종료합니다. 창 없이 실행하려면 `--headless`를 사용합니다.
- `--device mps` 또는 `--device cpu`로 checkpoint의 device 설정을 재지정할 수 있습니다.

단축키와 화면 표시는 [sim의 viewer](../sim/viewer.py), 새 인형 배치는 [sim의 배치 생성 코드](../sim/pile.py)에서 처리합니다. 모델 상태 초기화는 각 모델의 `inference.py`에서 수행합니다.

## 공통 로봇 설정

[`robot-config.json`](robot-config.json)에 SO-101 Leader(조작용 로봇 팔)의 `port`와 `leader_id`, MuJoCo Follower(추종 로봇 팔)의 `ready_pose_deg`를 둡니다. ACT의 조작 도구와 Dataset(데이터셋) 수집 명령은 `picky_robot`을 통해 이 설정을 읽습니다. 준비 자세를 바꾼 뒤 화면에서 `R`을 누르면 변경된 자세를 적용합니다.

목표 인형과 Hugging Face Dataset(데이터셋) 설정은 [`dataset/config.json`](../dataset/config.json)에서 관리합니다. Gemini API 키는 저장소 루트의 `.env`에 설정합니다.

저장소 루트에서 공통 로봇 제어와 준비 자세 테스트를 실행합니다.

```sh
python -m unittest discover -s picky-packages/agents/tests -v
```

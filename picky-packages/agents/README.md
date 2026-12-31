# Picky Agents

모델별 코드와 실행 안내입니다. 시뮬레이션은 [sim](../sim/README.md), 공통 시연 수집과 검증은 [dataset](../dataset/README.md)에 있습니다.

| 폴더 | 현재 역할 |
| --- | --- |
| [`act/`](act/README.md) | 시뮬레이션 미리보기와 SO-101 Teleoperation(원격 조작) |
| [`gpt/`](gpt/README.md) | GPT 연동을 위한 디렉터리 |
| [`gemini/`](gemini/README.md) | Gemini Robotics ER 2 클라이언트 초기화 |
| [`smolvla/`](smolvla/README.md) | SmolVLA 작업 폴더 |

## 공통 로봇 설정

[`robot-config.json`](robot-config.json)에 SO-101 Leader(조작용 로봇 팔)의 `port`와 `leader_id`, MuJoCo Follower(추종 로봇 팔)의 `ready_pose_deg`를 둡니다. ACT의 조작 도구와 Dataset(데이터셋) 수집 명령은 `picky_robot`을 통해 이 설정을 읽습니다. 준비 자세를 바꾼 뒤 화면에서 `R`을 누르면 변경된 자세를 적용합니다.

목표 인형과 Hugging Face Dataset(데이터셋) 설정은 [`dataset/config.json`](../dataset/config.json)에서 관리합니다. Gemini API 키는 저장소 루트의 `.env`에 설정합니다.

저장소 루트에서 공통 로봇 제어와 준비 자세 테스트를 실행합니다.

```sh
python -m unittest discover -s picky-packages/agents/tests -v
```

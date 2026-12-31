# Picky Agents

모델별 코드와 실행 안내입니다. 시뮬레이션은 [sim](../sim/README.md)에 있습니다.

| 폴더 | 현재 역할 |
| --- | --- |
| [`act/`](act/README.md) | SO-101 Teleoperation(원격 조작), 시연 수집, ACT와 Smol-VLA 입력 검증 |
| [`gpt/`](gpt/README.md) | GPT 연동을 위한 디렉터리 |
| [`gemini/`](gemini/README.md) | Gemini Robotics ER 2 클라이언트 초기화 |
| [`smol-vla/`](smol-vla/README.md) | Smol-VLA 입력 검증과 학습 준비 안내 |

## 공통 로봇 설정

[`robot-config.json`](robot-config.json)에 SO-101 Leader(조작용 로봇 팔)의 `port`와 `leader_id`, MuJoCo Follower(추종 로봇 팔)의 `ready_pose_deg`를 둡니다. ACT 실행 시 이 파일을 읽습니다. 준비 자세를 바꾼 뒤 화면에서 `R`을 누르면 변경된 자세를 적용합니다.

목표 인형과 Hugging Face Dataset(데이터셋) 설정은 [`act/config.json`](act/config.json)에서 관리합니다. Gemini API 키는 저장소 루트의 `.env`에 설정합니다.

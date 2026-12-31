# Picky Dataset

Picky의 공통 시연 수집, 저장, 검증 도구입니다. [sim](../sim/README.md)에서 SO-101을 조작해 성공한 시연을 LeRobotDataset에 기록합니다.

[설치 안내](../../README.md#저장소와-picky-환경-준비)에 따라 저장소 루트에서 `picky` 환경을 설치하거나 갱신합니다. 아래 명령은 저장소 루트에서 실행합니다. 장비 포트와 보정 ID, 준비 자세는 [공통 로봇 설정](../agents/robot-config.json)을 사용합니다.

## 목표 인형 선택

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

`target_toy`를 바꿔도 기존 시연은 분리되거나 걸러지지 않습니다. 토끼 전용 ACT 데이터를 따로 모으려면 실행 전에 `huggingface.dataset_name`을 `picky-bunny`처럼 새 이름으로 지정합니다. 로컬에서만 분리하려면 `python -m dataset.main --record --local-only --dataset-dir picky-packages/dataset/outputs/picky-bunny`로 실행합니다.

## 녹화 절차

보정된 SO-101 Leader(조작용 로봇 팔)를 연결한 뒤 저장소 루트에서 실행합니다. 로컬에서만 수집하려면 `--local-only`를 사용합니다. Hub 연결은 [아래 안내](#hugging-face-hub원격-저장소-연결)를 참고합니다.

```sh
python -m dataset.main --record --local-only
```

1. 목표를 고정해도 매번 12종을 하나씩 무작위로 쌓습니다. 바구니 안에서 물리적으로 안정된 배치만 씁니다. 목표가 완전히 묻혀 있어도 그 배치로 시작합니다.
2. 왼쪽 아래의 `Target`(목표)과 `Third-Cam`의 청록색 모서리 표시를 확인합니다. 표시는 인형 중심을 가리키므로 그 위에 다른 인형이 보일 수 있습니다. `saved`는 해당 종류의 성공 횟수이고 `total`은 전체 성공 횟수입니다.
3. Leader를 Ready Pose(준비 자세)에 맞추고 `P`를 누릅니다. `REC`가 표시되면 지정된 인형을 꺼내 수거함에 내려놓습니다. 다른 인형을 바구니 안에서 치워도 됩니다. `P`로 일시 정지하고 재개할 수 있습니다. 정렬 시간과 일시 정지 시간은 기록에서 제외됩니다.
4. 목표 하나만 수거함 바닥에서 손을 뗀 채 0.3초간 안정되면 자동으로 멈추고 저장합니다. `Target delivered`(목표 도착)가 뜨면 `Saving`(저장 중)에도 `R`로 다음 시연을 시작할 수 있습니다. 저장이 끝나면 터미널에 `Saved episode`(저장 완료)가 표시됩니다. 창을 닫아도 대기 중인 성공 시연의 저장은 마칩니다.
5. 다른 인형을 수거함에 놓거나 여러 개를 함께 놓으면 실패로 멈춥니다. 진행 중 `R`을 누르거나 창을 닫아도 미완료 시연은 폐기합니다. 실패한 시연은 성공 횟수에 포함되지 않습니다. `R`로 새 장면을 시작합니다.

시연은 기본적으로 `picky-packages/dataset/outputs/<dataset_name>/`에 저장합니다. `dataset_name`을 생략하면 `picky-plush`를 사용합니다. 같은 경로로 다시 실행하면 이전 성공 횟수를 읽고 다음 Episode(에피소드) 번호부터 이어서 저장합니다. 이전 체크아웃에서 `picky-packages/agents/act/outputs/`에 저장한 시연은 Dataset 폴더를 새 위치로 옮기거나 `--dataset-dir`로 기존 경로를 지정해 이어서 수집할 수 있습니다.

## Hugging Face Hub(원격 저장소) 연결

[config.json](config.json)의 `huggingface`에서 설정합니다. 설정은 실행할 때 읽습니다.

| 항목 | 동작 |
| --- | --- |
| `username` | 계정명 또는 쓰기 권한이 있는 조직 이름을 입력합니다. 비워 두거나 `--local-only`로 실행하면 업로드를 묻지 않고 로컬에만 저장합니다. |
| `dataset_name` | 기본값은 `picky-plush`입니다. Hub 경로는 `<username>/<dataset_name>`, 로컬 경로는 `picky-packages/dataset/outputs/<dataset_name>/`입니다. |
| `private` | `true`는 비공개, `false`는 공개입니다. 업로드할 때 기존 저장소의 공개 여부도 이 값에 맞춥니다. |

예를 들어 `username`이 `alice`이고 `dataset_name`이 `picky-plush`이면 업로드 대상은 `alice/picky-plush`입니다. `private`이 `false`인 상태에서 업로드하면 기존에 올린 모든 영상과 기록도 공개됩니다. Hugging Face Access Token(접근 토큰)은 `config.json`에 넣지 마세요. 처음 한 번 쓰기 권한이 있는 계정으로 로그인합니다. 이미 로그인했거나 `HF_TOKEN` 환경 변수를 사용하는 경우에는 `hf auth whoami`로 계정을 확인하면 됩니다.

```sh
hf auth login
hf auth whoami
python -m dataset.main --record
```

1. 시작할 때 Hub와 로컬의 기록을 비교합니다. 같은 형식의 Picky Dataset이 Hub에만 있거나 Hub가 더 최신이면 필요한 파일을 내려받아 검증한 뒤 이어서 수집합니다. 이 단계에서는 Hub의 파일과 공개 설정을 변경하지 않습니다.
2. 창을 닫거나 `Ctrl+C`로 녹화를 종료하면 Leader 연결을 해제하고 남은 영상의 로컬 저장을 마칩니다. 로컬에 성공한 시연이 하나라도 있으면 터미널에서 업로드 여부를 묻습니다.
3. `[y/N]`에서 `y` 또는 `yes`를 입력할 때만 업로드합니다. 대소문자는 구분하지 않습니다. 이전에 보류한 시연까지 포함해 아직 올리지 않은 파일과 변경된 Metadata(메타데이터)를 전송하고 `private` 설정을 적용합니다. 저장소가 없으면 생성하고 기존 저장소의 `README.md`는 보존합니다.
4. 업로드를 건너뛰려면 `Enter`를 누르거나 `n`을 입력합니다. 다른 답을 입력하거나 질문에서 `Ctrl+C`를 누르거나 입력이 종료돼도 로컬 파일은 그대로 남고 Hub의 공개 설정은 유지됩니다.

양쪽에 같은 번호의 서로 다른 시연이 있으면 덮어쓰지 않습니다. 이때는 로컬 폴더를 보존하고, 새 `--dataset-dir`에서 Hub 기록을 내려받아 계속 수집할 수 있습니다. 동시에 여러 장비에서 같은 Dataset을 편집하면 충돌할 수 있습니다.

업로드를 보류했거나 전송에 실패했다면 다음 `--record` 종료 시 `y`를 선택할 수 있습니다. 아래 명령은 로봇 연결이나 추가 확인 없이 즉시 업로드합니다.

```sh
python -m dataset.main --upload
```

`--dataset-dir`은 로컬 경로만 변경합니다. 같은 Hub 저장소에 연결되므로 별도 실험은 `--local-only`를 붙이거나 `dataset_name`을 바꿉니다. 인터넷 없이 수집할 때는 최근에 동기화한 폴더를 사용하세요. `--seed`는 배치와 목표 추첨의 난수 초기값입니다. `random`에서는 같은 초기값을 써도 기존 성공 횟수에 따라 목표가 달라집니다. `--port`와 `--leader-id`도 사용할 수 있습니다.

```sh
python -m dataset.main --record --local-only
python -m dataset.main --record --local-only --dataset-dir picky-packages/dataset/outputs/trial-01 --seed 42
```

## 저장 데이터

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

## 공통 검증

```sh
python -m dataset.check_dataset
python -m dataset.check_dataset picky-packages/dataset/outputs/trial-01
```

경로를 생략하면 [config.json](config.json)의 `dataset_name`에 해당하는 로컬 Dataset을 읽습니다. 모든 프레임의 수치와 작업 지시문을 확인하고, 각 에피소드 양 끝에서 두 카메라 영상과 Action Chunk(연속 동작 묶음)를 검사합니다.

Dataset 수집과 Hub 동기화 테스트를 실행합니다.

```sh
python -m unittest discover -s picky-packages/dataset/tests -v
```

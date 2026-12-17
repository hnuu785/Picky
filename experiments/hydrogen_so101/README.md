# Picky | SO-101으로 인형 뽑기

“버스 하나 뽑아줘”라고 요청하면 Gemini 4 Hydrogen 또는 OpenAI 모델이 위에서 촬영한 장면을 보고 바로 집을지, 방해물을 먼저 옮길지 고른다. MuJoCo가 SO-101의 파지와 배출을 시뮬레이션한다. 장난감은 rigid body(강체)다. 이 실험에서는 봉제인형의 변형과 실물 로봇 연결을 다루지 않는다.

## 바로 실행하기

[프로젝트 환경](../../environment.yml)을 설치한 뒤 Picky 루트에서 실행한다. macOS에서는 MuJoCo 창을 열 때 `mjpython`을 사용한다. 웹 화면과 서버를 실행할 필요는 없다.

```bash
conda activate picky
cd experiments/hydrogen_so101
mjpython main.py --mode hydrogen --viewer "파란 인형 뽑아줘"
```

프로젝트 루트의 `.env` 또는 환경 변수에 `GEMINI_API_KEY`가 있어야 한다. 이 명령은 입력 문장과 가상 카메라 이미지 한 장을 Google에 보낸다. 모델은 `gemini-4-hydrogen`으로 지정했다. 공용 `GEMINI_MODEL` 값은 사용하지 않는다. 요청 실패 시 다른 모델이나 고정 좌표로 대체하지 않는다.

창 왼쪽 아래에 모델이 선택한 점이 표시된다. 실행이 끝나고 영상 저장이 완료되면 `R`로 방금 기록한 동작을 다시 볼 수 있다. 이때 추가 API(응용 프로그램 인터페이스) 호출은 없다. 창을 닫으면 프로그램이 끝난다.

## 단계별 확인

| 목적 | 명령 |
| --- | --- |
| 장면 확인 | `mjpython main.py --preview` |
| Phase 1(1단계) 고정 좌표 파지 | `mjpython main.py --mode motion --target blue --viewer` |
| Phase 2(2단계) 시각 인식과 파지 | `mjpython main.py --mode hydrogen --viewer "파란 인형 뽑아줘"` |
| Phase 3(3단계) 무작위로 쌓인 물체 20개 | `mjpython main.py --scene clutter --viewer "버스 하나 뽑아줘"` |
| Phase 4(4단계) 재배치 여부 판단 | `mjpython main.py --scene rearrange --layout blocked --viewer "버스 하나 뽑아줘"` |
| 위치 표현 확인 | `mjpython main.py --mode hydrogen --viewer --expect blue "배출구에 가장 가까운 인형을 뽑아줘"` |
| 없는 색을 요청했을 때 중단 확인 | `python main.py --mode hydrogen "초록색 인형 뽑아줘"` |
| 외부 호출 없이 테스트 | `python -m unittest discover -s tests -v` |

`--preview`와 `--mode motion`은 API 키 없이 실행된다. `--target`에는 `blue`, `red`, `yellow`를 지정할 수 있다. `--viewer`를 생략하면 창을 열지 않는다. 카메라 렌더링에는 여전히 그래픽 환경이 필요하다. 영상이 필요 없으면 `--no-video`를 추가한다.

## Phase 4(4단계) 바로 집을까, 옆으로 치울까?

실험 폴더에서 아래 명령 중 하나를 실행한다. `--policy`의 기본값은 `hydrogen`이다. OpenAI를 사용하려면 프로젝트 루트의 `.env`에 `OPENAI_API_KEY`를 설정하거나 실행 환경에서 같은 이름으로 제공한다. OpenAI 실행에는 Google 키가 필요 없다.

```bash
# 범고래가 버스 중앙을 덮고 있는 비교 장면
mjpython main.py --scene rearrange --layout blocked --viewer "버스 하나 뽑아줘"

# 같은 장면에서 OpenAI가 직접 판단
mjpython main.py --scene rearrange --layout blocked --policy openai --viewer "버스 하나 뽑아줘"

# 같은 물체 구성에서 범고래를 옆에 놓은 비교 장면
mjpython main.py --scene rearrange --layout clear --viewer "버스 하나 뽑아줘"

# 물체 20개를 무작위로 떨어뜨린 장면
mjpython main.py --scene rearrange --layout random --viewer "버스 하나 뽑아줘"

# API 호출 없이 시뮬레이터 정답 마스크를 사용하는 결합 정책
mjpython main.py --scene rearrange --layout blocked --policy combined --viewer "버스 하나 뽑아줘"
```

[layouts.py](layouts.py)의 두 비교 장면은 각각 20개 물체를 사용한다. 목표 버스는 한 대로 제한했다. 범고래가 버스를 가린 경우와 옆에 있는 경우를 비교하기 위한 고정 초기 배치다. `random`에서는 3단계와 같은 무작위 낙하를 사용하며 `--seed`와 `--objects`를 지정할 수 있다.

[openai_agent.py](openai_agent.py)는 [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra)에 Responses API로 요청한다. 매번 가상 카메라 이미지 한 장과 요청 문장을 보내며, 방해물 이동에 성공하면 새 이미지와 이동 완료 안내를 포함해 한 번 더 요청한다. 한 번의 실행에서 최대 두 번 과금될 수 있다. `--preview`를 붙이면 외부 요청 없이 초기 배치만 확인한다.

### 실행 과정

1. [rearrange.py](rearrange.py)의 `run_rearrangement()`가 새 화면과 요청을 선택한 모델의 `choose_action()`에 보낸다. 두 모델은 [agent.py](agent.py)의 동일한 지시문과 응답 검증 규칙을 사용한다. 배치 이름, 정답 좌표, 물체 식별자, 평가 점수는 모델에 전달하지 않는다. 모델은 `pick`, `move_obstacle`, `stop` 중 하나를 선택한다.
2. 직접 파지 시에는 목표물을 집어 초록색 배출구로 옮긴다. 재배치 시에는 모델이 목표물의 보이는 부분과 방해물의 파지 지점을 각각 선택한다.
3. [placement.py](placement.py)는 깊이 영상에서 같은 바구니 안에 반경 26 mm 이상의 빈 바닥을 찾는다. 목표 지점과 방해물 지점에서 각각 55 mm 이상 떨어져야 한다. 빈자리가 없으면 멈춘다.
4. [grasp.py](grasp.py)는 깊이 영상에서 양쪽 손가락의 여유 공간을 검사한다. 아래 물체까지 함께 잡을 위험을 줄이기 위해 방해물을 옮길 때는 표면 아래로 집게를 내리는 깊이를 최대 7 mm로 제한한다. 같은 파지 축에서 손목 방향을 180도 바꿔 카메라가 벽을 피할 수 있는지도 확인한다. 물체를 옮길 때는 모터 명령과 접촉 물리만 사용한다.
5. [relocation_check.py](relocation_check.py)는 방해물이 35 mm 이상 이동하고 목표물에서 40 mm 이상 떨어졌는지, 두 물체가 여전히 원래 바구니 안에 있고 배출구가 비었는지 검사한다. 방해물은 의도한 빈자리에서 35 mm 이내에 안착해야 한다.
6. 이동이 검증되면 새 화면에서 목표물을 다시 찾는다. 한 번의 요청에 방해물 이동 한 번과 목표물 파지 한 번만 허용한다. 처음 지목한 물체와 들어 올려 배출한 물체가 같아야 한다. 중간에 다른 물체를 선택하거나 벽에 부딪치면 중단한다.

영상에는 같은 시각의 측면과 상단 화면, 판단에 사용한 정책과 현재 동작이 표시된다. 재배치 전후의 `01_camera.png`, `02_camera.png`와 각각의 선택 지점, 행동 근거, 검증 결과는 같은 실행 폴더에 저장된다. Hydrogen은 HTTP 502, 503, 504 오류가 발생하면 한 번 더 요청한다. OpenAI는 자동 재시도를 하지 않는다. 유효한 응답을 받지 못하면 실행을 중단하고 오류를 기록한다.

### 비교 정책과 해석

[metrics.py](metrics.py)는 같은 자세에서 물체가 단독으로 보이는 면적 대비 현재 보이는 면적을 Visibility(가시성)로 계산한다. Accessibility(접근성)는 물체 중심부의 노출 비율과 두 손가락이 내려갈 공간의 비율을 곱한 값이다. 18개 방향 중 양쪽 공간이 가장 넓은 방향을 사용한다. 바닥이 노출된 픽셀만 빈 공간으로 간주하는 2차원 근사치다.

`hydrogen`과 `openai` 실행에서 이 점수는 사후 분석에만 쓴다. [baselines.py](baselines.py)의 비교 정책은 시뮬레이터의 정답 마스크와 위치를 활용한다. 모델 호출 없이 직접 파지하는 `direct`, 가시성 기준 `visibility`, 접근성 기준 `accessibility`, 결합 점수 기준 `combined`를 선택할 수 있다. 결합 점수는 `0.4 × 가시성 + 0.6 × 접근성`이다. 점수 기반 정책은 0.6 미만일 때 먼저 치울 물체를 찾는다. 가중치와 임계값은 실험용 설정이다. 실제 정책을 구분할 때는 `result.json`의 `policy`와 `model`을 확인한다.

## Phase 3(3단계) 물체 20개 중 버스 한 대 꺼내기

실험 폴더에서 실행한다. 다음 명령에서 `--seed`를 생략하면 매번 새 배치가 만들어진다.

```bash
# 같은 초기 배치를 모델 호출 없이 확인하기
mjpython main.py --scene clutter --seed 3917907044 --preview

# 시연에 사용한 초기 배치로 Hydrogen에 새로 요청하기
mjpython main.py --scene clutter --mode hydrogen --objects 20 --seed 3917907044 --viewer "버스 하나 뽑아줘"
```

[simulation.py](simulation.py)의 `load_clutter()`가 [장면 파일](scenes/clutter.xml)에서 버스, 범고래, 코뿔소, 주황색 로봇, 머리 두 개 달린 용을 4개씩 불러온다. 물체를 섞고 시작 위치와 방향을 무작위로 정한 뒤 3초간 중력으로 쌓는다. 물체 중심이 바구니를 벗어난 배치는 다시 생성한다. `--objects`로 3, 5, 10, 20개를 선택할 수 있다. 같은 seed(난수 초기값)로 같은 환경에서 낙하 조건을 재현할 수 있다. 모델이 고르는 물체는 실행마다 달라질 수 있다.

[clutter.py](clutter.py)의 `run_clutter()`가 다음 과정을 관리한다.

1. [agent.py](agent.py)의 `choose_object()`가 바구니를 확대 촬영한 RGB(색상) 이미지와 요청을 받아 한 물체의 위치를 고른다. 모델은 `[y, x]` 순서로 0부터 999 사이 좌표를 반환하거나 `stop`으로 중단한다.
2. [grasp.py](grasp.py)의 `plan_grasp()`가 선택한 지점의 depth(깊이)를 3차원 좌표로 변환한다. 집게 방향을 10도씩 바꿔 가며 양쪽 손가락이 들어갈 공간을 비교한다. 집게를 벌리는 폭과 표면 아래로 내리는 거리는 버스와 다른 물체에 각각 미리 정한 값을 사용한다.
3. `pick_from_pile()`가 물체 가까이에서 집게가 수직으로 내려오도록 IK(역기구학)를 푼다. 구동기 명령으로 집게를 닫고 들어 올린다. 선택한 지점에 해당하는 물체만 양쪽 집게에 잡혀 있을 때 배출구로 이동한다.
4. MuJoCo의 segmentation(물체별 영역 구분)과 접촉 정보를 사용해 잘못 선택한 물체의 파지나 오배출을 막는다. 물체 식별자와 실제 위치는 모델에 제공하지 않는다. 같은 물체 한 개가 배출구 안에 완전히 들어가 정지해야 성공이다. 이 판정에는 시뮬레이터의 정답 정보가 필요하다.

파지 실패나 잘못된 지점 선택 후에는 현재 장면을 다시 촬영해 모델에 요청한다. `--max-attempts`는 최초 요청을 포함한 판단 횟수이며 기본값은 2, 범위는 1부터 3이다. 바구니에 충돌하거나 배출 과정에서 실패하면 중단한다. HTTP 502, 503, 504 응답은 같은 요청을 한 번 더 보낼 수 있다. 방해물을 먼저 치우는 정책은 포함하지 않았다.

이전 PickAgent의 복잡한 장면에 비해 물체 크기를 1.2배로 키웠고, 집게가 내려갈 수 있도록 상품 바구니 벽 높이를 11 cm에서 6.4 cm로 조정했다. 물체의 충돌은 각 형상의 convex hull(볼록 껍질)로 근사한다. 이 장면에서의 성공은 실물 로봇의 성공률을 뜻하지 않는다.

## Phase 1과 2(1단계와 2단계) 코드를 읽는 순서

[main.py](main.py)의 `run_trial()`이 한 번의 시도 전체를 보여준다.

1. [simulation.py](simulation.py)가 [장면](scenes/dolls.xml)과 SO-101을 불러온다. [camera.py](camera.py)의 `observe()`가 RGB(색상)와 depth(깊이)를 같은 시점에 촬영한다.
2. [agent.py](agent.py)의 `decide()`가 자연어와 RGB 이미지를 전달한다. 응답은 `pick` 또는 `stop`이다. `pick`은 색상과 `[y, x]` 순서의 좌표를 포함한다. 각 축은 0부터 999까지이며 왼쪽 위가 원점이다. 깊이, 물체의 실제 위치, 평가용 정답은 모델에 보내지 않는다.
3. [camera.py](camera.py)의 `unproject()`가 선택한 픽셀의 깊이와 카메라 자세로 월드 좌표를 미터 단위로 계산한다. 별도 색상 탐색으로 좌표를 보정하지 않는다. 몸통 높이와 작업 범위를 벗어나면 중단한다.
4. [robot.py](robot.py)의 `pick_and_deliver()`가 접근, 하강, 파지, 들어 올리기, 이송, 배출, 복귀를 담당한다. IK(역기구학)는 집게 기준점의 위치를 풀고 여섯 번째 모터가 집게를 여닫는다. 물체는 접촉과 마찰로 움직인다. 집는 높이, 도구 위치 보정값과 이동 경로는 이 장면에 맞춰 고정했다.
5. [evaluation.py](evaluation.py)는 양쪽 집게에 닿은 채 들린 인형을 확인한다. 다른 인형을 들거나 바구니에 충돌하면 중단한다. 배출 후에는 요청한 인형 하나만 몸 전체가 초록색 바구니 안에 들어와 바닥에 정지했는지 확인한다.
6. [playback.py](playback.py)가 실제 계산된 관절과 인형의 위치를 기록하고 창과 MP4 영상에서 약 1.5배속으로 보여준다.

## 결과 확인

실행마다 `outputs/<실행 시각>/`에 기록을 남긴다. 이 경로는 Git에서 제외한다.

| 파일 | 내용 |
| --- | --- |
| `camera.png` | 입력 장면 |
| `selected.png` | Hydrogen이 고른 좌표가 표시된 이미지 |
| `01_camera.png`, `01_selected.png` | 3단계와 4단계에서 시도별로 저장한 원본과 선택 지점 |
| `final.png` | 동작 종료 후 장면 |
| `result.json` | 요청, 모델 응답, 좌표, 든 인형, 배출한 인형, 판정, 시뮬레이션 시간 |
| `simulation.mp4` | FFmpeg로 저장한 측면 영상. 4단계에서는 상단 화면도 함께 표시 |

단순한 색상 요청은 문장에서 평가용 정답을 읽는다. 위치나 제외 조건으로 요청할 때는 `--expect`에 정답을 별도로 지정한다. 이 값은 파지 좌표 계산에 쓰이지 않는다. 정답 없이 모델이 고른 인형을 배출하면 `delivered_unverified`로 남긴다. `success`와 장면 미리보기만 종료 코드 0을 반환한다. 모델이 중단하면 `stopped`, 색상이 다르면 `wrong_selection`, 동작 실패는 `motion_failed`, 최종 배출 실패는 `delivery_failed`로 기록한다. 움직이기 전에 중단한 경우 동작 영상은 생성되지 않는다.

macOS에서 `ARB_clip_control unavailable` 경고가 발생하면 depth buffer(깊이 버퍼)의 정밀도가 제한될 수 있다. `result.json`의 `surface_xyz_m`에서 이 장면의 몸통 표면 높이가 약 0.034 m인지 확인할 수 있다.

## 출처

기존 PickAgent의 인형 장면, 위치 기반 IK와 제어 보정값을 사용했다. 실행에 필요한 파일은 이 폴더에 포함되어 있다. SO-101은 [MuJoCo Menagerie 모델](models/so101/SOURCE.md)이며 [Apache License 2.0](models/so101/LICENSE)을 따른다. 3단계의 물체는 [Google Scanned Objects 출처 및 이용 조건](models/scanned_objects/README.md)과 [MJCF 라이선스](models/scanned_objects/LICENSE-MJCF.txt)를 참고한다.

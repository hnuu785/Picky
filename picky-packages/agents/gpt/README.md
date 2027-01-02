# GPT Direct Policy

Astranomy의 Direct Policy(직접 정책)를 Picky MuJoCo에 적용합니다. GPT-6.3 Astra의 reasoning effort(추론 강도)는 `low`입니다.

## 실행

저장소 루트의 `.env`나 셸에 `OPENAI_API_KEY`를 설정한 뒤 `picky` Conda 환경에서 실행합니다.

```sh
conda activate picky
python picky-packages/agents/gpt/inference.py
```

- 기본 실행은 MuJoCo viewer(뷰어)를 엽니다. `V`는 카메라 전환, `F`는 자유 시점, `R`은 다음 seed(시드)로 재시작합니다. 창 없이 실행하려면 `--headless`를 사용합니다.
- 창 왼쪽 위에 `Astra thinking...`과 현재 API 호출의 경과 시간이 표시됩니다. 응답을 받으면 `Executing action chunk`로 바뀝니다.
- 실행할 때마다 인형 배치에 사용할 seed(시드)를 무작위로 생성해 콘솔에 표시합니다. 같은 배치를 재현하려면 `--seed`에 그 값을 지정합니다.
- `--max-calls`의 기본값은 40회이고, `--seconds`의 기본값은 시뮬레이션 시간 60초입니다.
- 콘솔에서 각 chunk(묶음)의 길이, API latency(응답 시간), token(토큰) 사용량과 최종 배출 결과를 확인할 수 있습니다.

## Astra 요청

- `instructions`에는 좌표계와 단위, 집게 제어 범위, 접근부터 배출까지의 동작 지침, `emit_eef_actions`의 출력 형식을 넣습니다. [공통 프롬프트](inference.py#L42)
- `input`은 작업 지시로 시작합니다. 다른 인형이 접근이나 파지를 막으면 먼저 옆으로 옮기고, 다시 관찰한 뒤 목표 인형만 수거함에 넣도록 지시합니다. 각 snapshot(스냅샷)은 end-effector pose(말단장치 자세), jaw state(집게 상태), camera calibration(카메라 보정 정보)을 담은 숫자 데이터와 `Third-Cam`(외부 카메라), `wrist_cam`(손목 카메라) RGB 이미지를 이 순서로 포함합니다. [입력 구성](inference.py#L127)
- 첫 호출에는 현재 이미지 2장을 보냅니다. 관찰이 쌓이면 14스텝 전, 7스텝 전, 현재 순서로 이용 가능한 snapshot(스냅샷)을 보내므로 호출당 이미지는 최대 6장입니다. [API 요청](direct_policy.py#L89)

## Action 실행

Astra는 `emit_eef_actions` 한 번으로 MuJoCo world frame(월드 좌표계)의 absolute end-effector pose(절대 말단장치 자세)와 집게 닫힘 정도를 3~15개 반환합니다. IK(역기구학)로 관절 목표값을 구하고, 20 Hz 제어에서 목표당 4스텝(0.20초)에 걸쳐 보간합니다. 시뮬레이션의 명령 변화율은 팔 관절에서 초당 90도, 집게에서 초당 120도로 제한합니다. action chunk(행동 묶음) 실행에는 시뮬레이션 시간 0.60~3.00초가 걸리며, 끝나면 다시 관찰합니다. 성공 여부는 Picky의 수거함 판정을 따릅니다.

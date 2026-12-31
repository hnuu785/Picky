# Gemini

Gemini Robotics ER 2 클라이언트를 초기화하고 선택적으로 SO-101 관련 Python 의존성을 확인합니다.

[저장소 설치 안내](../../../README.md#저장소와-picky-환경-준비)에 따라 `picky` 환경을 준비하고, 루트의 `.env`에 `GEMINI_API_KEY`를 설정합니다. 모델을 바꾸려면 같은 파일에 `GEMINI_MODEL`을 설정합니다.

저장소 루트에서 실행합니다.

```sh
python picky-packages/agents/gemini/main.py
python picky-packages/agents/gemini/main.py --robot
```

두 명령 모두 `GEMINI_API_KEY`로 클라이언트를 초기화합니다. `--robot`은 LeRobot, OpenCV, RustyPot, Serial(직렬 통신) 의존성을 추가로 불러옵니다. Gemini 요청과 실물 장비 연결은 별도의 작업입니다.

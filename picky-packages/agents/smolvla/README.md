# SmolVLA

시연 수집과 저장은 [dataset](../../dataset/README.md)에 있습니다.

## SmolVLA inference

LeRobot의 `smolvla` 추가 의존성을 설치한 `picky` 환경에서 저장소 루트를 기준으로 실행합니다.

```sh
conda activate picky
python picky-packages/agents/smolvla/inference.py \
  --checkpoint picky-packages/agents/smolvla/outputs/train/picky-2/checkpoints/last
```

SmolVLA는 목표 인형에 맞는 task instruction(작업 지시문)을 입력받습니다. 시작 배치, 실행 시간, device는 [MuJoCo 공통 옵션](../README.md#mujoco-inference)으로 조절합니다.

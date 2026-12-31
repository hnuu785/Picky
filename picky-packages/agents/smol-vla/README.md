# Smol-VLA

Smol-VLA는 영어 작업 지시문, 두 카메라 영상, SO-101 관절 상태를 입력으로 사용합니다. 시연 수집과 현재 검증 도구는 [ACT](../act/README.md)에 있습니다.

[저장소 설치 안내](../../../README.md#저장소와-picky-환경-준비)에 따라 `picky` 환경을 준비합니다. 로컬에 시연이 저장되어 있다면 저장소 루트에서 실행합니다.

```sh
python picky-packages/agents/act/check_dataset.py --policies
```

기본 경로는 [ACT 녹화 설정](../act/config.json)의 Dataset(데이터셋) 이름을 따릅니다. 다른 곳에 저장한 시연은 명령에 경로를 추가합니다. `--policies`는 첫 에피소드에서 ACT의 순전파와 역전파, Smol-VLA의 영상, 상태, 동작 입력 변환을 검증합니다. Smol-VLA 가중치와 Tokenizer(토큰 변환기)는 불러오지 않습니다.

Fine-tuning(미세 조정) 의존성과 카메라 이름 매핑은 [ACT의 학습 안내](../act/README.md#학습-시-유의사항)를 참고합니다.

# tt-opt — tt-metal 최적화 브랜치

[tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal) 위에 Blackhole(TensixNeo) 계열 칩을 위한
버그 수정과 연산 최적화를 얹은 개인 작업 브랜치입니다. 원본 README 는 [README.upstream.md](README.upstream.md) 에 있습니다.

- 기준 커밋: `4c605266` (upstream main)
- 라이선스: 원본과 같은 Apache-2.0
- 모든 변경은 환경변수로 끌 수 있어 원본 동작과 바로 비교(A/B)할 수 있습니다.

## 1. 측정 방법

1. 실제 칩 대신 Tenstorrent 공개 기능 시뮬레이터 **ttsim v1.18.0**(`libttsim_bh.so`)에서 실행했습니다.
2. 시간은 시뮬레이터 클럭입니다. 시뮬레이터 클럭 함수를 감싸는 작은 래퍼(shim)로 셌기 때문에 매번 같은 값이 나오지만, **실제 칩의 시간과 같지 않습니다.**
3. 호스트→장치 PCIe 전송은 시뮬레이터가 모델링하지 않습니다(0 클럭).
4. 코어 격자는 20코어(`TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=4,3`)와 120코어 두 가지로 쟀습니다.
5. 정확도는 원래 경로의 출력과 비트 단위로 같은지(또는 PCC)로 확인했습니다.

## 2. 커밋 목록

| 순서 | 커밋 | 내용 | 끄는 방법 |
|---|---|---|---|
| 1 | `b2d12851` | 뱅크 개수를 하드코딩 상수 12개 대신 임의 개수로: 컴파일 타임 magic 나눗셈(`const_divisor_magic<d>`) | — |
| 2 | `e657d59e` | 큰 입력에서 몫이 틀리던 `udivsi3_const_divisor` 수정 + 장치 단위 테스트 | — |
| 3 | `ce2b3e1c` | conv2d 자동 샤딩: L1 에 들어가면 HEIGHT 샤딩 우선, 넓거나 정렬 안 된 1x1 conv 는 샤딩 | `TT_CONV_AUTO_SHARD_POLICY=min_l1` |
| 4 | `b59310fc` | stem conv(3x3/s2, 적은 채널)를 호스트에서 space-to-depth 로 접기, DRAM 경로 가중치 접기 버그 수정 | `TT_CONV_HOST_STEM_FOLD=0` |
| 5 | `d51ae17a` | 타일 concat: 폭이 16의 배수면 16x16 면(face) 단위 NoC 복사로 조립(untilize/retilize 제거) | `TT_CONCAT_FACE_PATH=0` |
| 6 | `b1c3522c` | max_pool2d: 5x5 이상 창은 1xk 행 → kx1 열 두 번으로 분리 계산 | `TT_MAXPOOL_SEPARABLE=0` |
| 7 | `0b700825` | 16 정렬 last-dim slice 를 concat 면 복사 프로그램으로 (C2f 채널 분할) | `TT_SLICE_FACE_PATH=0` |
| 8 | `f895b6ec` | DRAM 입력 conv 가 한 번에 L1 에 들어가면 4D reshape 없이 바로 실행 | `TT_CONV_DRAM_SINGLE_SLICE_DIRECT=0` |
| 9 | `d6ff4136` | 1x1 conv: interleaved 행렬곱에 활성화(SiLU) 합치기, 이미 타일인 입력은 샤딩하지 않음 | `TT_CONV_MM_FUSE_ACT=0`, `TT_CONV_MM_TILED_INTERLEAVED=0` |
| 10 | `d07e34ad` | K 가 32 의 배수가 아닌 matmul: 마지막 K 타일 패딩을 NoC 로 0 복사(반 타일), 면 단위 32비트 채우기 | — |
| 11 | `acccddfb` | 10번을 K 나머지 1~16 전체로 확장, 부분 열 패딩도 32비트 저장 | — |
| 12 | `637e398d` | DRAM 입력 conv: L1 여유가 예상 사용량의 2배 이상이면 halo 출력 재배치(Move) 생략 | `TT_CONV_DRAM_HALO_MOVE=1` |

## 3. 결과 (시뮬레이터 클럭)

| 대상 | 원본 | tt-opt | 배수 |
|---|---|---|---|
| YOLOv8n conv 20개 레이어 @320, 20코어 | 981,583 | 377,956 | 2.60 |
| 같은 것, 120코어 | 454,142 | 165,397 | 2.75 |
| stem conv 3→16 3x3/s2 @320, 20코어 | 591,527 | 165,888 | 3.57 |
| concat 80x80 [16,16,16], 20코어 | 51,972 | 6,920 | 7.5 (비트 동일) |
| SPPF maxpool @640 (5x5 세 번) | 349,443 | 112,897 | 3.1 (비트 동일) |
| slice [1,1,6400,32] → [..,16:32] | 80,129 | 4,103 | 19.5 (비트 동일) |
| 3x3 conv 80x80x16, DRAM 입력 | 14,613 | 7,445 | 1.96 |
| **YOLOv8n C2f 블록 @80 전체** | 136,105 | 44,032 | 3.09 |
| 1x1 conv 6개 (타일 입력 + SiLU), 20코어 | 21,501 | 13,822 | 1.56 (비트 동일) |
| 같은 것, 120코어 | 15,868 | 8,248 | 1.92 (비트 동일) |
| YOLOv8n SPPF 블록 @10, 20코어 | 38,655 | 34,559 | 1.12 |
| matmul [6400,48]x[48,32] | 7,433 | 2,312 | 3.2 (비트 동일) |
| matmul [400,144]x[144,128] | 3,900 | 1,788 | 2.2 (비트 동일) |
| matmul [6400,40]x[40,32] | 10,742 | 4,346 | 2.5 (비트 동일) |
| C2f 블록 @80, 12번 전→후 | 38,912 | 38,147 | 3x3 conv 하나당 약 510 감소 |

## 4. 회귀 테스트 (ttsim, 모든 패치 적용)

1. conv(`test_conv2d`, `test_prepare_conv_weights`, `test_conv_transpose2d`): 458 통과 / 2 실패
   - 실패 2개는 2904채널 `test_conv_dram` 의 pytest 300초 시간 초과(시뮬레이터 속도 문제)이며, 원래 경로에서도 똑같이 실패합니다.
2. pool 전체: 1,247 통과 / 1 실패(`test_rotate`, 컨테이너에 uid 사용자 없음 — 코드와 무관)
3. concat 4개 파일: 692 통과
4. 7·8번 추가 후: slice·concat·slice_write 1,667 통과 / 1 실패(`test_slice_write_nd` TILE rank 8 의 300초 시간 초과 — 시간 제한을 늘리면 켠 상태·끈 상태 모두 통과, 569초 대 571초), conv 458 통과 / 같은 2904채널 시간 초과 2개
5. 9번 추가 후: conv 458 통과 / 같은 2904채널 시간 초과 2개
6. 10번 추가 후: matmul 6개 파일 1,658 통과 / 0 실패, conv 458 통과 / 같은 시간 초과 2개
7. 11·12번 추가 후: matmul 1,658 통과 / 0 실패, conv 458 통과 / 같은 시간 초과 2개, pool 1,247 통과 / 1 실패(기존과 같은 `test_rotate`)

## 5. 알려진 한계와 남은 일

1. 모든 수치는 시뮬레이터 기준입니다. 실제 칩 검증이 필요합니다.
2. `prepare_conv2d_weights.cpp` 의 `(dtype != BFP8) || (dtype != BFP4)` 는 항상 참인 원본 버그로, 아직 고치지 않았습니다.
3. maxpool 분리 계산의 halo Move 생략은 시도했으나 큰 창(36x36)에서 CB 가 L1 범위를 넘어 되돌렸습니다. 같은 여유 판정을 쓰려면 pool 의 CB 크기 추정이 먼저 필요합니다.
4. 다음 후보: conv 사이 DRAM↔L1 샤딩 왕복(conv 하나당 약 2.2k, halo 가 interleaved 입력을 직접 읽게 해야 함), K 나머지가 16 초과(K=56 등)인 경우 패딩.

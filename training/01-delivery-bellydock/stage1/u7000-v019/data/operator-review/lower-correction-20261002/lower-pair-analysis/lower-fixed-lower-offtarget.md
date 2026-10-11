# lower-offtarget (cd1f211fd24f)

Synthetic phase2 진단이다. formal approach를 관찰하지 않았고 formal_success_eligible=false다. 8초는 관측 예산이며 formal 성공률로 표시하지 않는다.

READY SHA: `fa06babe01d690dce3a184f415d69a9af03fbd995bc8a060345eeedcddf2cb37`
초기 physical SHA: `a7dcf136abc3b41f32ca6f2a76b8e2777717f15f851b4fc675fc82119de7f177`
초기 actuator state SHA: `5b25fe0f233d2a626fcfe989974ddeaa9dd8dfaa30b27e359c3c22f3720cad0c`
초기 goal/phase SHA: `e66f9c820a01e30229e6ecd8ce04b0de021e1da183f7569e553a24b3190b8b70`

관측 8.00/8.00 s. 거리 초기 0.400000 → 최종 0.382642 m, progress 0.017358 m. 최종 phase lower, hold 0.000 s, roll/pitch 8.769/-6.503 deg, belly 5.744 cm, HFE/KFE 1.1896/2.2827.
실제 첫 command9:12 [2.449293581093244e-18, 0.03999999910593033, 0.0]. Raw command·Identity exact 400/400, 400/400. 독립 command schedule 최대 오차 6.71e-09.
lower-blind 조건 400/400, tilt만 hold 차단 0.00 s.
화물 손실 0행, unsafe body 0행. Wrapper action clip 0행.

액추에이터 SHA는 저장된 sea_hidden_state/sea_cell_state/sea_input만 검증한다. solver/contact cache 전체를 해시한 값은 아니며 bitwise trajectory를 보장하지 않는다. cached reward는 진단 inference 실측이며 teacher가 있는 production 학습 total reward가 아니다. 이 한 seed의 결과를 전체 성능으로 일반화하지 않는다.

| same case | initial state SHA exact | first actual command | final distance m | final roll deg | hold s |
|---|---|---|---:|---:|---:|
| baseline | physical/SEA/control | [0.0, 0.0, 0.0] | 0.385493 | 9.3438 | 0.00 |
| lower-fixed | True | [2.449293581093244e-18, 0.03999999910593033, 0.0] | 0.382642 | 8.7689 | 0.00 |

첫 입력의 변경 채널 [9, 10]; command9:12 이외 동일=True. Progress 차이 0.002851 m, 최종 거리 차이 -0.002851 m. 명령 전달의 교정과 실제 frozen policy 목표 달성 여부를 각각 판단한다.
물리·reward·observation 및 나머지 설정 exact=True; camera eye/lookat exact=True. 공유 visualizer의 이전 사례 종료 camera가 이어질 수 있으며 해당 값은 JSON에 보존한다. Camera 차이 또는 미확정 GPU 수치 재현성 때문에 중앙 사례의 자세 차이를 보상·명령 수정 효과로 단정하지 않는다.

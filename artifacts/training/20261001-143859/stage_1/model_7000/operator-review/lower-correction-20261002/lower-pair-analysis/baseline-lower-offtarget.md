# lower-offtarget (0eecaddfa14f)

Synthetic phase2 진단이다. formal approach를 관찰하지 않았고 formal_success_eligible=false다. 8초는 관측 예산이며 formal 성공률로 표시하지 않는다.

READY SHA: `850a1135ecf1ecd4a365e9d79bb8e55350088363d36f262ac27f1c1127180492`
초기 physical SHA: `a7dcf136abc3b41f32ca6f2a76b8e2777717f15f851b4fc675fc82119de7f177`
초기 actuator state SHA: `5b25fe0f233d2a626fcfe989974ddeaa9dd8dfaa30b27e359c3c22f3720cad0c`
초기 goal/phase SHA: `e66f9c820a01e30229e6ecd8ce04b0de021e1da183f7569e553a24b3190b8b70`

관측 8.00/8.00 s. 거리 초기 0.400000 → 최종 0.385493 m, progress 0.014507 m. 최종 phase lower, hold 0.000 s, roll/pitch 9.344/-6.911 deg, belly 5.276 cm, HFE/KFE 1.2060/2.2874.
실제 첫 command9:12 [0.0, 0.0, 0.0]. Raw command·Identity exact 400/400, 400/400. 독립 command schedule 최대 오차 0.
lower-blind 조건 400/400, tilt만 hold 차단 0.00 s.
화물 손실 0행, unsafe body 0행. Wrapper action clip 0행.

액추에이터 SHA는 저장된 sea_hidden_state/sea_cell_state/sea_input만 검증한다. solver/contact cache 전체를 해시한 값은 아니며 bitwise trajectory를 보장하지 않는다. cached reward는 진단 inference 실측이며 teacher가 있는 production 학습 total reward가 아니다. 이 한 seed의 결과를 전체 성능으로 일반화하지 않는다.

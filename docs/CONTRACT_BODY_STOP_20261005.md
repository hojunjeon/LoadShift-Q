# 원 안 대상의 인간 확정과v4 도킹

사용자의 직접 답변: **본체·배는 원 안, 발3개는 밖에서도 접지·정지 가능**. 이전v3의 발3개 각각25cm 원 소속은 잘못된 대리조건이었다.

본체는7.5cm 안에서3D속도<.05m/s·각속도<.2rad/s·10도 이내·완전 굽힘 전 상태를 유지한다. 위치와 관계없이 실제 접지하고3D속도<.05인 발3개가0.5초 연속 정지하면lower에 진입한다. 배바닥은 기존25cm 원 안, 지면간격−.005~.10m·다리 굽힘·저속/자세·1초hold·8kg 화물 보존을 그대로 충족한다. scalar·batch·시계열 검산은 같은 per-foot 물리 정보를 사용한다. 발별 원 소속 숫자는 진단으로 남긴다.

학습의 goal_stance_alignment에서 stance_deficit만 제거했다. 원 밖 발을 벌점으로 주지 않고 기존premature folding 비용·weight−4·마스크와 다른 보상/제어를 보존한다. 새actor/critic/teacher/관측/PPO는 없다. 계약 이름은 belly-near-ground-v4-body-stop-3d이다.

9000의7800행을 새 정지조건으로 CPU 재채점하면 trial1/2/3은8.48/9.58/9.74s에 선행조건을 갖지만, trial0은최장.36s로 실패한다. 이것은 실제정책 재실행이나 미션 성공이 아니다. 원본 네 영상 모두 하강/hold 없이 끝났으므로 원0/4와actual failure를 유지한다. 두 평가와 잘못된 기준의 정정은9000/reassessment-20261005/adjudication-after-human-answer.json에 남겼다.

9307 최신 정책·critic·Adam·seed·episode를 저장하고17관련검사를 통과시킨 뒤 한 번 headless continue하여9308 실제PPO와 정확 로드·표시창0·신규 손실0을 확인했다.9500은193노출,10000은693노출이다. 실제 개선은 새500 영상/전체시계열로 판단한다. 제동경계 릴레이는 다음 별도 제어 후보이며 현재해결완료로 표시하지 않는다.

근거: artifacts/verification/body-stop-contract-20261005와9000 exact Opus5.5max counter/synthesis, docs/trainlog/261005.md의 최신 항목. 과거v3 파일·영상·판정을 고쳐 쓰지 않는다.

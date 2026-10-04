# Opus5.5 max 공동 학습 설계와 적용

2026-10-04 사용자 요청에 따라 Codex와 실제 `claude-opus-5-5 --effort max`의 의견을 종합했다. 성공한 실행의 modelUsage가 정확한 모델인지 확인했다. 앞선 최종 응답 미반환·파일 읽기 turn 한도·응답 token 한도 실패는 원본 로그에 보존하고 의견으로 사용하지 않았다.

선택은 **기존 동작 정책·critic·optimizer·PPO를 보존한 전환 curriculum**이다. 학습 reset을25%0m,12.5%near(.15/.3/.5m 균등),62.5%full5~8m로 분리한다. near방위는mapseed로세계·종류마다−π..π를뽑아해당batch에서고정한다. 실제mesh에서5종목표높이를한번측정하고,첫reset과native재시작에서정확한kind의높이를쓴다. 실제거리에따른기한을쓰되정식거리·지형·성공기준은유지한다. 공개episode_kind는0full/1zero/2..4near다.

실시간GUI를띄우지않는백그라운드GPU학습이다. 매500완료동결정책의1→현재→1→현재한full-sweep영상과수치·무결성검사로판단한다. 하트비트는없다. GUIenv0full강제는headless에서적용되지않는다.

근거리정체·하강정체·기울기·지각은진단용분류로추가하며gate를대체하지않는다. 성공한정식미션의실제obs49/action12를교사후보데이터로보존한다. 데이터가있다고모방학습을적용했다고주장하지않는다. 임의LLM각도를정답으로넣지않는다.

내초기안의근거리명령변경은보류했다. Opus의비판은내각도별연속yaw초안과일부다르지만,두안의실제물리우열이검증되지않았고현재full훈련이95.84%이므로행동의미를유지해표본공백부터검증한다. 비대칭critic과lowerteacheranchor도보류한다.5500새증거에서근거리실패가재발하면critic을별도단일변경으로검토하고,하강실패에는같은seed의교사우월성을먼저확인한다.

MoviePy253입력프레임이254로인코딩되는부동소수종단오류를실제CPU인코더로재현했다. `nextafter(N/fps,0)`으로원본253프레임을정확히253개인코딩하며엄격감사는유지한다. 실패partial원본과frozen5000은변조하지않는다.

첨부문서의95.84%는실제full5~8m227281회중217834회로확인됐지만확률적훈련값이며결정적500심사성공률이아니다. BeyondRobustness의하중적응은유용한후속연구지만4~10kg무작위화·0m연습대체·PPO10배변경은이번계약과충돌한다.2312.11460은HIM이고DreamWaQ인용은정정해야한다.

원본정책은interrupt5036이며새단계0이나공식gait재초기화를사용하지않는다. actor·critic·Adam의정확한로드검사를startup-preservation.json에남긴다. 기존checkpoint가전체RNG상태를저장하지않으므로masterseed·episode계보보존과RNG비트동일성을구분한다.

검증: 새관련CPU검사22개PASS,기존capture/ground검사4개PASS,4500길이인코더검사PASS. 전체legacy pipeline테스트의첫모델경로실패는미수정HEAD에서도같이재현됐다. 이는새학습성능검증이아니다. 실제개선은새완료500산출물에서판단한다.

근거: [공동판정](../artifacts/verification/opus-learning-strategy-20261004/joint-design.json), [Opus최종안](../artifacts/verification/opus-learning-strategy-20261004/opus-design.json), [정확모델실행](../artifacts/verification/opus-learning-strategy-20261004/opus-execution.json).

## 실제 적용 확인

5036 정확한 정책에서 headless GPU로 재개했고 첫 완료 PPO5037을 확인했다. actor·critic·Adam의 정확한 로드 보존 검사가 모두 통과했다. 초기 표본은 full7649/zero3102/near529·499·509다. num_envs12288·seed20260930·8kg·actor49·다음5500을 보존했다. 최초 CP949 상태 해석 오류는 UTF8로 고친 뒤 재시작했고 새 가중치 손실은 없다. [스타트업 근거](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/opus-learning-strategy-20261004/startup-verification.json). 효과는 새5500 증거에서 판단한다.

# KThermo

**전문가 수준의 열역학 & 3D 열전달 시뮬레이터 · Kreate 3D CAD 양방향 연동 · MCP 서버**
*Expert-Grade Thermodynamics & 3D Heat-Transfer FEA/FVM Simulator · Bidirectional Kreate 3D CAD Link · MCP Server*

---

## 스크린샷 미리보기 / Screenshots (`v1.4.0`)

![KThermo Feature Graphic](screenshots/store_assets/feature_graphic_1024x500.png)

| 데스크톱 3D CFD · X-Ray · 부품 직접 조작 | 데스크톱 원클릭 CAE 마법사 · 파레토 · SIMP |
| :---: | :---: |
| ![Desktop 3D CFD & Direct Manipulation](screenshots/tablet/02_desktop_cfd_xray.png) | ![Desktop Guided CAE Wizard](screenshots/tablet/05_desktop_pareto_uq_topo.png) |

| 모바일 3D CFD 유선 & X-Ray | 모바일 화이트박스 자동 역설계 | 모바일 원클릭 CAE 마법사 |
| :---: | :---: | :---: |
| ![Mobile 3D CFD](screenshots/phone/02_3d_cfd_streamlines.png) | ![Mobile White-Box Auto-Tune](screenshots/phone/06_mobile_touch_workflow.png) | ![Mobile CAE Wizard](screenshots/phone/04_cae_optimization.png) |

> 전체 스토어 등록용 고해상도 스크린샷(`1920×1080` 태블릿·데스크톱 6종 / `1080×1920` 스마트폰 6종)은 [`screenshots/`](screenshots/README.md) 폴더에서 확인할 수 있습니다.

---

## 주요 기능 / Key Features

### 1. 3D 열전달·유동 FVM/FEA 솔버 (`kthermo-core::solver3d`, `cfd_channel`, `report`)
- **정상 상태(Steady-state) & 과도 상태(Transient, 엔탈피 기반 2차 정확도 SDIRK2)** 3D 유한체적(FVM) 솔버: 격자면이 부품 경계와 정확히 일치하는 **형상 맞춤 비균일 격자**, 곡면·임포트 형상의 실제 접촉 면적 반영, 결과가 시간 간격에 좌우되지 않는 과도 해석 + **시간 변화 발열 프로파일(일정/스텝 펄스/주기 PWM)** + **과도 승온 실시간 애니메이션 재생(▶/⏸, 배속, $T(t)$ 곡선)**
- **이방성·다중물리·외장/항공우주 실무 소재 22종(카테고리·전도 별점·상대 단가) & 사용자 정의 물성 에디터**: $k_{xy}$ vs $k_z$ 이방성 전도(흑연 시트 `GraphiteSpreader`, SiC, 4층 PCB, 리튬이온 셀), **외장 케이스 ABS 플라스틱(`AbsPlastic`, 접촉 화상 점검)**, **상변화 잠열재 PCM(`ParaffinPcm55`, $T_m=55^\circ\text{C}$, $L=210\ \text{kJ/kg}$ 엔탈피법 과도 잠열 흡수)**, **히트파이프(`CopperHeatPipe`) & 베이퍼챔버(`VaporChamberCu`)** 초고전도 등가 모델 + 드라이아웃 한계 자동 판정, **항공우주 초내열합금(`Inconel718`, $T_{\lim}=980^\circ\text{C}$) & 세라믹 열차폐 코팅(`YszTbc`, $T_{\lim}=1400^\circ\text{C}$)** + **실생활·산업·항공 9종 3D 시나리오 프리셋(밀폐형 GaN 충전기·고출력 LED·노트북 히트파이프·모터 드라이버 제어함·CPU 방열판·EV 배터리·다중칩 PCB·증기배관·가스터빈 블레이드)**
- **신뢰성·역해석 툴킷 (`kthermo-core::reliability`, `flow_network`)**: 과도 응답에서 **Foster / Cauer 다단 RC 동적 열회로망** 자동 추출 및 **SPICE(`.cir`/LTspice/PSpice) `.subckt` 넷리스트** 내보내기, 실험 열전대 CSV 기반 대류계수($h$)·TIM 접촉열저항($R''_c$) **역보정(Inverse Calibration)**, **팬 P-Q 곡선 운전점 자동 매칭**, **병렬 냉각수 매니폴드 유량 분배 네트워크(Darcy-Weisbach)** 해석
- **NAFEMS / 해석해 V&V 벤치마크 검증 (`kthermo-core::benchmarks`)**: 평판 전도·대류, 균일 체적발열, 중공 원통, 집중용량 냉각, **NAFEMS T4 2차원 열전도**, 0.2 mm 박막(TIM) 적층, 원통 대류 면적, 핀 이론, 비선형 표면 복사, 반무한 고체 과도 전도(erfc), 상변화 잠열 보존을 해석해·공인값과 자동 비교하고 QA HTML 인증서 출력. 오차는 섭씨 눈금값이 아니라 **문제를 구동하는 온도차 기준(%)** 으로 계산
- **실시간 3D GPU 뷰포트 UX & 섬세한 흐름 시각화 (v0.9.2 업그레이드)**: 5종 컬러맵 + **수동 컬러바 범위 잠금(Min/Max Lock)**, **1클릭 카메라 뷰 스냅(`Iso / Top / Front / Right / Fit`)**, **와이어프레임 & 프레넬 반투명 X-Ray 모드**, **다중 부품 분해도(Exploded View 0~100%) & 부품별 표시/숨김(Show/Hide)**, **RK2 곡선 유선 + Chaikin 스무딩 + Bishop 프레임 8각 3D 유선관(Streamtube) · 조각 에어로다이나믹 화살촉 · 실시간 3D 발광 입자 트레일(Particle Advection & 곡선 혜성 꼬리) · 황금비 위상차 발광 펄스 + UI 실시간 밀도(35~150%)·두께(45~220%)·속도(0.25~2.5×) 조절 바(데스크톱 & 모바일)**, 단면 슬라이스 반영 **3D 표면 호버 실시간 온도 툴팁 & 클릭 Ray-Picking 프로브 고정**, **3D 열변형(Thermal Warpage) 과장 시각화 및 변형 `.glb` Kreate 내보내기**
- **적응형 3단/4단 워크플로 사이드바 & 작업 생산성**: 초보자 3단계(`1. 모델 / 2. 열·냉각 / 3. 결과·해결`) 및 전문가 4단계(`1. 형상 / 2. 경계 / 3. 해석 / 4. 검증`) + 상시 고정 PASS/진행률 바, **자동저장 복원 & 최근 프로젝트 8개**, **비동기 백그라운드 솔버(60 FPS 무중단 UI + 실시간 진행률 + 중단 버튼)**, **OS 파일 드래그앤드롭(`STEP/IGES/STL/OBJ/.kthermo`)**, **씬 Undo/Redo(`Ctrl+Z`/`Ctrl+Y`)**, **단축키(`F5`, `1~4`, `R`, `Space`)** 지원
- **자동 설계 기준 판정(`PASS`/`MARGINAL`/`FAIL`)**: 부품별 허용온도·안전 마진, 열응력 안전율(FoS), 히트파이프 드라이아웃/PCM 용융률, CFD 압력강하 한계, FVM 에너지 보존 오차를 자동 검수하여 UI 배너·HTML/CSV 보고서·MCP JSON에 출력
- **가상 열전대(Virtual Thermocouple) 프로브 & 1D 중심선 온도 분포 $T(x/y/z)$**: 3차원 삼선형 보간 기반 프로브 온도 계측 및 X/Y/Z 축 1D 온도 프로파일 차트
- **ASME V&V 20 격자 수렴성 검증(GCI)**: Coarse → Medium → Fine 다중 해상도 자동 검증, **관측 수렴 차수(observed order)** 기반 Richardson 외삽 점근 온도 $T_{\max,\infty}$ 및 `GCI_fine %` 산출
- **접촉열저항(TIM, $R''_c$) & 면별 경계조건**: 부품 접합면 열접촉저항, 방향별 면 경계조건(열유속 $q''$, 고정온도 $T$, 대류 $h$, 단열)
- **CAD 직접 임포트 & 고속 Z-스캔라인 복셀화(`STEP/IGES/STL/OBJ` · `Auto/mm/m/inch`)**: 순수 Rust **ISO 10303-21 STEP(`.step`/`.stp`)** B-Rep 멀티바디 파서 및 **IGES(`.iges`/`.igs`)** NURBS/서피스 파서 탑재, 형상 맞춤 격자 위 **Z-스캔라인 복셀화**로 대용량 CAD 고속 격자화 지원
- **다중 시나리오 DOE 비교 매트릭스 (`kthermo-core::doe`)**: 재질×풍속 2D 매트릭스, TIM 민감도, 발열량 부하 스윕(50~150%), 주변온도 마진 검증을 Rayon 병렬 해석으로 비교하고 파레토 최적(★) 후보 식별 + SVG 차트 포함 DOE HTML/CSV 내보내기
- **IEC 60747-15 / JEDEC JESD51 반도체 열저항 규격 리포트 (`kthermo-core::jedec`)**: $\theta_{JA}$, $\theta_{JC,\text{top}}$, $\theta_{JB}$, **$\Psi_{JT}$**, **$\Psi_{JB}$**, 최대 허용 전력 $P_{\max}$, AEC-Q100 등급별 온도 한계와의 비교 및 전력 디레이팅 곡선 $P_{\max}(T_A)$ 자동 산출
- **간이 CFD 채널 유동·압력강하 연동**: 실제유체 물성 기반 유로 단면적·수력직경 $D_h$, 층류(Shah-London)/난류(Gnielinski) 마찰계수·압력강하 $\Delta P$·팬/펌프 동력, 발달 대류계수 $h(x)$, 유동 방향 유체 온도 상승 $T_{\text{fluid}}(x)$ 연성 해석 및 **3D CFD 속도 벡터 오버레이**
- **다중 물리(Multiphysics)**: 온도 의존 열전도도 $k(T)$, 비선형 복사($\varepsilon \sigma (T^4 - T_\infty^4)$ 뉴턴 반복), 열응력(von Mises), 3D 열유속 벡터($\vec{q} = -k \nabla T$), 에너지 보존 오차 검증
- **엔지니어링 & 의사결정 보고서 내보내기**: **1페이지 평문 핵심 요약(접촉 화상 안전성 · 팬/소음 적합성 · 발열 수용 여유 · Top 3 권장 조치)** + 3D 스냅샷 + SVG 과도/CFD/JEDEC 디레이팅 그래프 + 설계 기준 판정표 + 가상 열전대 계측표 + JEDEC JESD51 규격표가 포함된 **HTML 보고서**, **결재용 PDF 1.4 보고서**, Excel 호환 UTF-8 **CSV**, 그리고 저장 직후 **OS 기본 앱 바로 열기** 지원
- **고속 병렬 선형 솔버**: CSR 희소 행렬 + **다단계 집합(aggregation) 대수 멀티그리드(K-cycle) 전처리 켤레기울기법**(열전도·CFD 압력·위상최적화 공용), 협력 취소·진행률 콜백, **원자적 저장 + 자동 크래시 복구(`.kthermo` 스키마 v2)**

### 1-B. 상용 CAE 멀티피직스 · 최적화 스튜디오 (`v1.0.0` Enterprise CAE)
- **실제 3D Navier-Stokes + Boussinesq 자연대류 CFD (`kthermo-core::cfd3d`)**: 3D 비압축성 투영법(엇갈림 격자, van Leer 이류, WALE 아격자 난류점성, `+Z` 열부력 플룸, 멀티그리드-PCG 압력 포아송 `∇·u=0`), 3D 유체 에너지 수송, RK2 3D 유선 오버레이. 정상상태에 이르지 않는 유동은 시간 평균값과 함께 `converged = false`로 표시
- **면대면(S2S) View-Factor 복사 & 폐공간 Radiosity (`kthermo-core::radiation_s2s`)**: 사각형 쌍의 해석적 형상계수 $F_{ij}$ × 광선 차폐율(부품은 경계 상자 6면으로 근사) 및 Gray-Diffuse 폐공간 복사 열전달 연립 해석
- **산업 특화 멀티피직스 (`kthermo-core::industry_physics`)**:
  - **PCB 동박률·써멀 비아(Thermal Via) 이방성 $k_{xy}/k_z$ 자동 계산기**
  - **전기-열(Electro-Thermal) 버스바 줄 발열($I^2 R(T)$) 연성 솔버**
  - **EV/ESS 리튬이온 배터리 열폭주(Thermal Runaway) Arrhenius 연쇄 전파 시뮬레이터** (UL 9540A / GB 38031 — 에어로젤/마이카 단열패드 전파 차단 판정)
  - **2-Resistor(JEDEC JESD15-3) & DELPHI(JESD15-4) Compact Thermal Model (CTM)** 추출
- **고급 설계 최적화 & 불확실성 정량화 (`kthermo-core::optimize_uq`, `topology_opt`)**:
  - **NSGA-II 다목적 파레토 프론티어 최적화** (최고온도 $T_{\max}$ vs 질량 vs 팬 압력강하 $\Delta P$, 원클릭 3D 적용)
  - **Monte Carlo 불확실성 정량화(UQ)** ($3\sigma$, P50/P95/P99, $C_{pk}$, 합격확률 %) + **$\pm 2\sigma$ 토네이도 민감도 차트**
  - **3D SIMP 열 위상 최적화 (`p=3`, Cone Filter, OC 이분법)**: 유기적 고전도 방열 구조 자동 도출 + 3D 뷰포트 실시간 미리보기 + Kreate CAD 전송
- **상용 후처리·표준 호환 & WGSL GPU Compute (`kthermo-core::post3d`, `export_cae`, `apps/kthermo::gpu_solver`)**:
  - **3D 등온면(Marching Tetrahedra Isosurface)**, **A/B 베이스라인 $\Delta T$ 3D 차분 오버레이**, **2D 단면 등온선 슬라이스**, **3D 면 직접 클릭 경계조건(Face-Pick BC)**
  - **ParaView VTK 3D 볼륨(`.vtk`)**, **FMI 2.0 Co-Simulation FMU (`modelDescription.xml` + C 소스)**, **순수 Rust 네이티브 승인용 PDF 1.4 보고서**, **FLIR 열화상 CSV 중첩 오차 비교(MAE/RMSE)** (데스크톱 네이티브 저장 대화상자 & 원클릭 파일 열기 연동)
  - **`wgpu` WGSL `@compute @workgroup_size(4,4,4)` 3D GPU Compute 열확산 솔버 & 처리량(MCells/s) 벤치마크**

### 2. 실제 유체 열역학 사이클 · 습공기선도(HVAC) & 물성 솔버 (`kthermo-core::fluids`, `cycles`, `psychrometrics`, `hx`)
- **실제 유체 10종**: Water/Steam, Air, R134a, R410A, R1234yf, CO₂, Ammonia, Nitrogen, Hydrogen, Methane — 유체별 기준 다변수 Helmholtz 상태방정식(물 IAPWS-95, CO₂ Span-Wagner, R134a Tillner-Roth 등)
- **플래시 솔버**: `(P, T)`, `(P, h)`, `(P, s)`, `(P, x)`, `(T, x)` 상태량 및 포화 돔(Saturation Dome) 계산
- **열역학 사이클 10종**: Rankine(재열/재생), Brayton(재생), **제트엔진 터보제트 추진 사이클(Turbojet — 비행 마하수 $M_0$, 추력 $F$, 비추력, 배기속도 $V_e$, TSFC, 추진·종합효율 & 3D 터빈 블레이드 자동 연동)**, **복합발전 CCGT (Brayton+HRSG+Rankine)**, **초임계 CO₂ 재생 브레이튼 (sCO₂)**, **유기 랭킨 폐열 발전 (ORC)**, 증기압축 냉동/히트펌프(VCC), Otto, Diesel, Stirling — 제1법칙 효율/COP 및 부품별 제2법칙 **엑서지 파괴(Exergy Destruction)** 분석
- **파라미터 민감도 스윕(Parametric Sweep)**: 압력비·최고온도·터빈효율·재생기 유용도 변화에 따른 효율/출력 곡선 실시간 플로팅
- **ASHRAE 습공기선도 & 실내 면적(m²/평) 기반 HVAC 냉방·제습 산정**: $T_{\text{db}}/\text{RH}/T_{\text{wb}}/T_{\text{dp}}/W/h/v$, **ASHRAE 55 쾌적영역**, 초보자 **실내 면적(`20/33/66/130 m²`)·희망 온도 기반 에어컨 냉방 능력(kW/평형) 및 하루 제습량(L/일)** 즉시 산정
- **T-s / P-h 선도 & 열교환기($\varepsilon$-NTU / LMTD) & 3D 폐루프 방열판 자동 최적화**

### 3. Kreate 3D CAD 실시간 양방향 코디자인 스튜디오 (`kthermo-kreate`)
- **실시간 소켓 브리지 (`bridge.json`) & 자동 동기화(Live Watch 1.5s)**: 실행 중인 [Kreate](https://github.com/MinaryHub/Kreate) 인스턴스의 형상 변경 지문을 1.5초 주기로 감지해 부품 크기·위치 수정 시 자동으로 메쉬를 다시 불러오고(`scene` / `mesh`) 부품별 재질·발열량 할당을 유지한 채 3D 열해석을 재실행
- **접촉면(TIM) & 간섭 자동감지 (`overlaps`)**: Kreate의 정밀 표면 접촉 엔진으로 맞닿은 부품쌍(`touching`)을 자동 탐색해 KThermo 계면 접촉열저항(`ContactInterface`)으로 즉시 매핑하고 형상 간섭(`crossing`)을 경고
- **고해상도 열화상 & 열변형(Warpage) GLB 임포트 (`import`) + 3D 핫스팟 마커 핀**: 연속 정점 컬러맵(`COLOR_0`)이 입혀진 3D 열화상 `.glb` 및 과장된 열변형 `.glb`를 Kreate 뷰포트에 직접 임포트하고, 최고온도($T_{\max}$) 3D 좌표에 발광 구 + 포인터 콘 마커 핀을 자동 배치(Kreate 원클릭 `Undo`/`Redo` 지원)
- **파라메트릭 열설계 CAD 어셈블리 생성기 3종**: 최적 핀 방열판(`Heatsink`), **EV 원통형 배터리 팩 + 수냉 콜드플레이트·매니폴드(`Battery Cold-Plate`)**, **다관식 열교환기(`Shell-and-Tube HX`)** 를 `kreate.ops.*`로 Kreate 뷰포트에 즉시 생성
- **파일 교환 & 프로젝트 저장**: STEP / IGES / OBJ / STL 가져오기(**단위 자동감지 + 3단계 초보자 열해석 마법사 + Android 네이티브 SAF 파일 피커 지원**), 열화상 `.glb`/OBJ 내보내기, 전체 해석 작업공간을 저장/복원하는 **`.kthermo` 프로젝트 파일**

### 4. MCP 서버 (`kthermo-mcp`) & CLI (`kthermo-cli`)
- AI 에이전트(Claude Desktop, Claude Code, Cursor, VS Code, Gemini CLI, Codex)와 연동하는 표준 JSON-RPC stdio **MCP 서버**
- 앱 내 원클릭 AI 클라이언트 설정 자동 등록 (`AI 연결` 탭)
- **Live GUI Sync 모드**(실행 중인 KThermo 화면 실시간 동기화 및 뷰포트 캡처) + **Headless 솔버 모드** 모두 지원

### 5. 상용 수준 × 비전문가 가이드 워크플로(초보자 & 전문가 듀얼 UX, `v1.3.0`) + 크로스 플랫폼 배포
- **비전문가 온보딩 & 의사결정 가이드 (`ui_guided`, `v1.3.0`)**: **목적별 작업 시작 홈 런처(`◎ 작업 홈`)**, **3D CAD 임포트 3단계 열해석 마법사**, **인터랙티브 `[?]` 공학 용어 사전(11개 핵심 개념·비유·실무 기준치)**, **신호등 평문 진단 카드(접촉 화상·소음·전력 여유·추천 행동)**, **설계안 A~D 비교 스냅샷(최고온도·예상 질량·상대 소재비용)**, **오프라인 한/영 자연어 설계 도우미(`⚡ 설계 도우미`, 예: `65도로 맞춰줘`, `구리로 바꿔줘`, `왜 뜨거워?`)**
- **적응형 화이트박스 초보자 모드(Adaptive White-Box Beginner)**: 전문가용 고정밀 물리 엔진을 100% 동일하게 구동하면서 `냉각 방식 / 부품 접촉 상태 / 표면 마감 / 해석 정밀도 / 기기 등급` 등 현실 언어를 실제 공학 수식(`= h W/m²K`, `R''_c mm²K/W`, `ε · T⁴`)과 투명하게 병기, **목표 온도 자동 역설계(3가지 물리 검증 후보안)**, **원클릭 과열 해결 처방(예상 온도 저감량 병기)**, **초보자 원클릭 상용 CAE 마법사 및 시각 결과 요약 카드(NSGA-II · 1,000개 양산 합격률 히스토그램 · 3D SIMP)** 제공
- **차세대 공학 조절 위젯 (`SmartParam`) & 3D 직접 조작**: 전 탭 수치 입력에 **단위·사칙연산 직접 입력(`35mm`, `1.2in`, `65*1.5`, `350K`, `2.5bar`)**, 터치·마우스 겸용 **`[−]`/`[+]` 미세 스텝(`Shift` 1/10 초미세 · `Ctrl` 5배)**, **`[↺]` 기본값 복원**, **물리 안전 구간 컬러 트랙 & 원탭 프리셋 칩**, **드래그 중 UI를 멈추지 않는 백그라운드 온도장 프리뷰(기본 모델 약 20~110 ms, 4코어 기준) → 릴리즈 시 전체 정밀도로 자동 확정 + 실시간 전후 `ΔT` 비교 배지**, **3D 뷰포트 부품 직접 클릭 인플레이스 팝오버(재질·발열량·숨김·면 경계조건)** 및 **인터랙티브 컬러바 드래그/CFD 풍향 기즈모** 탑재
- **전문가 모드(Expert)**: 격자 해상도, Newton/PCG 수렴 허용오차, 이방성/PCM/히트파이프 물성, 펄스/PWM 과도 발열, 3D 표면 Ray-Picking & 열변형 시각화, Foster/Cauer RC + SPICE, 팬 P-Q & 병렬 유로, NAFEMS V&V 인증, ASME GCI, IEC/JEDEC JESD51, DOE 매트릭스, CFD 유동 연성, 상용 CAE 스튜디오
- **지원 플랫폼 & 패키징**: Windows (`.zip` + NSIS `-setup.exe` 설치 마법사), macOS Apple Silicon & Intel (`.dmg` + `.tar.gz`), Linux (`.tar.gz`), Android (영구 서명 키스토어 기반 `arm64-v8a` APK + 단조 증가 SemVer `versionCode`) + **`SHA256SUMS.txt` 무결성 체크섬 매니페스트**
- **모바일 전용 터치 UI**: 스마트폰 세로/가로 및 태블릿 자동 대응 — **하단 5탭 네비게이션 바(`3D`·`T-s`·`HX`·`CAE`·`CAD`)**, **Android 노치·상태바·제스처바 안전영역(WindowInsets) 자동 보정**, **3D 풀스크린 뷰포트 + 플로팅 열판정/`ΔT` 배지/빠른 뷰 전환/엄지 FAB**, **세로형 반열림(44%)/전체(74%) 바텀시트 인스펙터**, **더블탭 카메라 리셋 & 멀티터치 핀치줌/2손가락 팬**, 데스크톱 상단 `모바일` 미리보기 전환 지원
- **5대 플랫폼 자동 업데이트 (`kthermo-core::updater`)**: 앱 시작 시 백그라운드 GitHub Releases 최신 버전 자동 확인(12시간 주기, 프리릴리즈 옵션, 버전 건너뛰기), 상단 버전 배지 및 **자동 업데이트 센터 모달**, **FIPS 180-4 SHA-256 무결성 검증**, 데스크톱(`kthermo`, `kthermo-cli`, `kthermo-mcp`, macOS `.app` 번들 포함) **원자적 인플레이스 교체 + 자동 롤백 + 원클릭 재시작**, Android 네이티브 인앱 다운로드 & 패키지 인스톨러 즉시 실행, CLI(`kthermo-cli update --apply`) 지원

---

## MCP 서버 설정 / MCP Configuration

Claude Desktop, Cursor, VS Code 등의 MCP 설정 파일에 아래 항목을 추가하거나, KThermo 앱 상단의 **MCP / AI 연결** 패널에서 원클릭으로 등록할 수 있습니다.

```json
{
  "mcpServers": {
    "kthermo": {
      "command": "/path/to/kthermo-mcp"
    }
  }
}
```

### 제공 MCP 도구 (39개)
- `fluid_state` — 실제 유체 상태량(PT/PH/PS/PX/TX) 계산
- `estimate_convection` — 대류 열전달 계수 $h$, Re, Pr, Nu 계산
- `solve_cycle` — 10종 열역학 사이클(Turbojet·CCGT·sCO₂·ORC 포함) 및 엑서지 해석
- `parametric_cycle_sweep` — 사이클 설계 변수 민감도 스윕(압력비·최고온도·터빈효율·재생기)
- `psychrometric_state` — ASHRAE 습공기 물성, ASHRAE 55 쾌적영역, 냉각·제습 코일 및 단열 혼합
- `design_heat_exchanger` — $\varepsilon$-NTU / LMTD 열교환기 설계
- `optimize_heatsink` — 목표 접합 온도 기반 방열판 핀 형상 해석적 최적화
- `optimize_3d_heatsink_loop` — 3D FVM+CFD 반복 폐루프 방열판 자동 최적화 및 Kreate 자동 전송
- `solve_3d_thermal` — 3D 열전달 FVM + 이방성/PCM/히트파이프 + STEP/IGES/STL/OBJ 멀티바디 + 접촉열저항 + 면별 BC + 간이 CFD 연성 해석 + 프로브·설계 판정·JEDEC 지표
- `run_cfd_3d_navier_stokes` — 3D 비압축성 Navier-Stokes + Boussinesq 자연대류 CFD 유동·압력강하·유선 해석
- `run_s2s_radiation` — 면대면(S2S) View-Factor 복사 Radiosity + PCB 이방성 $k$ · 버스바 줄 발열 · DELPHI CTM 추출
- `run_battery_thermal_runaway` — EV/ESS 리튬이온 배터리 열폭주 Arrhenius 연쇄 전파 및 단열패드 차단 시뮬레이션
- `run_pareto_optimization` — NSGA-II 다목적 파레토 프론티어 방열판 최적화 ($T_{\max}$ · 질량 · $\Delta P$)
- `run_monte_carlo_uq` — Monte Carlo $3\sigma$ 불확실성 정량화($C_{pk}$·합격률 %) 및 $\pm 2\sigma$ 토네이도 민감도 분석
- `run_topology_optimization` — 3D SIMP 열 위상 최적화 및 유기적 방열 구조 3D 메쉬 추출
- `export_cae_artifacts` — ParaView VTK 3D 볼륨(`.vtk`) · FMI 2.0 FMU(`modelDescription.xml`+C) · 네이티브 승인용 PDF 1.4 보고서 내보내기
- `mesh_convergence_study` — ASME V&V 20 다중 격자 수렴성 검증 (Richardson 외삽 $T_{\max,\infty}$ & `GCI_fine %`)
- `sample_thermal_probes` — 3D 가상 열전대 프로브 계측 및 1D 중심선 온도 분포 $T(x/y/z)$ 추출
- `audit_thermal_design` — 온도 한계·안전 마진·열응력 FoS·CFD $\Delta P$·에너지 보존 `PASS`/`MARGINAL`/`FAIL` 자동 검수
- `import_cad_inspect` — ISO 10303 STEP/IGES/STL/OBJ CAD 어셈블리 단위·솔리드·삼각형 검사 및 즉시 열해석
- `run_doe_matrix` — 다중 시나리오 DOE 병렬 비교 매트릭스, 파레토 최적 판별 및 HTML/CSV 보고서 생성
- `jedec_thermal_report` — IEC 60747-15 / JEDEC JESD51 열저항($\theta_{JA}$, $\theta_{JC}$, $\theta_{JB}$, $\Psi_{JT}$, $\Psi_{JB}$, $P_{\max}$, 디레이팅 곡선) 추출 및 CSV 내보내기
- `extract_rc_thermal_network` — Foster/Cauer 동적 RC 열회로망 추출 및 LTspice/PSpice `.subckt` SPICE 넷리스트 생성
- `calibrate_thermal_model` — 실험 열전대 측정값으로부터 대류계수 $h$ 및 TIM 접촉열저항 $R''_c$ 자동 역보정
- `solve_fan_and_flow_network` — 팬 P-Q 곡선 운전점 매칭 및 병렬 냉각수 매니폴드 유량 분배 해석
- `run_vv_benchmarks` — NAFEMS / 해석해 V&V 벤치마크 실행 및 HTML QA 인증서 생성
- `pull_kreate_and_solve` — 실행 중인 Kreate 씬에서 메쉬 + 접촉면(TIM)을 불러와 3D 열해석 수행
- `detect_kreate_thermal_contacts` — Kreate `overlaps` 엔진으로 어셈블리 접촉면(TIM) 및 간섭 자동 감지
- `push_heatsink_to_kreate` — 최적화된 방열판 3D 모델을 Kreate에 생성
- `push_battery_coldplate_to_kreate` — EV 원통형 배터리 팩 + 수냉 콜드플레이트·매니폴드 CAD를 Kreate에 생성 및 3D 열해석
- `push_heat_exchanger_to_kreate` — $\varepsilon$-NTU 열교환기 설계를 3D 다관식 열교환기 CAD로 Kreate에 생성
- `push_thermal_overlay_to_kreate` — 3D 열해석 후 고해상도 열화상 `.glb` 임포트 + 3D 핫스팟 마커 핀을 Kreate에 배치
- `push_topology_to_kreate` — 3D SIMP 위상 최적화 결과를 온도 컬러맵 `.glb`로 Kreate에 임포트
- `push_flow_overlay_to_kreate` — CFD 유선관·열유속 유선을 컬러 `.glb`로 Kreate에 임포트
- `capture_kreate_viewport` — 실행 중인 Kreate 3D CAD 뷰포트 PNG 캡처
- `export_thermal_mesh` — 열화상 컬러맵이 입혀진 `.glb`/`.obj` 내보내기
- `export_thermal_report` — SVG 차트 포함 HTML 엔지니어링 보고서 및 CSV 내보내기
- `capture_thermal_viewport` — 실행 중인 KThermo 3D 뷰포트 PNG 캡처
- `check_updates` — GitHub Releases 최신 버전 확인 및 플랫폼별 업데이트 패키지 메타데이터 조회

---

## 빌드 방법 / Building from Source

### 데스크톱 (Linux / macOS / Windows)

```bash
# Linux 필수 시스템 패키지 (Ubuntu/Debian)
sudo apt-get install -y libxkbcommon-dev libwayland-dev libx11-dev \
  libxcursor-dev libxrandr-dev libxi-dev libgl1-mesa-dev libudev-dev libdbus-1-dev

# 릴리즈 빌드 (GUI + MCP 서버 + CLI)
cargo build --release -p kthermo -p kthermo-mcp -p kthermo-cli

# 전체 테스트 실행
cargo test --workspace
```

### Windows 크로스 컴파일 (Linux → Windows GNU)

```bash
rustup target add x86_64-pc-windows-gnu
cargo build --release --target x86_64-pc-windows-gnu -p kthermo -p kthermo-mcp -p kthermo-cli
```

### Android APK (arm64-v8a, Vulkan NativeActivity)

```bash
rustup target add aarch64-linux-android
cargo install cargo-ndk --locked

cargo ndk -t arm64-v8a --platform 26 --link-libcxx-shared \
  -o apps/kthermo-android/gradle/app/src/main/jniLibs \
  build --release -p kthermo-android

cd apps/kthermo-android/gradle
gradle --no-daemon assembleRelease
# 결과 APK: apps/kthermo-android/gradle/app/build/outputs/apk/release/app-release.apk
```

### CLI 사용 예시

```bash
# 실제 유체 상태량 (수증기 8 MPa, 500°C)
kthermo-cli state Water 8000000 773.15

# 복합발전 CCGT / 초임계 CO2 / ORC 사이클 + 엑서지 분석
kthermo-cli cycle ccgt
kthermo-cli cycle sco2

# ASHRAE 습공기 상태 및 냉각·제습 코일 부하 (32°C, 68% RH, 코일 11°C)
kthermo-cli psychro 32 68 11

# 3D CPU 방열판 열해석 + CFD + HTML/CSV 보고서 + GLB 내보내기
kthermo-cli thermal3d Cpu cpu_thermal.glb --cfd --velocity 3.5 --html report.html --csv results.csv

# ASME V&V 20 다중 격자 수렴성 검증 (GCI & Richardson 외삽)
kthermo-cli convergence Cpu

# 다중 시나리오 DOE 비교 매트릭스 + 파레토 HTML/CSV 보고서
kthermo-cli doe Cpu MaterialAirflow --html doe.html --csv doe.csv

# IEC 60747-15 / JEDEC JESD51 열저항 규격(θ_JA, θ_JC, θ_JB, Ψ_JT, Ψ_JB)
kthermo-cli jedec Pcb --csv jedec.csv

# Foster/Cauer 동적 RC 열회로망 추출 & SPICE 넷리스트
kthermo-cli rc Cpu --spice cpu_thermal.cir

# 팬 P-Q 곡선 운전점 매칭 & 병렬 냉각수 매니폴드 유로 해석
kthermo-cli fan-pq Cpu 80mm
kthermo-cli flow-net 0.08

# NAFEMS / 해석해 V&V 벤치마크 검증 인증서
kthermo-cli benchmark --html vv_certificate.html

# STEP/IGES/STL/OBJ CAD 어셈블리 단위·솔리드 검사
kthermo-cli cad-inspect model.step

# Kreate 실시간 연동 (방열판 / EV 배터리 콜드플레이트 / 다관식 열교환기 / 접촉감지 / 열화상 오버레이)
kthermo-cli kreate-heatsink 120
kthermo-cli kreate-battery 2 4 12
kthermo-cli kreate-hx
kthermo-cli kreate-contacts
kthermo-cli kreate-overlay Cpu
```

---

## 라이선스 / License

Dual-licensed under **MIT** or **Apache-2.0**. Bundled fonts (Pretendard, IBM Plex Mono) are licensed under SIL OFL 1.1; see [THIRD_PARTY.md](THIRD_PARTY.md).

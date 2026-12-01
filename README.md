# KThermo

**전문가 수준의 열역학 & 3D 열전달 시뮬레이터 · Kreate 3D CAD 양방향 연동 · MCP 서버**
*Expert-Grade Thermodynamics & 3D Heat-Transfer FEA/FVM Simulator · Bidirectional Kreate 3D CAD Link · MCP Server*

---

## 주요 기능 / Key Features

### 1. 3D 열전달·유동 FVM/FEA 솔버 (`kthermo-core::solver3d`, `cfd_channel`, `report`)
- **정상 상태(Steady-state) & 과도 상태(Transient, Crank-Nicolson $\theta = 0.65$)** 3D 복셀 유한체적(FVM) 솔버 + **과도 승온 실시간 애니메이션 재생(▶/⏸, 배속, $T(t)$ 곡선)**
- **접촉열저항(TIM, $R''_c$) & 면별 경계조건**: 부품 접합면 열접촉저항, 방향별 면 경계조건(열유속 $q''$, 고정온도 $T$, 대류 $h$, 단열)
- **간이 CFD 채널 유동·압력강하 연동**: 실제유체 물성 기반 유로 단면적·수력직경 $D_h$, 층류(Shah-London)/난류(Gnielinski) 마찰계수·압력강하 $\Delta P$·팬/펌프 동력, 발달 대류계수 $h(x)$, 유동 방향 유체 온도 상승 $T_{\text{fluid}}(x)$ 연성 해석 및 **3D CFD 속도 벡터 오버레이**
- **다중 물리(Multiphysics)**: 온도 의존 열전도도 $k(T)$ (12종 고체 프리셋), 비선형 복사($\varepsilon \sigma (T^4 - T_\infty^4)$ 뉴턴 반복), 열응력(von Mises), 3D 열유속 벡터($\vec{q} = -k \nabla T$), 에너지 보존 오차 검증
- **엔지니어링 보고서 내보내기**: 3D 스냅샷 + SVG 과도/CFD 그래프 + 부품 안전성 표가 포함된 **HTML 보고서** 및 Excel 호환 UTF-8 **CSV**
- **고속 병렬 선형 솔버**: CSR 희소 행렬 + Rayon 병렬 Jacobi-PCG
- **실시간 3D GPU 열화상 뷰포트**: `wgpu` + `egui` 기반 5종 컬러맵(Ironbow, Turbo, Inferno, Viridis, Coolwarm), 단면 슬라이스(Cut-Plane), 열유속·CFD 유동 화살표 오버레이

### 2. 실제 유체 열역학 사이클 & 물성 솔버 (`kthermo-core::fluids`, `cycles`, `hx`)
- **실제 유체 10종**: Water/Steam (IAPWS Wagner $P_{\text{sat}}$), Air, R134a, R410A, R1234yf, CO₂, Ammonia, Nitrogen, Hydrogen, Methane — Peng-Robinson 상태방정식 이탈 함수 + Lee-Kesler 포화곡선
- **플래시 솔버**: `(P, T)`, `(P, h)`, `(P, s)`, `(P, x)`, `(T, x)` 상태량 및 포화 돔(Saturation Dome) 계산
- **열역학 사이클 6종**: Rankine(재열/재생), Brayton(재생), 증기압축 냉동/히트펌프(Vapor Compression), Otto, Diesel, Stirling — 제1법칙 효율/COP 및 부품별 제2법칙 **엑서지 파괴(Exergy Destruction)** 분석
- **T-s / P-h 선도 & 열교환기($\varepsilon$-NTU / LMTD) & 방열판 자동 최적화**

### 3. Kreate 3D CAD 양방향 연동 (`kthermo-kreate`)
- **실시간 소켓 브리지 (`bridge.json`)**: 실행 중인 [Kreate](https://github.com/MinaryHub/Kreate) 인스턴스를 자동 탐색하여 3D 메쉬를 월드 좌표계로 즉시 불러오고(`scene` / `mesh`), 해석된 온도 컬러맵 또는 최적화된 방열판 3D 모델을 Kreate로 즉시 전송(`run`)
- **파일 교환**: OBJ / STL 가져오기 및 열화상 정점 색상이 포함된 **glTF 2.0 Binary (`.glb`)** / OBJ 내보내기

### 4. MCP 서버 (`kthermo-mcp`) & CLI (`kthermo-cli`)
- AI 에이전트(Claude Desktop, Claude Code, Cursor, VS Code, Gemini CLI, Codex)와 연동하는 표준 JSON-RPC stdio **MCP 서버**
- 앱 내 원클릭 AI 클라이언트 설정 자동 등록 (`AI 연결` 탭)
- **Live GUI Sync 모드**(실행 중인 KThermo 화면 실시간 동기화 및 뷰포트 캡처) + **Headless 솔버 모드** 모두 지원

### 5. 초보자 & 전문가 듀얼 모드 + 크로스 플랫폼
- **초보자 모드(Beginner)**: 직관적인 한국어/영어 가이드, 프리셋 원클릭 해석, 핵심 요약 지표
- **전문가 모드(Expert)**: 격자 해상도, Newton/PCG 수렴 허용오차, 접촉열저항, 면별 경계조건, CFD 유동 연성, 엑서지 파괴 상세표, 단면/열유속 제어
- **지원 플랫폼**: Windows, macOS (Apple Silicon / Intel), Linux, Android (Vulkan NativeActivity APK)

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

### 제공 MCP 도구 (11개)
- `fluid_state` — 실제 유체 상태량(PT/PH/PS/PX/TX) 계산
- `estimate_convection` — 대류 열전달 계수 $h$, Re, Pr, Nu 계산
- `solve_cycle` — 6종 열역학 사이클 및 엑서지 해석
- `design_heat_exchanger` — $\varepsilon$-NTU / LMTD 열교환기 설계
- `optimize_heatsink` — 목표 접합 온도 기반 방열판 핀 형상 최적화
- `solve_3d_thermal` — 3D 열전달 FVM + 접촉열저항 + 면별 BC + 간이 CFD 연성 해석
- `pull_kreate_and_solve` — 실행 중인 Kreate 씬에서 메쉬를 불러와 3D 열해석 수행
- `push_heatsink_to_kreate` — 최적화된 방열판 3D 모델을 Kreate에 생성
- `export_thermal_mesh` — 열화상 컬러맵이 입혀진 `.glb`/`.obj` 내보내기
- `export_thermal_report` — SVG 차트 포함 HTML 엔지니어링 보고서 및 CSV 내보내기
- `capture_thermal_viewport` — 실행 중인 KThermo 3D 뷰포트 PNG 캡처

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

# 랭킨 사이클 + 엑서지 분석
kthermo-cli cycle Rankine

# 3D CPU 방열판 열해석 + 열화상 GLB 내보내기
kthermo-cli thermal3d Cpu cpu_thermal.glb

# 실행 중인 Kreate에 최적 방열판 전송 (120 W)
kthermo-cli kreate-heatsink 120
```

---

## 라이선스 / License

Dual-licensed under **MIT** or **Apache-2.0**. Bundled fonts (Pretendard, IBM Plex Mono) are licensed under SIL OFL 1.1; see [THIRD_PARTY.md](THIRD_PARTY.md).

; KThermo Windows x86_64 Installer (NSIS 3 Unicode)
; Built via: makensis /V3 /DAPP_VERSION=1.1.2 /DAPP_VERSION_4=1.1.2.0 packaging/windows/kthermo_installer.nsi

Unicode True

!ifndef APP_VERSION
  !define APP_VERSION "1.1.2"
!endif
!ifndef APP_VERSION_4
  !define APP_VERSION_4 "1.1.2.0"
!endif

!include "MUI2.nsh"

!define APP_NAME "KThermo"
!define APP_PUBLISHER "MinaryHub"
!define APP_URL "https://github.com/MinaryHub/KThermo"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\KThermo"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "..\..\dist\kthermo-windows-x86_64-setup.exe"
InstallDir "$LOCALAPPDATA\Programs\KThermo"
InstallDirRegKey HKCU "${UNINST_KEY}" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID lzma

!define MUI_ICON "..\..\assets\kthermo.ico"
!define MUI_UNICON "..\..\assets\kthermo.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\kthermo.exe"
!define MUI_FINISHPAGE_RUN_TEXT "KThermo 실행 (Launch KThermo)"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Korean"
!insertmacro MUI_LANGUAGE "English"

VIProductVersion "${APP_VERSION_4}"
VIFileVersion "${APP_VERSION_4}"
VIAddVersionKey /LANG=${LANG_KOREAN} "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=${LANG_KOREAN} "CompanyName" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=${LANG_KOREAN} "FileDescription" "KThermo 3D 열전달 FEA · CFD · CAE 스튜디오 설치 파일"
VIAddVersionKey /LANG=${LANG_KOREAN} "FileVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=${LANG_KOREAN} "ProductVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=${LANG_KOREAN} "LegalCopyright" "MIT OR Apache-2.0"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "CompanyName" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileDescription" "KThermo 3D Thermal FEA, CFD & CAE Studio Installer"
VIAddVersionKey /LANG=${LANG_ENGLISH} "FileVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "ProductVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=${LANG_ENGLISH} "LegalCopyright" "MIT OR Apache-2.0"

Section "Install"
  SetOutPath "$INSTDIR"

  File "..\..\dist\kthermo-windows-x86_64\kthermo.exe"
  File "..\..\dist\kthermo-windows-x86_64\kthermo-mcp.exe"
  File "..\..\dist\kthermo-windows-x86_64\kthermo-cli.exe"
  File "..\..\dist\kthermo-windows-x86_64\kthermo.ico"
  File "..\..\dist\kthermo-windows-x86_64\README.md"
  File "..\..\dist\kthermo-windows-x86_64\THIRD_PARTY.md"
  File "..\..\dist\kthermo-windows-x86_64\LICENSE-MIT"
  File "..\..\dist\kthermo-windows-x86_64\LICENSE-APACHE"

  CreateDirectory "$SMPROGRAMS\KThermo"
  CreateShortCut "$SMPROGRAMS\KThermo\KThermo.lnk" "$INSTDIR\kthermo.exe" "" "$INSTDIR\kthermo.ico" 0
  CreateShortCut "$SMPROGRAMS\KThermo\Uninstall KThermo.lnk" "$INSTDIR\Uninstall.exe" "" "$INSTDIR\kthermo.ico" 0
  CreateShortCut "$DESKTOP\KThermo.lnk" "$INSTDIR\kthermo.exe" "" "$INSTDIR\kthermo.ico" 0

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "${APP_URL}"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\kthermo.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\KThermo.lnk"
  Delete "$SMPROGRAMS\KThermo\KThermo.lnk"
  Delete "$SMPROGRAMS\KThermo\Uninstall KThermo.lnk"
  RMDir "$SMPROGRAMS\KThermo"

  Delete "$INSTDIR\kthermo.exe"
  Delete "$INSTDIR\kthermo-mcp.exe"
  Delete "$INSTDIR\kthermo-cli.exe"
  Delete "$INSTDIR\kthermo.ico"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\THIRD_PARTY.md"
  Delete "$INSTDIR\LICENSE-MIT"
  Delete "$INSTDIR\LICENSE-APACHE"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "${UNINST_KEY}"
SectionEnd

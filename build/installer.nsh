; Installer page: offer the optional AI add-ons. The installer itself stays small; it only records
; the choice in %LOCALAPPDATA%\LyrixMatch\addons\setup-choice.json, and the app downloads, checks and
; installs the add-ons when it first opens (the same code as Settings > AI add-ons).
!include MUI2.nsh ; for MUI_HEADER_TEXT (this file is read before electron-builder includes it)
!include nsDialogs.nsh
!include LogicLib.nsh
!include "${BUILD_RESOURCES_DIR}\addon-sizes.nsh" ; download sizes, written by helper\release.py

; ── Dark look, like the app ────────────────────────────────────────────────────────────────────
; MUI colours the header and the welcome/finish pages; lxDarken does every other page's controls.
; Checkboxes and radio buttons lose their Windows theme (a themed one ignores the text colour and
; stays black), push buttons get Windows' own dark style, and the title bar is dark too.
!define LX_BG 0x0B0B10
!define LX_FG 0xF0F0F0
!define LX_FIELD 0x17171F
!define MUI_BGCOLOR 0B0B10
!define MUI_TEXTCOLOR F0F0F0
!ifdef BUILD_UNINSTALLER
  !define LX_UN "un."
  !define MUI_CUSTOMFUNCTION_UNGUIINIT un.lxGuiInit
!else
  !define LX_UN ""
  !define MUI_CUSTOMFUNCTION_GUIINIT lxGuiInit
!endif

; Colours a window and every control in it. Push the window first.
Function ${LX_UN}lxDarken
  Exch $R9
  Push $R8
  Push $R7
  Push $R6
  SetCtlColors $R9 ${LX_FG} ${LX_BG}
  StrCpy $R8 0
  ${Do}
    FindWindow $R8 "" "" $R9 $R8
    ${If} $R8 == 0
      ${Break}
    ${EndIf}
    System::Call 'user32::GetClassNameW(p R8, w .R7, i 64)'
    ${If} $R7 == "Button"
      System::Call 'user32::GetWindowLongW(p R8, i -16) i .R6'
      IntOp $R6 $R6 & 0xF
      ${If} $R6 >= 2
      ${AndIf} $R6 <= 9
        System::Call 'uxtheme::SetWindowTheme(p R8, w " ", w " ")'
        SetCtlColors $R8 ${LX_FG} ${LX_BG}
      ${Else}
        System::Call 'uxtheme::SetWindowTheme(p R8, w "DarkMode_Explorer", p 0)'
      ${EndIf}
    ${ElseIf} $R7 == "Static"
      SetCtlColors $R8 ${LX_FG} ${LX_BG}
    ${ElseIf} $R7 == "Edit"
      SetCtlColors $R8 ${LX_FG} ${LX_FIELD}
    ${ElseIf} $R7 == "msctls_progress32"
      System::Call 'uxtheme::SetWindowTheme(p R8, w " ", w " ")'
      SendMessage $R8 0x409 0 0x8D5FDD   ; PBM_SETBARCOLOR, the app's pink (as 0xBBGGRR)
      SendMessage $R8 0x2001 0 0x1F1717  ; PBM_SETBKCOLOR
    ${ElseIf} $R7 == "SysListView32"
      System::Call 'uxtheme::SetWindowTheme(p R8, w "DarkMode_Explorer", p 0)'
      SendMessage $R8 0x1001 0 0x100B0B  ; LVM_SETBKCOLOR
      SendMessage $R8 0x1026 0 0x100B0B  ; LVM_SETTEXTBKCOLOR
      SendMessage $R8 0x1024 0 0xF2EDED  ; LVM_SETTEXTCOLOR
    ${EndIf}
  ${Loop}
  Pop $R6
  Pop $R7
  Pop $R8
  Pop $R9
FunctionEnd

Function ${LX_UN}lxGuiInit
  System::Call 'uxtheme::#135(i 2)'   ; SetPreferredAppMode(ForceDark): dark buttons and scroll bars
  System::Call 'dwmapi::DwmSetWindowAttribute(p $HWNDPARENT, i 20, *i 1, i 4)'   ; dark title bar
  Push $HWNDPARENT
  Call ${LX_UN}lxDarken
FunctionEnd

; Each page's own controls, when it shows.
Function ${LX_UN}lxPageShow
  FindWindow $0 "#32770" "" $HWNDPARENT
  Push $0
  Call ${LX_UN}lxDarken
FunctionEnd

!ifndef BUILD_UNINSTALLER
  ; A welcome page; the directory page after it gets the dark look too.
  !macro customWelcomePage
    !define MUI_PAGE_CUSTOMFUNCTION_SHOW lxPageShow
    !insertmacro MUI_PAGE_WELCOME
    !define MUI_PAGE_CUSTOMFUNCTION_SHOW lxPageShow
  !macroend
  ; electron-builder's own finish page, with the dark look.
  !macro customFinishPage
    Function StartApp
      ${if} ${isUpdated}
        StrCpy $1 "--updated"
      ${else}
        StrCpy $1 ""
      ${endif}
      ${StdUtils.ExecShellAsUser} $0 "$launchLink" "open" "$1"
    FunctionEnd
    !define MUI_FINISHPAGE_RUN
    !define MUI_FINISHPAGE_RUN_FUNCTION "StartApp"
    !define MUI_FINISHPAGE_RUN_TEXT "Open ${PRODUCT_NAME} now"
    !define MUI_PAGE_CUSTOMFUNCTION_SHOW lxFinishShow
    !insertmacro MUI_PAGE_FINISH
    ; The "Open LyrixMatch now" box: unthemed, so its label can be light.
    Function lxFinishShow
      StrCpy $0 $mui.FinishPage.Run
      System::Call 'uxtheme::SetWindowTheme(p r0, w " ", w " ")'
      SetCtlColors $0 ${LX_FG} ${LX_BG}
    FunctionEnd
  !macroend
!else
  !macro customUnWelcomePage
    !define MUI_PAGE_CUSTOMFUNCTION_SHOW un.lxPageShow
    !insertmacro MUI_UNPAGE_WELCOME
    !define MUI_PAGE_CUSTOMFUNCTION_SHOW un.lxPageShow   ; the uninstall progress page
  !macroend
!endif

; The uninstaller is compiled from this file too, without the page: keep its parts out of that pass.
!ifndef BUILD_UNINSTALLER
Var aiPack     ; word | line | none (empty when the page was not shown, e.g. a silent update)
Var aiVariant  ; nvidia | cpu
Var aiWord
Var aiLine
Var aiNone
Var aiNvidia
Var aiCpu
Var aiDialog

!macro customPageAfterChangeDir
  Page custom aiPageShow aiPageLeave
  !define MUI_PAGE_CUSTOMFUNCTION_SHOW lxPageShow   ; the install progress page
!macroend

Function aiPageShow
  !insertmacro MUI_HEADER_TEXT "AI add-ons (optional)" "The AI that times lyrics for you. You can add or remove it later in Settings."
  nsDialogs::Create 1018
  Pop $aiDialog
  ${NSD_CreateLabel} 0 0 100% 20u "LyrixMatch works without the AI: syncing by hand, the editors, lyrics search, export and embedding. Chosen add-ons download when the app first opens."
  Pop $0
  ${NSD_CreateRadioButton} 0 26u 100% 12u "Line and word timing"
  Pop $aiWord
  ${NSD_AddStyle} $aiWord ${WS_GROUP}
  ${NSD_CreateRadioButton} 0 40u 100% 12u "Line timing only"
  Pop $aiLine
  ${NSD_CreateRadioButton} 0 54u 100% 12u "Not now"
  Pop $aiNone
  ${NSD_CreateLabel} 0 74u 100% 10u "Run the AI on:"
  Pop $0
  ${NSD_CreateRadioButton} 0 86u 100% 12u "NVIDIA graphics card (much faster)"
  Pop $aiNvidia
  ${NSD_AddStyle} $aiNvidia ${WS_GROUP}
  ${NSD_CreateRadioButton} 0 100u 100% 12u "Any PC (processor only)"
  Pop $aiCpu
  ${NSD_CreateLabel} 0 118u 100% 20u "Download: line timing ${AI_LINE_CPU} (any PC) or ${AI_LINE_NVIDIA} (NVIDIA); word timing adds ${AI_WORD}."
  Pop $0

  ; "Not now" unless this page was already answered (Back, then Next): the AI is a big download.
  ${If} $aiPack == "line"
    ${NSD_Check} $aiLine
  ${ElseIf} $aiPack == "word"
    ${NSD_Check} $aiWord
  ${Else}
    ${NSD_Check} $aiNone
  ${EndIf}
  ; NVIDIA's driver puts nvapi.dll in the 32-bit system folder, which is what this installer sees.
  ${If} $aiVariant == "cpu"
    ${NSD_Check} $aiCpu
  ${ElseIf} $aiVariant == "nvidia"
  ${OrIf} ${FileExists} "$SYSDIR\nvapi.dll"
    ${NSD_Check} $aiNvidia
  ${Else}
    ${NSD_Check} $aiCpu
  ${EndIf}
  Push $aiDialog
  Call lxDarken
  nsDialogs::Show
FunctionEnd

Function aiPageLeave
  ${NSD_GetState} $aiLine $0
  ${NSD_GetState} $aiNone $1
  ${If} $0 == ${BST_CHECKED}
    StrCpy $aiPack "line"
  ${ElseIf} $1 == ${BST_CHECKED}
    StrCpy $aiPack "none"
  ${Else}
    StrCpy $aiPack "word"
  ${EndIf}
  ${NSD_GetState} $aiCpu $0
  ${If} $0 == ${BST_CHECKED}
    StrCpy $aiVariant "cpu"
  ${Else}
    StrCpy $aiVariant "nvidia"
  ${EndIf}
FunctionEnd

!endif

!macro customInstall
  ${If} $aiPack == "line"
  ${OrIf} $aiPack == "word"
    ; The user's own LOCALAPPDATA (the shell-folder variable points elsewhere for an all-users install).
    ReadEnvStr $0 LOCALAPPDATA
    CreateDirectory "$0\LyrixMatch\addons"
    FileOpen $1 "$0\LyrixMatch\addons\setup-choice.json" w
    FileWrite $1 '{"pack":"$aiPack","variant":"$aiVariant"}'
    FileClose $1
  ${EndIf}
!macroend

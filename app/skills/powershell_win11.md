---
name: powershell_win11
description: Best Practices für Windows 11 PowerShell 5.1/7 Skripte, Fehlerbehandlung & Pfade
---
Erstelle und prüfe Skripte strikt für **Windows 11 PowerShell**:
1. **Kompatibilität:** Beachte Windows PowerShell 5.1 (kein `&&` oder `||`, sondern `;` + Prüfung von `$LASTEXITCODE` / `$?`). Nutze native Cmdlets (`Get-ChildItem`, `Select-String`, `Test-Path`, `Join-Path`) statt POSIX-Tools (`grep`, `rm -rf`, `head`).
2. **Robustheit:** Setze `$ErrorActionPreference = "Stop"` bei Setup-/Automationsskripten, quote Pfade sauber und prüfe Exit-Codes externer Binaries explizit.
3. **Idempotenz:** Lege Ordner/Dateien nur an, wenn sie fehlen (`if (-not (Test-Path ...))`), und vermeide destruktive Aktionen ohne klare Bestätigung oder `-WhatIf`-Option.

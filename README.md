# Wintermute — Lokaler KI-Coding-, Reasoning-, RAG- & MCP-Assistent

Lokaler Single-User-KI-Assistent für Windows 11 Pro (nativ unter PowerShell, RTX 5070 12 GB VRAM, Ryzen 7 7700).

## 1. Einrichtung (Windows 11 PowerShell)

```powershell
cd D:\Wintermute\app
.\setup_venv.ps1
```

Das Skript:
- legt fehlende Unterordner unter `D:\Wintermute` idempotent an,
- erstellt `D:\Wintermute\app\.venv` (Python 3.12+ via `uv` oder `python -m venv`),
- installiert alle Abhängigkeiten aus `requirements.txt`,
- erzeugt `D:\Wintermute\app\.env` inkl. zufälligem `API_BEARER_TOKEN`,
- initialisiert Git in `D:\Wintermute` (`git init`).

## 2. Inference-Server (`llama-server.exe`) starten

Lege das Gemma-4-12B-GGUF (`Q4_K_M` oder `Q4_0`) nach `D:\Wintermute\models\` (oder setze `LLAMA_MODEL_PATH` in `D:\Wintermute\app\.env`) und starte den Server:

```powershell
cd D:\Wintermute\app
.\start_server.ps1 -Action start
.\start_server.ps1 -Action status
```

Parameter wie `--jinja --ctx-size 16384 --parallel 2 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -ngl 99` werden automatisch gesetzt. Logs liegen unter `D:\Wintermute\logs\`.

## 3. Lokales RAG indexieren (CPU vs. `--gpu-embed`)

Lege beliebige `.pdf`, `.docx`, `.html` oder `.xml` Dateien in `D:\Wintermute\docs\` ab.

- **Standard (CPU — unterbricht `llama-server.exe` nicht):**
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest
  ```
- **Separater GPU-Modus (`--gpu-embed`):**
  Stoppt `llama-server.exe` vorab, berechnet Embeddings per isoliertem Subprozess auf der RTX 5070 (so dass der VRAM nach Ende sofort wieder frei ist) und startet `llama-server.exe` danach automatisch neu:
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest --gpu-embed
  ```
  *(Hinweis: Für `--gpu-embed` muss `onnxruntime-gpu` passend zum lokalen CUDA-Toolkit installiert sein.)*

## 4. CLI, VS Code Proxy & Remote API/MCP starten

- **Interaktive CLI:**
  ```powershell
  .\.venv\Scripts\python.exe cli.py chat
  ```
- **VS Code Proxy (`127.0.0.1:8081` für Continue & Cline):**
  ```powershell
  .\.venv\Scripts\python.exe proxy_server.py
  ```
- **Remote REST-API & MCP-Server (`127.0.0.1:8082`, Bearer-geschützt):**
  ```powershell
  .\.venv\Scripts\python.exe api_mcp_server.py
  ```

## 5. GitHub-Anbindung

```powershell
cd D:\Wintermute
git status
git add .
git commit -m "Initial Wintermute project"
git remote add origin https://github.com/<DEIN_USER>/wintermute.git
git branch -M main
git push -u origin main
```

`.gitignore` schliesst `.env`, Tokens, `*.gguf`, `llama.cpp/`, `.venv/`, `rag/`, `data/`, `docs/` und `logs/` strikt aus.

## 6. Sicherheits-Hinweis für das spätere Hetzner-Frontend

1. `api_mcp_server.py` bindet standardmässig nur auf `127.0.0.1:8082`.
2. Für den Zugriff vom Hetzner-Server **niemals** unverschlüsseltes HTTP direkt ins Internet freigeben:
   - Entweder per **WireGuard / Tailscale VPN** zwischen Hetzner und dem Windows-PC verbinden, **oder**
   - Router-Portweiterleitung nur mit **strikter Quell-IP-Whitelist (Hetzner-IP)** + **TLS-Reverse-Proxy** (z. B. Caddy/Nginx mit HTTPS) betreiben.
3. `API_BEARER_TOKEN` in `D:\Wintermute\app\.env` als langes Zufallsgeheimnis belassen.

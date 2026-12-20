# GEMINI.md — Projekt Wintermute (Verbindliche Entwicklungsregeln)

Du entwickelst **Wintermute**, einen lokalen KI-Assistenten auf Windows 11 (Coding, Reasoning, RAG, Web-Suche, MCP, CLI, VS-Code-Proxy, Remote-API/MCP sowie produktive Multi-User-Web-BFF + PWA unter `web/` über Reverse-SSH-Tunnel zu Hetzner).

## 1. System & Laufzeitumgebung
- **Betriebssystem:** Windows 11 Pro, **nativ unter PowerShell** (kein WSL2 für Inference-Server oder GPU-Betrieb).
- **Hardware-Rahmen:** Ryzen 7 7700, RTX 5070 (12 GB GDDR7 VRAM), 32 GB DDR5 RAM (~10–15 GB durch Windows/Apps belegt), 1 Gbit LAN, Internet 900 Mbps Down / 50 Mbps Up.
- **Laufwerk & Speicher (`D:\Wintermute`):**
  - Alle Daten, Modelle, RAG-Datenbanken, Dokumente, Logs, Exporte und Code-Dateien gehören unter **`D:\Wintermute`** (inkl. `llama.cpp`-Binaries unter `D:\Wintermute\llama.cpp\`, sofern nicht anders in `.env` gesetzt).
  - Die Anwendung hat unter `D:\Wintermute` vollständigen Lese-/Schreib-/Löschzugriff; fehlende Unterordner sind idempotent anzulegen.
- **Python & `.venv`:**
  - Python 3.12+ ausschliesslich in den isolierten `.venv`s: `D:\Wintermute\app\.venv` (Core/CLI/API/Tests) und `D:\Wintermute\web\.venv` (Web-BFF/Tests).
  - In Skripten, PowerShell-Dateien und Test-Aufrufen immer explizit `.\.venv\Scripts\python.exe` (bzw. das jeweilige `.venv\Scripts\python.exe`) referenzieren.

## 2. Architektur- und Ressourcenregeln
- **Inference (`llama-server.exe`):** Läuft auf `127.0.0.1:8080/v1` mit dynamischer GGUF-Erkennung aus `D:\Wintermute\models\` und Admin-Runtime-Modellwechsel (`data/active_model.json`), Standard Gemma 4 12B (`Q4_K_M` / `Q4_0`), `--jinja`, `--ctx-size 16384`, `--parallel 2`, `--flash-attn on`, `--cache-type-k q8_0 --cache-type-v q8_0`, `-ngl 99`.
- **RAG (`sqlite-vec` + SQLite FTS5):** Kein MongoDB und kein schwerer DB-Daemon. Hybrid Search über eine lokale SQLite-Datei unter `D:\Wintermute\rag\`.
- **Embeddings:** Standardmässig **ausschliesslich auf CPU** (damit das aktive LLM dauerhaft im 12-GB-VRAM bleibt und laufendes RAG-/Web-Ingesting nicht blockiert). Nur bei explizitem `--gpu-embed` wird `llama-server.exe` temporär gestoppt, Embeddings per isoliertem Subprozess auf der RTX 5070 gerechnet und `llama-server.exe` danach neu gestartet.
- **Kein doppelter Core-Code:** `cli.py`, `proxy_server.py` (`127.0.0.1:8081`) und `api_mcp_server.py` (Port `8082`) bauen auf demselben `wintermute`-Core auf.
- **Core-First & Parität (CLI + Web):** Neue Features immer zuerst in `wintermute/core.py` implementieren, über `api_mcp_server.py` exponieren und standardmässig sowohl in `cli.py` als auch im Web-Client (`web/`) verfügbar machen, sofern im Browser sinnvoll; CLI und Web bleiben reine Präsentations-Adapter.
- **Web-Assets & Cache-Busting:** Bei jeder Änderung unter `web/static/` (`index.html`, `styles.css`, `app.js`, `markdown.js`) immer gemeinsam `?v=<N>` in `index.html`, `app.js` und `sw.js` sowie `CACHE_NAME` in `sw.js` hochzählen.
- **Sicherheit:** Lokaler Bind auf `127.0.0.1`; `api_mcp_server.py` zwingend mit Bearer-Token (`API_BEARER_TOKEN` aus `.env`) absichern, Remote-Uplink per Reverse-SSH-Tunnel zu Hetzner, Web-BFF (`web/`) mit Multi-User-Session-Auth und CSRF-/Origin-Prüfung.

## 3. Code-Qualität & Git
- **Kein Platzhalter-Code:** Keine `TODO`-Stubs, `pass`-Lücken oder abgekürzten Auslassungen in ausgeliefertem Code.
- **Stil:** Python 3.12+, PEP 8, konsequente Type Hints, `pydantic-settings` für `.env` und `config.yaml`, DRY/SOLID, parametrisierte SQL-Queries, Pfadvalidierung gegen Path Traversal, sauberer `Ctrl+C`-Abbruch und klare Fehlerbehandlung.
- **Git-Hygiene:** `.gitignore` muss `.env`, Tokens, `*.gguf`, `llama.cpp/`, `.venv/`, `rag/`, `logs/` und `data/` zuverlässig ausschliessen.
- **Auto-Commit & Push:** Nach abgeschlossenen und verifizierten Änderungen immer direkt sauber committen und auf `origin main` pushen (sofern keine explizite gegenteilige Anweisung vorliegt).
- **Antwortverhalten:** Direkt, technisch präzise, kompakt und ohne Floskeln; Änderungen nachvollziehbar begründen.
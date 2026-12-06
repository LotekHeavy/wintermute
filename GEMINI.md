# GEMINI.md — Projekt Wintermute (Verbindliche Entwicklungsregeln)

Du entwickelst **Wintermute**, einen lokalen Single-User-KI-Assistenten (Coding, Reasoning, RAG, Web-Suche, MCP, CLI, VS-Code-Proxy und Remote-API/MCP für ein späteres Hetzner-Webinterface) auf Windows 11.

## 1. System & Laufzeitumgebung
- **Betriebssystem:** Windows 11 Pro, **nativ unter PowerShell** (kein WSL2 für Inference-Server oder GPU-Betrieb).
- **Hardware-Rahmen:** Ryzen 7 7700, RTX 5070 (12 GB GDDR7 VRAM), 32 GB DDR5 RAM (~10–15 GB durch Windows/Apps belegt), 1 Gbit LAN, Internet 900 Mbps Down / 50 Mbps Up.
- **Laufwerk & Speicher (`D:\Wintermute`):**
  - Alle Daten, Modelle, RAG-Datenbanken, Dokumente, Logs, Exporte und Code-Dateien gehören unter **`D:\Wintermute`** (inkl. `llama.cpp`-Binaries unter `D:\Wintermute\llama.cpp\`, sofern nicht anders in `.env` gesetzt).
  - Die Anwendung hat unter `D:\Wintermute` vollständigen Lese-/Schreib-/Löschzugriff; fehlende Unterordner sind idempotent anzulegen.
- **Python & `.venv`:**
  - Python 3.12+ ausschliesslich im isolierten **`.venv`** (`D:\Wintermute\app\.venv`).
  - In Skripten, PowerShell-Dateien und VS-Code-Configs immer explizit `.\.venv\Scripts\python.exe` referenzieren.

## 2. Architektur- und Ressourcenregeln
- **Inference (`llama-server.exe`):** Läuft auf `127.0.0.1:8080/v1` mit Gemma 4 12B (`Q4_K_M` / `Q4_0`), `--jinja`, `--ctx-size 16384`, `--parallel 2`, `--flash-attn on`, `--cache-type-k q8_0 --cache-type-v q8_0`, `-ngl 99`.
- **RAG (`sqlite-vec` + SQLite FTS5):** Kein MongoDB und kein schwerer DB-Daemon. Hybrid Search über eine lokale SQLite-Datei unter `D:\Wintermute\rag\`.
- **Embeddings:** Standardmässig **ausschliesslich auf CPU** (damit Gemma 4 12B dauerhaft im 12-GB-VRAM bleibt und laufendes RAG-/Web-Ingesting nicht blockiert). Nur bei explizitem `--gpu-embed` wird `llama-server.exe` temporär gestoppt, Embeddings per isoliertem Subprozess auf der RTX 5070 gerechnet und `llama-server.exe` danach neu gestartet.
- **Kein doppelter Core-Code:** `cli.py`, `proxy_server.py` (`127.0.0.1:8081`) und `api_mcp_server.py` (Port `8082`) bauen auf demselben `wintermute`-Core auf.
- **Core-First & Parität (CLI + Web):** Neue Features immer zuerst in `wintermute/core.py` implementieren, über `api_mcp_server.py` exponieren und standardmässig sowohl in `cli.py` als auch im Web-Client (`web/`) verfügbar machen, sofern im Browser sinnvoll; CLI und Web bleiben reine Präsentations-Adapter.
- **Sicherheit:** Standard-Bind auf `127.0.0.1`; `api_mcp_server.py` zwingend mit Bearer-Token (`API_BEARER_TOKEN` aus `.env`) absichern und auf spätere Router-IP-Whitelist (Hetzner-IP) + TLS/VPN auslegen.

## 3. Code-Qualität & Git
- **Kein Platzhalter-Code:** Keine `TODO`-Stubs, `pass`-Lücken oder abgekürzten Auslassungen in ausgeliefertem Code.
- **Stil:** Python 3.12+, PEP 8, konsequente Type Hints, `pydantic-settings` für `.env` und `config.yaml`, DRY/SOLID, parametrisierte SQL-Queries, Pfadvalidierung gegen Path Traversal, sauberer `Ctrl+C`-Abbruch und klare Fehlerbehandlung.
- **Git-Hygiene:** Git-Repository sauber initialisieren; `.gitignore` muss `.env`, Tokens, `*.gguf`, `llama.cpp/`, `.venv/`, `rag/`, `logs/` und `data/` zuverlässig ausschliessen, damit das Repo später problemlos auf GitHub gepusht werden kann.
- **Auto-Commit & Push:** Nach abgeschlossenen und verifizierten Änderungen immer direkt sauber committen und auf `origin main` pushen (sofern keine explizite gegenteilige Anweisung vorliegt).
- **Antwortverhalten:** Direkt, technisch präzise, kompakt und ohne Floskeln; Änderungen nachvollziehbar begründen.
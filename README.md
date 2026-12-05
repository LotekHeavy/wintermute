# Wintermute — Lokaler KI-Coding-, Reasoning-, RAG- & MCP-Assistent

Lokaler Single-User-KI-Assistent für Windows 11 Pro (nativ unter PowerShell, RTX 5070 12 GB VRAM, Ryzen 7 7700).

## 1. Einrichtung (Windows 11 PowerShell)

```powershell
cd D:\Wintermute\app
.\setup_venv.ps1
```

Das Skript:
- legt fehlende Unterordner unter `D:\Wintermute` idempotent an,
- erstellt `D:\Wintermute\app\.venv` (Python 3.12 via `uv`),
- installiert alle Abhängigkeiten aus `requirements.txt`,
- erzeugt `D:\Wintermute\app\.env` inkl. zufälligem `API_BEARER_TOKEN`,
- initialisiert Git in `D:\Wintermute` (`git init`).

*(Hinweis: Für `web-login` / `/save-rag -b` einmalig `.\.venv\Scripts\playwright.exe install chromium` mit `PLAYWRIGHT_BROWSERS_PATH=D:\Wintermute\data\playwright_browsers` ausführen.)*

## 2. Schnellstart (1-Klick oder PowerShell)

- **1-Klick-Start:** Doppelklick auf `D:\Wintermute\Start_Wintermute.bat` startet `llama-server.exe` (`8080`), VS Code Proxy (`8081`), Remote-API/MCP (`8082`) und öffnet direkt `cli.py chat`.
- **Nur Chat-Fenster öffnen:** Doppelklick auf `D:\Wintermute\Chat_Wintermute.bat` öffnet das Chat-Terminal sofort wieder, wenn die Server bereits im Hintergrund laufen.
- **1-Klick-Stopp:** Doppelklick auf `D:\Wintermute\Stop_Wintermute.bat` stoppt alle Dienste sauber und gibt den VRAM frei.
- **Manuell per PowerShell:**
  ```powershell
  cd D:\Wintermute\app
  .\wintermute_stack.ps1 -Action start   # bzw. stop | status
  .\start_server.ps1 -Action start       # nur llama-server.exe
  ```

`llama-server.exe` nutzt automatisch das GGUF in `D:\Wintermute\models\` mit `--jinja --ctx-size 16384 --parallel 2 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -ngl 99`. Logs liegen unter `D:\Wintermute\logs\`.

## 3. Persönlicher System-Prompt (git-ignoriert)

- Standard-Prompt steht in `D:\Wintermute\app\config.yaml` (`llm.system_prompt`).
- Persönliche Daten/Präferenzen gehören in `D:\Wintermute\app\system_prompt.local.txt` — Vorlage: `D:\Wintermute\app\system_prompt.local.txt.example` einfach kopieren und anpassen. Die lokale Datei wird automatisch geladen und durch `.gitignore` (`*.local.txt`) von Git ausgeschlossen.

## 4. Lokales RAG indexieren (CPU vs. `--gpu-embed`)

Unterstützte Formate in `D:\Wintermute\docs\`: `.pdf`, `.docx`, `.html`, `.htm`, `.xml`, `.md`, `.txt`.

- **Standard (CPU — unterbricht `llama-server.exe` nicht):**
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest
  ```
- **Separater GPU-Modus (`--gpu-embed`):**
  Stoppt `llama-server.exe` vorab, berechnet Embeddings per isoliertem Subprozess auf der RTX 5070 und startet `llama-server.exe` danach automatisch neu:
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest --gpu-embed
  ```

## 5. Interaktive CLI (`cli.py chat`) & Browser-Login

- **Autonome Tools (`/tools`):** Read-Only-Tools (`get_system_metrics`, `get_weather`, `fetch_rss_feeds`, `search_local_rag`, `web_search`, `fetch_webpage`, `ingest_web_resources`, `python_calc`, `read_local_file`, `list_local_dir`, `call_external_mcp`) werden bei Bedarf automatisch genutzt (keine Shell-Ausführung).
- **Laufzeit-Kontext & RSS-Feeds:** Aktuelle lokale Uhrzeit/Datum/Zeitzone (CH) wird automatisch mitgegeben; RSS/Atom-Feeds über `/rss-add <name> <url>`, `/rss-list`, `/rss-delete`, `/rss` verwalten (oder `D:\Wintermute\app\examples\rss_feeds.example.json` nach `D:\Wintermute\data\rss_feeds.json` kopieren) und im Chat direkt abfragen.
- **Smart-Web (`/web [on|off|auto]`):** Standardmässig `auto` (0-ms-Heuristik).
- **Eingeloggte & SPA-Webseiten:**
  ```powershell
  .\.venv\Scripts\python.exe cli.py web-login https://meineseite.ch
  ```
  Danach im Chat: `/save-rag -b https://meineseite.ch/bereich` (nutzt das persistente Profil unter `D:\Wintermute\data\browser_profile\`).
- **Unterseiten-Crawl (Depth 1, ohne `robots.txt`) & RAG-Verwaltung:**
  `/save-rag --depth 1 <url>`, `/ingest-url [--ext .tar.gz] <url>` (bzw. `cli.py ingest-url <url> [--gpu-embed]` zum Herunterladen, Entpacken & Indexieren beliebiger Dokumente/Archive), `/rag-list [tag]`, `/rag-tags`, `/rag-tag <id...> +<tag...>`, `/rag-retag`, `/rag-delete <id... | --tag <tag> | all>`, `/rag-refresh [-b] [id...]` (manueller Abruf per SHA-256-Diff).
- **Relevanz-Filter & Optionales CPU-Reranking:** `rag.min_rrf_score` in `config.yaml` filtert schwache Treffer; optional `rag.rerank_enabled: true` (`BAAI/bge-reranker-v2-m3-int8` auf CPU).
- **Chat-Verwaltung:** `/new`, `/chats` (`/list`), `/load <nr|id>`, `/save [titel]`, `/delete <nr...|all>`, Auto-Save beim `/exit`.
- **Hintergrund-Job (max. 1 aktiv):** `/bg <prompt>` (speichert Ergebnis unter `/chats`), `/bg-ingest <url>` (CPU-Ingest im Hintergrund), `/jobs`, `/job-cancel`.
- **Steuerung:** `/think`, `/fast`, `/auto`, `/temp <0.0-2.0|auto>`, `/show-think`, `/rag`, `/file <pfad>`, `/copy [code]`, `/stats`, `/mcp`, `/mcp-call`, `/help`.

## 6. VS Code Proxy (`8081`) & Remote API/MCP (`8082`)

```powershell
.\.venv\Scripts\python.exe proxy_server.py
.\.venv\Scripts\python.exe api_mcp_server.py
```

- **VS Code (Continue / Cline):** `http://127.0.0.1:8081/v1` mit `wintermute-auto`, `wintermute-fast`, `wintermute-think` (Beispiele unter `D:\Wintermute\app\examples\`).
- **Remote API & MCP (`8082`):** Bearer-geschützt (`API_BEARER_TOKEN` in `.env`). Für den Zugriff vom Hetzner-Server **niemals** unverschlüsseltes HTTP direkt freigeben — nur per **WireGuard / Tailscale VPN** oder **TLS-Reverse-Proxy mit strikter Hetzner-IP-Whitelist**.

## 7. GitHub-Anbindung

```powershell
cd D:\Wintermute
git status
git add .
git commit -m "Update Wintermute"
git push origin main
```

`.gitignore` schliesst `.env`, `*.local.txt`, Tokens, `*.gguf`, `/llama.cpp/`, `/models/`, `.venv/`, `/rag/`, `/data/`, `/docs/` und `/logs/` strikt aus.

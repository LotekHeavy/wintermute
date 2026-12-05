# Wintermute — Lokaler KI-Coding-, Reasoning-, RAG- & MCP-Assistent

Lokaler Single-User-KI-Assistent für Windows 11 Pro (nativ unter PowerShell, RTX 5070 12 GB VRAM, Ryzen 7 7700).

## 1. Voraussetzungen & Erstinstallation (Windows 11 PowerShell)

**Voraussetzungen:**
- Windows 11 Pro (nativ unter PowerShell, kein WSL2 nötig)
- Python 3.12+ (empfohlen via `uv` für schnelle, vorkompilierte Wheels)
- NVIDIA-GPU mit aktuellem Treiber (Referenz-Setup: RTX 5070 mit 12 GB VRAM; bei weniger VRAM `LLAMA_CTX_SIZE` / `LLAMA_NGL` in `app/.env` reduzieren)

### Schritt A — Repository klonen & Python-Umgebung einrichten

```powershell
git clone https://github.com/LotekHeavy/wintermute.git D:\Wintermute
cd D:\Wintermute\app
.\setup_venv.ps1
```

*(Falls du ein anderes Laufwerk/Verzeichnis wählst, passe nach dem Setup `WINTERMUTE_ROOT` und die Pfade in `app\.env` an.)*

Das Skript:
- legt fehlende Unterordner unter `D:\Wintermute` idempotent an,
- erstellt `D:\Wintermute\app\.venv` (Python 3.12 via `uv`),
- installiert alle Abhängigkeiten aus `requirements.txt`,
- erzeugt `D:\Wintermute\app\.env` inkl. zufälligem `API_BEARER_TOKEN`,
- initialisiert Git in `D:\Wintermute` (`git init`).

*(Hinweis: Für `web-login` / `/save-rag -b` einmalig `.\.venv\Scripts\playwright.exe install chromium` mit `PLAYWRIGHT_BROWSERS_PATH=D:\Wintermute\data\playwright_browsers` ausführen.)*

### Schritt B — `llama.cpp` (Inference-Server) installieren

1. Lade das aktuelle **Windows CUDA-Release** (`llama-...-bin-win-cuda-...-x64.zip` sowie das zugehörige `cudart-llama-bin-win-cuda-...-x64.zip`) von `https://github.com/ggml-org/llama.cpp/releases` herunter.
2. Entpacke beide Archive zusammen nach `D:\Wintermute\llama.cpp\`, sodass `D:\Wintermute\llama.cpp\llama-server.exe` direkt dort liegt (oder setze `LLAMA_SERVER_PATH` in `app\.env`).

### Schritt C — LLM-Modell (`.gguf`) herunterladen

1. Lade ein passendes GGUF-Modell von Hugging Face herunter — empfohlen für 12 GB VRAM: **Gemma 4 12B** (`Q4_K_M` oder `Q4_0`, z. B. `gemma-4-12b-it-qat-q4_0.gguf`).
2. Lege die `.gguf`-Datei in `D:\Wintermute\models\` ab. `start_server.ps1` erkennt das Modell dort automatisch (alternativ explizit über `LLAMA_MODEL_PATH` in `app\.env` angeben).

### Schritt D — RAG-Embedding-Modell & optionaler Reranker (automatisch)

Für das lokale Hybrid-RAG ist **kein manueller Modell-Download** nötig:
- **Embedding-Modell (`fastembed`):** Beim ersten `cli.py ingest` oder ersten RAG-Zugriff lädt `fastembed` das Modell `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (ONNX, 384 Dimensionen) automatisch nach `D:\Wintermute\rag\.cache\` herunter und läuft standardmässig auf der **CPU** (damit das LLM dauerhaft im 12-GB-VRAM bleibt).
- **Optionaler Reranker:** Wenn in `app\config.yaml` `rag.rerank_enabled: true` aktiviert wird, lädt `fastembed` beim ersten Einsatz automatisch `BAAI/bge-reranker-v2-m3-int8` ebenfalls auf die CPU.
- **Modellwechsel:** Falls du in `app\config.yaml` ein anderes `rag.embedding_model` einträgst, muss `rag.embedding_dim` zur Vektor-Dimension des neuen Modells passen (bei bestehender DB danach neu indexieren).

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

## 4. Lokales RAG, Auto-Tagging & Ingest (CPU vs. `--gpu-embed`)

Unterstützte Formate in `D:\Wintermute\docs\` (konfigurierbar über `rag.allowed_extensions` in `app\config.yaml`): `.pdf`, `.docx`, `.html`, `.htm`, `.xml`, `.md`, `.txt` sowie Code-/Config-Dateien (`.py`, `.ps1`, `.sh`, `.php`, `.js`, `.ts`, `.css`, `.sql`, `.yaml`, `.yml`, `.json`, `.gd`, `.c`, `.h`, `.cpp`, `.rs`, `.go`).

- **Standard (CPU — unterbricht `llama-server.exe` nicht):**
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest
  ```
- **Separater GPU-Modus (`--gpu-embed`):**
  Stoppt `llama-server.exe` vorab, berechnet Embeddings per isoliertem Subprozess auf der RTX 5070 und startet `llama-server.exe` danach automatisch neu:
  ```powershell
  .\.venv\Scripts\python.exe cli.py ingest --gpu-embed
  ```
- **Web-, Archiv- & GitHub-Repo-Ingest:**
  `/ingest-url [--ext .tar.gz] <url>` (bzw. `cli.py ingest-url <url> [--gpu-embed]`) lädt Dokumente, `.zip`/`.tar.gz`/`.tgz`-Archive oder komplette GitHub-Repositories herunter, entpackt sie mit Path-Traversal-Schutz und indexiert sie direkt ins lokale RAG.
- **0-ms-Auto-Tagging & manuelle Tags:**
  Beim Ingest werden automatisch Tags aus Ordnernamen, Dateiendungen, Domains/RSS-Quellen und `rag.tag_rules` (`app\config.yaml`) abgeleitet. Verwaltung im Chat über `/rag-tags`, `/rag-list [tag]`, `/rag-tag <id...> +<tag...>`, `/rag-retag` (Backfill ohne Re-Embedding) und `/rag-delete --tag <tag>`.

## 5. Interaktive CLI (`cli.py chat`) & Browser-Login

- **Autonome Tools (`/tools`):** Read-Only-Tools (`get_system_metrics`, `get_weather`, `fetch_rss_feeds`, `search_local_rag`, `web_search`, `fetch_webpage`, `ingest_web_resources`, `python_calc`, `call_external_mcp`) werden bei Bedarf automatisch genutzt (keine Shell-Ausführung). Für Dateien/Ordner in der isolierten Sandbox `D:\Wintermute\workspace\` stehen `list_local_dir`, `read_local_file`, `write_sandbox_file`, `edit_sandbox_file`, `mkdir_sandbox_dir`, `rename_sandbox_path` und `delete_sandbox_path` zur Verfügung (`agent.allow_local_fs_tools: true` in `app/config.yaml`, zum Deaktivieren auf `false` setzen; Zugriffe ausserhalb von `workspace/`, Symlinks/Junctions, Laufwerksbuchstaben und ADS werden strikt geblockt).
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
- **Hintergrund-Job (max. 1 aktiv):** `/bg <prompt>` (speichert Ergebnis unter `/chats`), `/bg-ingest <url>` (CPU-Ingest im Hintergrund), `/jobs`, `/job-open [id]`, `/job-cancel`.
- **Steuerung:** `/think`, `/fast`, `/auto`, `/temp <0.0-2.0|auto>`, `/show-think`, `/rag`, `/file <pfad>`, `/copy [code]`, `/stats`, `/mcp`, `/mcp-call`, `/help`.

### Modulare Skills (`/skills`, `/skill`)

- **Eingebaute Skills (`D:\Wintermute\app\skills\`):** `code_review`, `security_audit`, `powershell_win11`, `technical_writer`.
- **Eigene lokale Skills (`D:\Wintermute\data\skills\`):** Git-ignoriert; eigene `.md`-Dateien überschreiben gleichnamige Builtins automatisch.
- **Nutzung:**
  - `/skills` (oder `cli.py skills`) — alle Skills inkl. Status (`ON`/`OFF`) und geschätzter Tokens anzeigen
  - `/skill <name> <prompt>` — **One-Shot**: Skill nur für diesen einen Turn laden
  - `/skill on <name>` / `/skill off <name|all>` — optional dauerhaft aktivieren/deaktivieren (Status in `D:\Wintermute\data\skills_state.json`)
  - `/skill show <name>` / `/skill reload` — Inhalt prüfen bzw. Dateien live neu laden

Beispiel für einen eigenen Skill (`D:\Wintermute\data\skills\mein_skill.md`):

```markdown
---
name: mein_skill
description: Kurze Beschreibung für /skills
---
Konkrete Anweisungen und Prüfregeln für das Modell...
```

## 6. VS Code Proxy (`8081`) & Remote API/MCP (`8082`)

```powershell
.\.venv\Scripts\python.exe proxy_server.py
.\.venv\Scripts\python.exe api_mcp_server.py
```

- **VS Code (Continue / Cline):** `http://127.0.0.1:8081/v1` mit `wintermute-auto`, `wintermute-fast`, `wintermute-think` (Beispiele unter `D:\Wintermute\app\examples\`).
- **Remote API & MCP (`8082`):** Bearer-geschützt (`API_BEARER_TOKEN` in `.env`). Für den Zugriff vom Hetzner-Server **niemals** unverschlüsseltes HTTP direkt freigeben — nur per **WireGuard / Tailscale VPN** oder **TLS-Reverse-Proxy mit strikter Hetzner-IP-Whitelist**.

## 7. Konfigurations- & Beispiel-Dateien

| Datei / Vorlage | Zweck | Ziel / Hinweis |
|---|---|---|
| `app/.env.example` | Pfade, Ports, `API_BEARER_TOKEN` | Wird durch `setup_venv.ps1` nach `app/.env` kopiert (git-ignoriert) |
| `app/system_prompt.local.txt.example` | Persönlicher System-Prompt-Override | Nach `app/system_prompt.local.txt` kopieren (git-ignoriert) |
| `app/config.yaml` | Modell-Routing, RAG, `tag_rules`, Sandbox, MCP | Versioniert im Repo |
| `app/examples/rss_feeds.example.json` | Beispiel-RSS-Feeds | Nach `data/rss_feeds.json` kopieren oder per `/rss-add` |
| `app/examples/mcp_servers.example.yaml` | Externe MCP-Server-Vorlage | In `app/config.yaml` unter `mcp_servers:` übernehmen |
| `app/examples/continue_config.yaml` | Continue-IDE-Konfiguration | Proxy-Anbindung an `127.0.0.1:8081/v1` |
| `app/examples/api_examples.ps1` | PowerShell-Beispiele | Aufrufe gegen Remote-API/MCP (`8082`) |

## 8. Tests ausführen

```powershell
cd D:\Wintermute\app
.\.venv\Scripts\python.exe -m pytest tests -v
```

## 9. GitHub-Anbindung

```powershell
cd D:\Wintermute
git status
git add .
git commit -m "Update Wintermute"
git push origin main
```

`.gitignore` schliesst `.env`, `*.local.txt`, Tokens, `*.gguf`, `/llama.cpp/`, `/models/`, `.venv/`, `/rag/`, `/data/`, `/docs/`, `/workspace/` und `/logs/` strikt aus.

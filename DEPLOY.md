# Wintermute Web-Chat – Deployment-Anleitung (`wintermute.heavy.ch`)

Diese Anleitung beschreibt die Einrichtung mit **Reverse SSH-Tunnel** (kein offener Port im Heim-Router nötig) auf deinem **Windows-11-Heim-PC** und auf dem **Hetzner-Server (`neuromancer.heavy.ch`)**.

---

## 1. Heim-PC (Windows 11) vorbereiten

1. **Port-Forwarding im Router entfernen:**
   - Die `wintermute`-Regel (Port `8082`) im Router wieder löschen – dank Reverse SSH-Tunnel bleibt dein Heimnetz komplett geschlossen.
2. **Starkes Bearer-Token erzeugen** (PowerShell):
   ```powershell
   D:\Wintermute\app\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
3. **Passwortlosen SSH-Key-Login zu Hetzner prüfen:**
   - Teste in PowerShell, ob der Tunnel-Login ohne Passwortabfrage funktioniert:
     ```powershell
     ssh -o BatchMode=yes marcel@neuromancer.heavy.ch "echo OK"
     ```
   - Falls ein separater Key genutzt wird, den Pfad bei `SSH_TUNNEL_KEY_PATH` eintragen.
4. **`D:\Wintermute\app\.env` anpassen:**
   ```env
   API_HOST=127.0.0.1
   API_PORT=8082
   API_BEARER_TOKEN=<DEIN_LANGES_TOKEN>

   SSH_TUNNEL_ENABLED=true
   SSH_TUNNEL_HOST=neuromancer.heavy.ch
   SSH_TUNNEL_USER=marcel
   SSH_TUNNEL_PORT=22
   SSH_TUNNEL_KEY_PATH=
   SSH_TUNNEL_REMOTE_BIND=172.18.0.1
   SSH_TUNNEL_REMOTE_PORT=18082
   SSH_TUNNEL_LOCAL_PORT=8082
   ```
5. **Stack starten / stoppen:**
   - `Start_Wintermute.bat` startet `llama-server.exe`, `proxy_server.py`, `api_mcp_server.py` (lokal auf `127.0.0.1:8082`) **und** den Reverse SSH-Tunnel zu Hetzner.
   - `Stop_Wintermute.bat` beendet auch den SSH-Tunnel sauber, sodass der Port auf Hetzner sofort wieder verschwindet.

---

## 2. GitHub Repository & `deploy-web` Branch

1. Änderungen auf `main` nach GitHub pushen:
   ```powershell
   git -C D:\Wintermute push origin main
   ```
2. Die GitHub Action `.github/workflows/deploy-web.yml` läuft automatisch, führt `pytest web/tests` aus und erstellt/aktualisiert den schlanken Branch **`deploy-web`** (enthält ausschliesslich die Dateien aus `web/`).

---

## 3. Hetzner-Server (`neuromancer.heavy.ch`) – SSH-Tunnel & Docker-Setup

1. **Einmalige SSH- & UFW-Vorbereitung für den internen Tunnel (`172.18.0.1:18082`):**
   - In `/etc/ssh/sshd_config` mit `sudo vi /etc/ssh/sshd_config` sicherstellen, dass folgende Zeile gesetzt ist (damit der Tunnel nur auf `172.18.0.1` und nicht öffentlich bindet):
     ```text
     GatewayPorts clientspecified
     ```
   - SSH-Daemon neu laden:
     ```bash
     sudo systemctl reload ssh
     ```
   - Docker-Containern im `core-net` (`172.18.0.0/16`) den Zugriff auf das Host-Gateway `172.18.0.1:18082` in UFW erlauben:
     ```bash
     sudo ufw allow from 172.18.0.0/16 to 172.18.0.1 port 18082 proto tcp
     ```
2. **Verzeichnis anlegen und `deploy-web` klonen:**
   ```bash
   sudo mkdir -p /opt/docker/wintermute
   sudo chown "$USER":"$USER" /opt/docker/wintermute
   cd /opt/docker/wintermute
   git clone -b deploy-web --single-branch https://github.com/LotekHeavy/wintermute.git .
   ```
3. **Passwort-Hash und Session-Secret generieren:**
   ```bash
   docker run --rm -it python:3.12-slim sh -c "pip install -q bcrypt && python -c 'import getpass, secrets, bcrypt; p=getpass.getpass(\"Passwort: \"); print(\"WEB_AUTH_PASSWORD_HASH=\" + bcrypt.hashpw(p.encode(), bcrypt.gensalt(12)).decode()); print(\"WEB_SESSION_SECRET=\" + secrets.token_urlsafe(48))'"
   ```
4. **`.env` anlegen und mit `vi` ausfüllen:**
   ```bash
   cp .env.example .env
   chmod 600 .env
   vi .env
   ```
   Wichtigste Werte in `.env`:
   - `WINTERMUTE_API_URL=http://172.18.0.1:18082`
   - `WINTERMUTE_API_TOKEN=<IDENTISCHES_API_BEARER_TOKEN_WIE_ZUHAUSE>`
   - `WINTERMUTE_API_CA_CERT=`
   - `WEB_AUTH_USERNAME=marcel`
   - `WEB_AUTH_PASSWORD_HASH=...`
   - `WEB_SESSION_SECRET=...`
   - `WEB_COOKIE_SECURE=true`
   - `WEB_ALLOWED_ORIGINS=https://wintermute.heavy.ch`
5. **Container bauen und starten (Port `127.0.0.1:8091` im `core-net`):**
   ```bash
   mkdir -p /opt/docker/wintermute/data
   sudo chown 1000:1000 /opt/docker/wintermute/data
   docker compose up -d --build
   docker compose ps
   ```

---

## 4. Cloudflare DNS & Apache2 Reverse Proxy (`wintermute.heavy.ch`)

1. **Cloudflare DNS:**
   - `A`-Record `wintermute` → `46.4.78.183`
   - `AAAA`-Record `wintermute` → `2a01:4f8:140:54e3::2`
2. **Apache2 VHost einrichten:**
   ```bash
   sudo cp /opt/docker/wintermute/deploy/apache2-wintermute.heavy.ch.conf /etc/apache2/sites-available/503-wintermute.conf
   sudo a2ensite 503-wintermute.conf
   sudo a2enmod proxy proxy_http headers rewrite ssl
   sudo apache2ctl configtest
   sudo systemctl reload apache2
   ```
3. **Let's Encrypt Zertifikat via Certbot:**
   ```bash
   sudo certbot --apache -d wintermute.heavy.ch
   sudo apache2ctl configtest
   sudo systemctl reload apache2
   ```

---

## 5. Spätere Updates auf Hetzner

Nach jedem Push nach `main` auf Windows aktualisiert GitHub Actions automatisch `deploy-web`. Auf Hetzner genügt dann:

```bash
cd /opt/docker/wintermute
git pull
docker compose up -d --build
```

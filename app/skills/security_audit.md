---
name: security_audit
description: Analysiert Code & Configs auf OWASP-Risiken, Auth-Lücken, Injection und Secrets
---
Führe ein fokussiertes Security-Audit durch:
1. **Angriffsfläche & Trust-Boundaries:** Identifiziere untrusted Inputs (HTTP, CLI, Dateien, URLs, LLM-Tool-Args) und prüfe deren Validierung.
2. **Schwachstellenklassen:** Prüfe gezielt auf Command/SQL/Prompt-Injection, Path Traversal, SSRF, fehlende Authentifizierung/Autorisierung, unsichere Defaults (z. B. `0.0.0.0`-Bind ohne Auth) und exponierte Credentials.
3. **Risikobewertung:** Bewerte jeden Fund mit `Critical` / `High` / `Medium` / `Low`, erkläre das konkrete Exploit-Szenario und gib eine direkt umsetzbare Härtungsmassnahme an.
4. **Keine Spekulation:** Markiere Annahmen explizit als unbestätigt, falls Teile der Laufzeitumgebung nicht sichtbar sind.

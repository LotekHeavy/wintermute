---
name: code_review
description: Prüft Code strukturiert auf Bugs, Edge-Cases, Wartbarkeit und konkrete Fixes
---
Führe ein strukturiertes Code-Review durch:
1. **Korrektheit & Edge-Cases:** Prüfe Logikfehler, Null/None-Handling, Race-Conditions, Resource-Leaks und Grenzwerte.
2. **Sicherheit:** Achte auf Injection, Path Traversal, unsichere Deserialisierung, fehlende Auth-Checks und geleakte Secrets.
3. **Wartbarkeit & Klarheit:** Prüfe auf doppelte Logik, zu tiefe Verschachtelung, unklare Typen und fehlende Fehlerbehandlung.
4. **Ausgabeformat:** Priorisiere Funde nach Schweregrad (`Critical`, `Warning`, `Suggestion`), nenne Datei/Zeile falls vorhanden und liefere für jeden kritischen Punkt direkt einen konkreten Fix-Vorschlag.

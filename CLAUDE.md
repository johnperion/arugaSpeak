# MediVault - Ambient Clinical Assistant

## Project Overview

Python-based medical AI application that transcribes doctor-patient consultations via voice and generates SOAP notes into EMR systems. Two versions: a GUI app and a CLI app.

## Architecture

```
src/py/
├── medivault_gui.py          # Main GUI application (CustomTkinter, dark theme)
├── clinical_dictation.py     # CLI version with EMR integration
└── clinical_dictation - Copy.py  # Older standalone version (no network)
```

**Stack:**
- Python 3.11
- CustomTkinter — GUI framework
- Faster Whisper (`base.en` / `small` model, int8, CPU) — speech-to-text
- PyAudio + NumPy — microphone capture and audio processing
- Requests — HTTP calls to backend services

**Threading model:** Two background threads — one for audio capture, one for Whisper transcription — communicating via a `queue.Queue`.

## Backend Integration

| Service | URL | Purpose |
|---------|-----|---------|
| Keycloak | `http://localhost:8080` | OAuth 2.0 authentication |
| Spring Boot | `http://localhost:8081` | SOAP note generation via AI |

Key endpoints:
- Token: `POST /realms/medivault-realm/protocol/openid-connect/token`
- SOAP: `POST /api/ai/generate-soap`

Demo credentials (development only): `dr_santos` / `secure_password`

## Dependencies

No `requirements.txt` exists. Install manually:

```bash
pip install customtkinter pyaudio numpy faster-whisper requests
```

A standalone Python 3.11.15 distribution is bundled at `../../apps/Python-3.11.15.tar.xz` for portable deployment.

## Key Notes

- **Language:** Whisper is configured for Filipino/Tagalog (`language="tl"`) in the CLI version; GUI uses English (`base.en` model).
- **Credentials are hardcoded** — do not commit real credentials; parameterize via env vars before any production use.
- **No tests, no CI/CD** — this is a local development workspace with no version control.
- The `clinical_dictation - Copy.py` is a backup/reference; prefer editing the non-copy versions.

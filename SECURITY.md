# Security Policy

## Supported Versions

Only the latest commit on the `main` branch is supported with security updates.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, contact the maintainer privately through GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability**) with:
- A clear description of the issue and potential impact.
- Steps to reproduce or a minimal proof of concept.
- Affected files or endpoints.

## Secret Management & Data Handling

- API credentials (such as `GROQ_API_KEY`) must be configured exclusively via environment variables or Streamlit Secrets (`.streamlit/secrets.toml`), never committed to Git.
- AskMyDoc processes uploaded PDFs in session memory and transmits selected document snippets, queries, and audio to third-party services (Groq, Google Translate, Google TTS, Google Speech Recognition) when those features are invoked. Users should not upload confidential, regulated, or sensitive documents.

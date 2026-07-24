# Security policy

## Reporting a vulnerability

Use GitHub's private vulnerability reporting feature for this repository.
Do not place credentials, exploit details, private account data, or personal
betting records in a public issue. If private reporting is unavailable, open
a minimal issue requesting a private contact channel without including the
sensitive details.

## Credential handling

- Prefer environment variables or a secret manager.
- Local credential files, private keys, configuration, ledgers, logs, caches,
  datasets, and trained models are excluded by `.gitignore`.
- Restrict private-key files to the current user (`chmod 600 <key-file>`).
- If a credential is ever committed or shared, revoke or rotate it first;
  deleting the file or rewriting Git history is not sufficient on its own.

## Deployment

Publishing the repository is not the same as safely hosting the Streamlit app.
Before exposing the app to untrusted users:

- put it behind authentication where practical;
- terminate TLS at a maintained reverse proxy or managed platform;
- set CPU, memory, request-size, and request-rate limits;
- use a read-only filesystem except for explicit state directories;
- inject secrets at runtime rather than baking them into an image; and
- keep outbound network access restricted to the providers the app needs.

User-supplied match URLs are restricted to HTTPS Kalshi and TennisTonic
hosts, and the scraper repeats the TennisTonic allowlist at the HTTP boundary.

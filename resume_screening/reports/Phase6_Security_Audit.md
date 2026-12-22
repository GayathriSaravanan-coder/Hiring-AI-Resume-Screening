# Phase 6 Security and Privacy Audit

## Summary

The application is suitable for a private/local demonstration or a public demo
when SQLite persistence is disabled. It is not ready for authenticated
multi-user recruitment operations without adding an identity and authorization
layer and a protected per-user data store.

## Findings addressed

| Severity | Area | Finding and fix |
|---|---|---|
| High | Shared SQLite history | A public deployment could expose screening history because no authentication or per-user authorization existed. `HIRING_AI_DISABLE_PERSISTENCE=true` now disables save, update, and history operations. The Streamlit secret with the same name is also honored by the app. |
| Medium | CSV export | Resume filenames and candidate labels could contain spreadsheet formula prefixes. `export_results()` now prefixes untrusted text cells beginning with `=`, `+`, `-`, `@`, or leading formula/control characters with an apostrophe. |

## Security controls verified

- PDF, DOCX, and ZIP inputs use file-size and decompression limits.
- Unsafe ZIP paths, symlinks, encryption, nested archives, and corrupted
  archives are rejected.
- Empty and short resume text is excluded.
- Duplicate extracted text is processed once.
- Blind mode removes direct identifiers from the in-session ranking and export.
- The HTML stylesheet is static; user-controlled values are not interpolated
  into `unsafe_allow_html` content.
- Candidate exports omit raw resume text and internal IDs.
- Source, test, and report files contain no credential-shaped secrets detected
  by the repository scan.
- The original SQLite database and bundled TF-IDF model were checksum-verified
  and not modified.

## Privacy and deployment limitations

- Blind mode is de-identification support, not guaranteed anonymization.
- Indirect identifiers may remain in resume text or filenames.
- The app is local-first and has no authentication or tenant isolation.
- The SQLite database can contain candidate names, contact details, job
  descriptions, and scores.
- Streamlit Community Cloud storage is ephemeral and must not be treated as a
  durable or protected candidate database.
- Public deployments should keep `HIRING_AI_DISABLE_PERSISTENCE` enabled.
- Recruiters remain responsible for data-retention, consent, access-control,
  and employment-law obligations.

## Phase 7 deployment prerequisite

Before public deployment, the deployer must configure the persistence kill
switch and verify that the app has the intended privacy copy in the running
environment. Authentication and a protected database are additional work for
production recruitment use, not changes introduced in Phase 6.

## Streamlit Community Cloud checklist

- [ ] Set `HIRING_AI_DISABLE_PERSISTENCE = "true"` in Streamlit secrets.
- [ ] Deploy only the clean source package, excluding `.venv`, database, resume
  data, notebook checkpoints, and cache files.
- [ ] Confirm the dashboard displays that local persistence is disabled.
- [ ] Confirm blind mode hides direct identifiers in rankings and exports.
- [ ] Test PDF, DOCX, ZIP, invalid, empty, duplicate, and corrupted uploads.
- [ ] Confirm no real candidate data is in source control or app logs.
- [ ] Confirm the pinned Python and package versions match
  `requirements.txt`.
- [ ] State in the deployed UI that scores are decision support, not hiring
  decisions or validated predictions.
- [ ] Add authentication and protected storage before production multi-user use.

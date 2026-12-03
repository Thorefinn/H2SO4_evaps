# Repository Instructions (`H2SO4_evaps`)

## Documentation Synchronization Rule (`acid_vle/README.md` -> `acid_vle/README.pdf`)
- **Mandatory PDF Regeneration**: Whenever `acid_vle/README.md` is created, edited, or updated for any reason, you **must** immediately regenerate `acid_vle/README.pdf` afterward so the PDF stays strictly synchronized with the Markdown source:
  ```bash
  python3 acid_vle/build_readme_pdf.py
  ```
- Verify that `acid_vle/README.pdf` is updated without errors before finishing the task.

# Experiment explainer

This directory contains the versioned frontend and compressed data snapshot for the
paper-direction replication explainer. Serve it over HTTP rather than opening `index.html`
directly so the browser can fetch and decompress the JSON payloads:

```bash
python3 -m http.server 4173 --directory artifacts/explainer-site
```

Rebuild the model summaries after a measurement run with:

```bash
uv run python scripts/export_paper_activation_site.py
```

The exporter writes both uncompressed `.json` working files and deterministic `.json.gz`
payloads. Git retains the compressed payloads; raw vectors and uncompressed generated JSON remain
ignored because they are large, regenerable experiment artifacts.

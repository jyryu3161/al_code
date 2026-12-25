# Contributing

Use a separate branch for changes. State the scientific question, the behavior you expect to change and any effect on selection order or reproducibility. Use synthetic structures and observations in public bug reports. Keep commercial data, unpublished coordinates, identifiers from private runs, model weights, credentials and machine-specific logs out of commits.

## Validate locally

```bash
./install.sh --profile cpu
source .venv/bin/activate
./scripts/ci.sh
```

This is the local CPU job used by [GitHub Actions](.github/workflows/ci.yml). It checks formatting, shell syntax, examples, the synthetic end-to-end workflow, audit failures, restart behavior, and training tests. The two `live` tests require external programs and are opt-in. Follow the [artificial site example](docs/installation.md#test-the-actual-executables) for full engine coverage without research inputs.

After editing the Python source, rerun `install.sh` to refresh the local package. For a rapid iteration, use `PYTHONPATH=src python -m pytest -q tests/test_protocol.py`. For the archived analysis use a separate output directory for each replay.

## Maintain the scientific contract

- Preserve row identity before sampling, keep failed requests in denominators and remove every attempted structure from future pools.
- Fit preprocessing statistics on the fit subset. Record validation rows, member seeds, model settings, selected epoch and selection history. Do not pass future scores to the selection function.
- Test ties, degenerate distributions, input corruption and interruption near the changed stage. Include a short reproducible example for new behavior.
- Keep the two-target config and data hashes immutable for this release. Use new versions and a migration note when changing an input, model, ranking rule, data format or archived result.
- Explain any new upstream dependency, license and installation requirements. Use the active locks in `constraints/`. Historical constraints are retained solely for provenance.

Regenerate the schema after changing the protocol model.

```bash
PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path
from aldock.study.protocol import Protocol

Path("configs/screen.schema.json").write_text(
    json.dumps(Protocol.model_json_schema(), indent=2) + "\n"
)
PY
```

Report a successful check only for the executed scope. Distinguish ledger replay, checkpoint inference, synthetic testing, independent redocking and experimental validation.

# Scripts

Helper scripts that are not part of the package. Each one is a thin wrapper
around the CLI, kept here so that the exact commands used to produce the
reports are reviewable.

| script | purpose |
| --- | --- |
| `run_reference_pipeline.sh` | regenerate `reports/eval.md` with the reference Qwen configuration |
| `smoke_api.sh` | start the service on the hash backend and exercise every endpoint |

Both scripts assume the virtual environment described in the README
(`.venv/bin/...`) and must be run from the repository root.

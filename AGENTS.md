# ovos-translate-plugin-nllb

An OpenVoiceOS translation plugin. `NLLB200Translator` runs NLLB-200 models with CTranslate2.

## Map

| Path | Content |
|---|---|
| `ovos_translate_plugin_nllb/__init__.py` | The class, the model names, `LANG_MAP`, the downloads, `translate()` |
| `ovos_translate_plugin_nllb/version.py` | The version block. The release workflows edit it |
| `pyproject.toml` | Dependencies and the entry point in `opm.lang.translate` |
| `test/unittests/test_model_download.py` | Download recovery, with mocks and no network |
| `test/unittests/test_lang_translate.py` | One sentence, translated with short tags and with regional tags. It downloads the default model |
| `docs/` | The documentation. `docs/check_examples.py` compares it with the source |

## Setup and test

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test/unittests/test_model_download.py   # no network
.venv/bin/pytest test/                                    # build-tests.yml, downloads the model
uvx ruff check .                                          # lint.yml
python3 docs/check_examples.py
```

## What CI runs

The workflows in this table call the reusable workflows of `OpenVoiceOS/gh-automations` at `dev`.

| Workflow file | Check |
|---|---|
| `build-tests.yml` | Builds the package, installs it with `test`, runs `pytest test/` |
| `coverage.yml` | Runs `pytest test/` with coverage of `ovos_translate_plugin_nllb` |
| `lint.yml` | `ruff check .` (a ruff finding does not fail the job) and `actionlint` on the workflow files (a finding fails the job) |
| `opm-check.yml` | The plugin manager finds the plugin |
| `license_check.yml` | Licences of the dependencies, with `sentencepiece` and `tqdm` excluded |
| `pip_audit.yml` | Known vulnerabilities in the dependencies |
| `repo-health.yml` | Required files and the version block |

`build-tests.yml` and `coverage.yml` run `test_lang_translate.py`, so they need the network.

## Rules

- Keep the `START_VERSION_BLOCK` and `END_VERSION_BLOCK` lines in `version.py`.
- An interrupted download must leave no file at the final path. `test_model_download.py` asserts this.
- A damaged model archive must be downloaded again. `test_model_download.py` asserts this.
- When you change `LANG_MAP`, a model name or a config default, update `docs/` and run `python3 docs/check_examples.py`.

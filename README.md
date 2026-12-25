[![codecov](https://codecov.io/github/OpenVoiceOS/ovos-translate-plugin-nllb/branch/dev/graph/badge.svg?token=TOViE9yLEg)](https://codecov.io/github/OpenVoiceOS/ovos-translate-plugin-nllb)

# OVOS No Language Left Behind Plugin (CTranslate2)

<!-- agent-hint
covers: what the plugin does, the install command, the mycroft.conf section, the config keys, one Python example
source: ovos_translate_plugin_nllb/__init__.py, pyproject.toml, test/unittests/test_lang_translate.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) plugin translates text between languages with the [NLLB-200](https://ai.facebook.com/research/no-language-left-behind/) models from Meta AI. [CTranslate2](https://github.com/OpenNMT/CTranslate2) runs the model on your computer, so your text does not go to a translation service.

The plugin does not detect the language of a text. The caller gives the source language and the target language.

Meta publishes the NLLB-200 weights under CC-BY-NC-4.0, which does not permit commercial use. The plugin code is Apache-2.0.

## Install

```bash
uv pip install --prerelease=allow ovos-translate-plugin-nllb
```

Use `--prerelease=allow` because the stable release 0.0.1 requires `ovos-plugin-manager` below 3.0.0. It also keeps a partial file after an interrupted model download.

Run the command in the environment that runs OpenVoiceOS. The first load downloads the model and the tokenizer, so it needs an internet connection.

## Configuration

Add this section to `~/.config/mycroft/mycroft.conf`, then restart OpenVoiceOS.

```json
{
  "language": {
    "translation_module": "ovos-translate-plugin-nllb",
    "ovos-translate-plugin-nllb": {
      "device": "cpu",
      "beam_size": 4
    }
  }
}
```

| Key | Default | Effect |
|---|---|---|
| `model` | `nllb-200_600M_int8` | A model name, or the path of a model directory. |
| `tokenizer` | `flores200_sacrebleu_tokenizer_spm` | The name of the SentencePiece tokenizer file. |
| `device` | `cpu` | The CTranslate2 device, for example `cpu`, `cuda` or `auto`. |
| `beam_size` | `4` | The beam size of the translation search. |

A component that creates its translator with the `ovos-plugin-manager` factory uses this section. The plugin translates only when a component calls it. To translate utterances and replies, add [ovos-bidirectional-translation-plugin](https://github.com/OpenVoiceOS/ovos-bidirectional-translation-plugin). It also needs a language detection plugin, which this package does not contain.

## Example

This script uses the default model.

```python
from ovos_translate_plugin_nllb import NLLB200Translator

tx = NLLB200Translator()
print(tx.translate("Hello World", target="es", source="en").lower())
```

```text
hola mundo
```

The test `test/unittests/test_lang_translate.py` asserts this result.

Read [Languages](docs/languages.md) before you select a language tag. For example, `zh` selects Traditional Chinese. [Issue 26](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/26) tracks this limit.

## Documentation

| Page | What you get there |
|---|---|
| [Models and settings](docs/models.md) | The model names, the files that the plugin downloads, and the GPU setup. |
| [Languages](docs/languages.md) | How a language tag selects an NLLB language, and the tags that the plugin rejects. |
| [Use from Python](docs/python.md) | The class, its methods, the return types and the errors. |
| [Translation plugins, OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/translation-plugins/) | The place of this plugin among the OpenVoiceOS translation and detection plugins. |

## Related projects

- [ovos-translate-server-plugin](https://github.com/OpenVoiceOS/ovos-translate-server-plugin): a translation plugin that calls a remote translate server.
- [ovos-translate-server](https://github.com/OpenVoiceOS/ovos-translate-server): a server that gives HTTP access to a translation plugin.
- [ovos-bidirectional-translation-plugin](https://github.com/OpenVoiceOS/ovos-bidirectional-translation-plugin): utterance and dialog transformers that call the configured translator.

## License

[Apache License 2.0](LICENSE) for the plugin code.

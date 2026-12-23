# Use from Python

<!-- agent-hint
covers: the NLLB200Translator class, translate(), return types, errors, loading from mycroft.conf
source: ovos_translate_plugin_nllb/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: index.md, languages.md
-->

This page shows how to call the translator from your own program.

## Create the translator

Give the settings as a dictionary. The keys are the keys of the [README table](../README.md#configuration).

```python
from ovos_translate_plugin_nllb import NLLB200Translator

tx = NLLB200Translator(config={"model": "nllb-200-3.3B-int8", "device": "cuda", "beam_size": 5})
for line in tx.translate(["Hola Mundo", "Buenos días"], target="en", source="es"):
    print(line)
```

The constructor downloads the files that are not on disk, then loads the model. It does not read `mycroft.conf`.

To use the settings in `mycroft.conf`, create the translator with the factory of `ovos-plugin-manager`:

```python
from ovos_plugin_manager.language import OVOSLangTranslationFactory

tx = OVOSLangTranslationFactory.create()
print(tx.translate("hello", target="pt-PT", source="en-US"))
```

## translate

`translate(text, target="", source="")` takes a string or a list of strings. The target comes before the source.

- Give both `target` and `source`. The plugin does not detect a language, and an empty tag raises `ValueError`.
- A tag that the map does not have also raises `ValueError`. See [Languages](languages.md).

A list with two or more items returns a list, in the same order. One string returns a string. A list with one item also returns a string.

The plugin removes the spaces at the start and the end of each item. It does not split a text into sentences.

## Languages of the translator

- `NLLB200Translator.available_languages` is the set of language tags. You can read it without a model.
- `supported_translations(source_lang)` returns the same set for each source language.

## Lists and dictionaries

The base class `LanguageTranslator` of `ovos-plugin-manager` adds two methods. `translate_list(data, lang_tgt, lang_src="en")` translates the strings of a list. `translate_dict(data, lang_tgt, lang_src="en")` translates the string values of a dictionary. The two methods change the object that you give and return it.

## Plugin entry point

The package registers `ovos-translate-plugin-nllb` in the group `opm.lang.translate`. The entry point is `ovos_translate_plugin_nllb:NLLB200Translator`.

---
[← Prev](languages.md) · [Home](index.md)

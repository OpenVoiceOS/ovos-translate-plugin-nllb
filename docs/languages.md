# Languages

<!-- agent-hint
covers: tag resolution, leader languages, script variants, rejected tags
source: ovos_translate_plugin_nllb/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: index.md, python.md
-->

This page says which NLLB language a tag selects. An NLLB code has a language and a script, for example `por_Latn`.

The map in the source, `LANG_MAP`, holds 202 NLLB codes and 197 language tags.

## How a tag selects a language

The plugin applies these rules in order, to the source tag and to the target tag:

1. An exact NLLB code, such as `zho_Hans`, selects that code.
2. A tag of the map, such as `pt`, selects its code.
3. The part before the first `-` can be a tag of the map. `pt-BR` selects the code of `pt`.

If no rule applies, the plugin raises `ValueError`. The match is case-sensitive: `pt-BR` works, but `PT` and `pt_BR` do not.

A region does not change the language. `pt-PT` and `pt-BR` select the same Portuguese.

## Leader languages

| Tag | NLLB code |
|---|---|
| `pt-PT` | `por_Latn` |
| `pt-BR` | `por_Latn` |
| `es-CO` | `spa_Latn` |
| `fr-FR` | `fra_Latn` |
| `it-IT` | `ita_Latn` |
| `de-DE` | `deu_Latn` |
| `nl-NL` | `nld_Latn` |
| `da-DK` | `dan_Latn` |
| `kab` | `kab_Latn` |
| `hi-IN` | `hin_Deva` |
| `bn-IN` | `ben_Beng` |
| `mwr` | not supported |

## All tags

Run this command in the environment that has the plugin. It prints each tag of the map.

```bash
python3 -c "from ovos_translate_plugin_nllb import NLLB200Translator as t; print(*sorted(t.available_languages))"
```

The source file [`__init__.py`](../ovos_translate_plugin_nllb/__init__.py) has the NLLB code of each tag. Each tag of the map can be a source and a target.

## Tags that select one script

Some languages have two NLLB codes. The short tag selects one of them.

| Tag | NLLB code | The other code |
|---|---|---|
| `zh` | `zho_Hant` | `zho_Hans` |
| `ace` | `ace_Latn` | `ace_Arab` |
| `bjn` | `bjn_Latn` | `bjn_Arab` |
| `knc` | `knc_Latn` | `knc_Arab` |
| `taq` | `taq_Tfng` | `taq_Latn` |

`zh-CN` and `zh-Hans` also select `zho_Hant`, which is Traditional Chinese. To get Simplified Chinese from Python, give the code `zho_Hans`. No setting changes the choice for a short tag. [Issue 26](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/26) tracks this limit.

## Tags that the plugin rejects

The map does not have these common tags. Give the NLLB code in their place. [Issue 27](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/27) tracks this limit.

| Tag | NLLB code to give |
|---|---|
| `fa` | `pes_Arab` |
| `ms` | `zsm_Latn` |
| `mn` | `khk_Cyrl` |
| `ne` | `npi_Deva` |
| `no` | `nob_Latn` |
| `sq` | `als_Latn` |
| `ps` | `pbt_Arab` |
| `om` | `gaz_Latn` |
| `mg` | `plt_Latn` |
| `fil` | `tgl_Latn` |

The map gives `als_Latn` the tag `gsw`, which is the tag of Swiss German. `als_Latn` is Tosk Albanian, so a `gsw` translation is Albanian. See [issue 28](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/28) for this limit and the rejected `sq` tag.

## Tags from a language detector

`ovos-lang-detector-fasttext-plugin` gives tags that this plugin rejects, such as `arb-Arab` and `swh-Latn`. [Issue 24](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/24) lists these tags.

---
[← Prev](models.md) · [Home](index.md) · [Next →](python.md)

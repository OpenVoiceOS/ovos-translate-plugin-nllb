# Models and settings

<!-- agent-hint
covers: model names, download files, local models, tokenizer, device, beam size, download errors
source: ovos_translate_plugin_nllb/__init__.py, test/unittests/test_model_download.py
generated: no
verify: python3 docs/check_examples.py
see: index.md, languages.md
-->

This page helps you to select a model and a device. It also says where the model files go.

## Model names

Set `model` to one of these names. The plugin downloads the archive on the first load.

| `model` | Archive |
|---|---|
| `nllb-200_600M_int8` (default) | `nllb-200_600M_int8_ct2.zip` |
| `nllb-200_1.2B_int8` | `nllb-200_1.2B_int8_ct2.zip` |
| `nllb-200-3.3B-int8` | `nllb-200_3.3B_int8_ct2.zip` |

The third name has a hyphen after `200`. All the archives come from this address:

```text
https://pretrained-nmt-models.s3.us-west-004.backblazeb2.com/CTranslate2/nllb/
```

## Names that do not load

The code lists two Hugging Face names, but a load with one of them stops with `UnboundLocalError`. [Issue 29](https://github.com/OpenVoiceOS/ovos-translate-plugin-nllb/issues/29) tracks this limit.

| `model` | Hugging Face repository in the code |
|---|---|
| `nllb-200-distilled-1.3B-ct2-int8` | `OpenNMT/nllb-200-distilled-1.3B-ct2-int8` |
| `nllb-200-3.3B-ct2-int8` | `OpenNMT/nllb-200-3.3B-ct2-int8` |

A Hugging Face repository ID or a URL raises `KeyError`.

## Your own model

The plugin also loads a CTranslate2 conversion of NLLB-200 from a directory. Set `model` to one of these:

- The path of the model directory. A relative path starts at the working directory of the process.
- The name of a directory that is inside the data folder.

The plugin gives the directory to CTranslate2 and does not check its contents.

## The data folder

The plugin keeps its files in `$XDG_DATA_HOME/ctranslate2`. Without `XDG_DATA_HOME`, the folder is `~/.local/share/ctranslate2`.

## Tokenizer

The plugin loads the SentencePiece file `<tokenizer>.model` from the data folder. It can download one tokenizer: `flores200_sacrebleu_tokenizer_spm`.

To use your own tokenizer, put the `.model` file in the data folder. Then set `tokenizer` to the file name without `.model`.

## Downloads

The plugin downloads only the files that the data folder does not have.

- A download goes to a `.part` file. The plugin renames the file when the download is complete.
- The plugin deletes a model archive that is not a valid ZIP file, then downloads it again.
- The plugin deletes the archive after it extracts the model.

The plugin does not check the tokenizer file after the download. If SentencePiece cannot load the file, delete it and load the plugin again.

## Device and beam size

`device` goes to `ctranslate2.Translator`. The default is `cpu`.

`beam_size` goes to each translation call. The default is `4`. A larger beam examines more candidates and takes more time.

## Run on a GPU

With the CTranslate2 package from PyPI, `cuda` needs an NVIDIA GPU and the CUDA libraries that CTranslate2 requires. The [CTranslate2 install page](https://opennmt.net/CTranslate2/installation.html) lists them. The [NVIDIA CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) shows how to install CUDA on Linux.

```json
{
  "language": {
    "translation_module": "ovos-translate-plugin-nllb",
    "ovos-translate-plugin-nllb": {
      "device": "cuda",
      "beam_size": 5
    }
  }
}
```

---
[Home](index.md) · [Next →](languages.md)

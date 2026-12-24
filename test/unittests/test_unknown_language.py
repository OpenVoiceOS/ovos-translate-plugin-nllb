"""A language that the model does not have, without a loaded model."""
import pytest

from ovos_translate_plugin_nllb import NLLB200Translator


@pytest.fixture
def translator():
    return NLLB200Translator.__new__(NLLB200Translator)


@pytest.mark.parametrize("source", [None, "", "xx", "xx-XX"])
def test_the_source(translator, source):
    with pytest.raises(ValueError, match="source language"):
        translator.translate("Hello World", target="es", source=source)


@pytest.mark.parametrize("target", [None, "", "xx", "xx-XX"])
def test_the_target(translator, target):
    with pytest.raises(ValueError, match="target language"):
        translator.translate("Hello World", target=target, source="en")

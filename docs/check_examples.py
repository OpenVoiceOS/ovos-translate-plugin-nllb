"""Compare the tables and examples of the documentation with the source files.

Standard library only. It reads the source as text and never imports the package.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["README.md", "docs/index.md", "docs/models.md", "docs/languages.md", "docs/python.md"]
NOT_RUN = {
    "python": "needs the installed package and a model download",
    "bash": "needs the network or the installed package",
}
LEADERS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
           "kab", "hi-IN", "bn-IN", "mwr"]

errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def rows(path, heading):
    """Body rows of the first table after a heading line, as lists of cells."""
    section = read(path).split(heading + "\n", 1)[1]
    table = []
    for line in section.splitlines():
        if line.startswith("|"):
            table.append([cell.strip().replace("`", "") for cell in line.strip("|").split("|")])
        elif table:
            break
    return table[2:]


source = read("ovos_translate_plugin_nllb/__init__.py")
tree = ast.parse(source)
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NLLB200Translator")


def class_value(name):
    return next(n.value for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == name)


lang_map = ast.literal_eval(class_value("LANG_MAP"))
hf_models = ast.literal_eval(class_value("HF_MODELS"))
base_url = ast.literal_eval(class_value("__base_url"))
urls_node = class_value("MODEL_URLS")
model_files = {ast.literal_eval(k): v.values[-1].value.lstrip("/")
               for k, v in zip(urls_node.keys, urls_node.values)}

defaults = {}
for node in ast.walk(cls):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get" and ast.unparse(node.func.value) == "self.config"):
        defaults[node.args[0].value] = str(node.args[1].value)

# config keys and defaults
table = {r[0]: r[1] for r in rows("README.md", "## Configuration")}
check(table == defaults, f"README config table {table} differs from source {defaults}")

# JSON blocks
project = tomllib.loads(read("pyproject.toml"))["project"]
entry_points = project["entry-points"]["opm.lang.translate"]
(plugin, target), = entry_points.items()
json_blocks = 0
for page in PAGES:
    for block in re.findall(r"^```json\n(.*?)^```", read(page), re.M | re.S):
        language = json.loads(block)["language"]
        json_blocks += 1
        check(language["translation_module"] == plugin, f"{page}: translation_module is not {plugin}")
        check(set(language.get(plugin, {})) <= set(defaults), f"{page}: unknown config key in JSON block")
python_page = read("docs/python.md")
for text in (f"`{plugin}`", f"`{target}`", "`opm.lang.translate`"):
    check(text in python_page, f"docs/python.md does not name {text}")

# install line
check(f"uv pip install --prerelease=allow {project['name']}\n" in read("README.md"), "README install line")

# models
models = {k: v for k, v in model_files.items() if not k.endswith("tokenizer_spm")}
documented = {r[0].replace(" (default)", ""): r[1] for r in rows("docs/models.md", "## Model names")}
check(documented == models, f"model table {documented} differs from source {models}")
marked = [r[0].replace(" (default)", "") for r in rows("docs/models.md", "## Model names") if "default" in r[0]]
check(marked == [defaults["model"]], f"default model mark {marked}")
documented = {r[0]: r[1] for r in rows("docs/models.md", "## Names that do not load")}
check(documented == hf_models, f"Hugging Face table {documented} differs from source {hf_models}")
check(not any("facebook" in repo for repo in hf_models.values()) and 'if "facebook" in' in source,
      "the Hugging Face load path changed: check docs/models.md")
check(base_url + "/" in read("docs/models.md"), "docs/models.md does not give the download address")
tokenizers = [k for k in model_files if k.endswith("tokenizer_spm")]
check(tokenizers == [defaults["tokenizer"]], f"tokenizers in source: {tokenizers}")

# languages
tags = {tag: code for code, tag in lang_map.items()}


def resolve(tag):
    if tag in lang_map:
        return tag
    return tags.get(tag) or tags.get(tag.split("-")[0])


leader_rows = rows("docs/languages.md", "## Leader languages")
check([r[0] for r in leader_rows] == LEADERS, "leader table order")
for tag, code in leader_rows:
    check(code == (resolve(tag) or "not supported"), f"leader table: {tag} gives {resolve(tag)}, not {code}")

script_rows = rows("docs/languages.md", "## Tags that select one script")
two_codes = {tag for tag in tags if list(lang_map.values()).count(tag) > 1}
check({r[0] for r in script_rows} == two_codes, f"script table must list {sorted(two_codes)}")
for tag, code, other in script_rows:
    check(resolve(tag) == code, f"script table: {tag} gives {resolve(tag)}, not {code}")
    check(lang_map.get(other) == tag and other != code, f"script table: {other} is not the other code of {tag}")
for tag in ("zh-CN", "zh-Hans"):
    check(resolve(tag) == "zho_Hant", f"{tag} gives {resolve(tag)}")

rejected_rows = rows("docs/languages.md", "## Tags that the plugin rejects")
for tag, code in rejected_rows:
    check(resolve(tag) is None, f"rejected table: {tag} resolves to {resolve(tag)}")
    check(code in lang_map, f"rejected table: {code} is not an NLLB code")
check(resolve("gsw") == "als_Latn", "gsw no longer selects als_Latn: check docs/languages.md")
for tag in ("arb-Arab", "swh-Latn"):
    check(resolve(tag) is None, f"detector tag {tag} resolves: check docs/languages.md")

count = f"{len(lang_map)} NLLB codes and {len(tags)} language tags"
check(count in read("docs/languages.md"), f"docs/languages.md must say: {count}")
check(f"between {len(tags)} language tags" in read("docs/index.md"), f"docs/index.md must say {len(tags)}")

# README example and its output come from the test
test = read("test/unittests/test_lang_translate.py")
readme = read("README.md")
call = 'translate("Hello World", target="es", source="en")'
output = re.search(r"^```text\n(.*?)\n```", readme, re.M | re.S).group(1)
check(call in readme, "README example call")
check('translate("Hello World", "es", "en")' in test and f'assertEqual(translated.lower(), "{output}")' in test,
      f"the test does not assert the README output {output!r}")

# Python blocks parse, and their imports of this package exist
python_blocks = 0
for page in PAGES:
    for block in re.findall(r"^```python\n(.*?)^```", read(page), re.M | re.S):
        python_blocks += 1
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module == "ovos_translate_plugin_nllb":
                check([a.name for a in node.names] == [cls.name], f"{page}: unknown import")
            if isinstance(node, ast.keyword) and node.arg == "config":
                check(set(ast.literal_eval(node.value)) <= set(defaults), f"{page}: unknown config key")

translate = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "translate")
signature = "translate({})".format(", ".join(
    [a.arg for a in translate.args.args[1:2]]
    + [f'{a.arg}="{d.value}"' for a, d in zip(translate.args.args[2:], translate.args.defaults)]))
check(f"`{signature}`" in python_page, f"docs/python.md must give the signature {signature}")

print(f"config keys: {len(defaults)}, models: {len(models)}, Hugging Face names: {len(hf_models)}, "
      f"NLLB codes: {len(lang_map)}, tags: {len(tags)}, leader rows: {len(leader_rows)}, "
      f"script rows: {len(script_rows)}, rejected rows: {len(rejected_rows)}, "
      f"JSON blocks: {json_blocks}, Python blocks parsed: {python_blocks}")
for kind, reason in NOT_RUN.items():
    print(f"not run: {kind} blocks ({reason})")
for message in errors:
    print("FAIL:", message)
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)

"""Verify the archive metadata and run the published examples after installation."""

import doctest
from email.parser import Parser
from pathlib import Path
import re
import sys
import tarfile
import tomllib
import zipfile

from packaging.requirements import Requirement

import blackboxpeeker
from blackboxpeeker import _api, _result

root = Path(__file__).resolve().parents[1]
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
archive = Path(sys.argv[1])
version = sys.argv[2]
assert Path(blackboxpeeker.__file__).is_relative_to(sys.prefix)
assert blackboxpeeker.__version__ == project["version"] == version
if archive.suffix == ".whl":
    with zipfile.ZipFile(archive) as wheel:
        raw = wheel.read(f"blackboxpeeker-{version}.dist-info/METADATA")
else:
    with tarfile.open(archive) as source:
        raw = source.extractfile(f"blackboxpeeker-{version}/PKG-INFO").read()

metadata = Parser().parsestr(raw.decode("utf-8"))
assert metadata["Name"] == "blackboxpeeker"
assert metadata["Version"] == version
assert metadata["Summary"] == project["description"]
assert metadata["License-Expression"] == "Apache-2.0"
assert metadata["Requires-Python"] == project["requires-python"]
assert metadata["Description-Content-Type"] == "text/markdown"
assert set(metadata.get_all("Project-URL")) == {
    f"{key}, {url}" for key, url in project["urls"].items()
}
requirements = list(project["dependencies"])
for extra, dependencies in project["optional-dependencies"].items():
    requirements.extend(f'{dep}; extra == "{extra}"' for dep in dependencies)
assert set(map(Requirement, metadata.get_all("Requires-Dist"))) == set(map(Requirement, requirements))
readme = metadata.get_payload()
assert readme.strip() == (root / "README.md").read_text(encoding="utf-8").strip()
examples = re.findall(r"```python\n(.*?)\n```", readme, re.DOTALL)
assert len(examples) == 4
scope = {}
exec("\n".join(examples), scope)
quote = scope["r"]
assert quote.reference["baseline"]["value"] == 120 and quote.values["value"] == 150
assert {row["feature_id"]: row["value"] for row in quote.attributions} == {
    "qty": 20,
    "delivery": 10,
}
assert all(scope[key].status == "OK" for key in ("local", "empirical", "fit", "grouped"))
assert scope["blocked"].status == "ERROR"
for module in (_api, _result):
    report = doctest.testmod(module)
    print(module.__name__, report)
    assert report.attempted and not report.failed
print(archive.name, "metadata and examples passed")

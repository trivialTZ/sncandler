"""The version, the pitfall count and the module index are written in several files; keep them in step."""
import re
from pathlib import Path

import pytest

import sncandler
from sncandler import sources

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_one_version():
    v = sncandler.__version__
    assert f"badge/version-{v}-" in README
    assert f'version: "{v}"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"## [{v}]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_documented_counts():
    traps = sources._read(sources.DATA / "traps.tsv")
    assert re.findall(r"(\d+) documented pitfalls", README) == [str(len(traps))]
    assert re.findall(r"(\d+) curated public datasets", README) == [str(len(sources.table(private=False)))]
    assert (traps != "").all().all() and not traps.duplicated().any()


def test_trap_topics_are_the_ones_the_skill_lists():
    skill = (ROOT / "skill/SKILL.md").read_text(encoding="utf-8")
    line = next(x for x in skill.splitlines() if "sncandler traps <topic>" in x)
    assert set(sources._read(sources.DATA / "traps.tsv").topic) <= set(re.findall(r"`([^`]+)`", line))


@pytest.mark.parametrize("module", sorted(p.stem for p in (ROOT / "src/sncandler").glob("[a-z]*.py") if p.stem not in ("cli", "sky")))
def test_module_is_in_the_readme(module):
    assert re.search(rf"`{module}\b", README.split("## Module Index")[1])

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
    assert re.findall(r"(\d+) curated dataset records", README) == [str(len(sources.table(private=False)))]
    assert (traps != "").all().all() and not traps.duplicated().any()


def test_trap_topics_are_the_ones_the_skill_lists():
    skill = (ROOT / "skill/SKILL.md").read_text(encoding="utf-8")
    line = next(x for x in skill.splitlines() if "sncandler traps <topic>" in x)
    assert set(sources._read(sources.DATA / "traps.tsv").topic) <= set(re.findall(r"`([^`]+)`", line))


@pytest.mark.parametrize("module", sorted(p.stem for p in (ROOT / "src/sncandler").glob("[a-z]*.py") if p.stem not in ("cli", "sky")))
def test_module_is_documented(module):
    assert re.search(rf"`{module}\b", (ROOT / "docs/modules.md").read_text(encoding="utf-8"))


PAGES = [p for p in ROOT.rglob("*.md") if not {"internal", ".git", "node_modules", "build", "dist"} & set(p.relative_to(ROOT).parts)]


def _anchor(title):
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", title).strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_and_pictures_exist(page):
    text = page.read_text(encoding="utf-8")
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", prose) + re.findall(r'(?:src|srcset|href)="([^"]+)"', prose):
        if re.match(r"[a-z]+:", link):
            continue
        name, _, anchor = link.partition("#")
        target = (page.parent / name).resolve() if name else page
        assert target.exists(), f"{page.name}: {link}"
        if anchor and target.suffix == ".md":
            assert anchor in {_anchor(t) for t in re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)}, f"{page.name}: {link}"


def test_pictures_stay_small_and_used():
    files = [p for p in (ROOT / "assets").rglob("*") if p.is_file() and p.name != ".DS_Store"]
    assert sum(p.stat().st_size for p in files) < 12e6                    # everyone who clones or installs downloads them
    text = "".join(p.read_text(encoding="utf-8") for p in PAGES)
    assert not [p.name for p in files if p.name not in text and p.name not in ("icon.svg", "social-preview.png")]


def test_themed_pictures_work_on_github():
    """GitHub breaks a <picture> that stands inside a link (the dark version is lost), and both versions must exist."""
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"<a [^>]*>\s*<picture", text), page.name
        for dark, light in re.findall(r'srcset="([^"]+)-dark\.\w+">\s*<img [^>]*src="([^"]+)-light\.\w+"', text):
            assert dark == light, page.name


def test_every_example_is_listed_and_explained():
    listed = (ROOT / "examples/README.md").read_text(encoding="utf-8")
    for p in sorted((ROOT / "examples").glob("*.py")):
        source = p.read_text(encoding="utf-8")
        compile(source, p.name, "exec")
        assert f"({p.name})" in listed and f"python examples/{p.name}" in source, p.name


def test_version_option(capsys):
    import pytest
    import sncandler
    from sncandler import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"sncandler {sncandler.__version__}"

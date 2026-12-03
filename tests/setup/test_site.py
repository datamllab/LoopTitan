"""The site under docs/site (docs/site/README.md): what its build reads from the repository is still there."""
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs" / "site"
HOME = SITE / "home"


def nav_sources():
    # nav.mjs lists each page as [source path in the repository, slug, sidebar label]
    return re.findall(r"\['([^']+)', '[^']*', '[^']*'\]", (SITE / "nav.mjs").read_text())


def test_every_page_in_the_navigation_exists():
    sources = nav_sources()
    assert "docs/architecture.md" in sources
    assert [s for s in sources if not (ROOT / s).is_file()] == []


def test_every_document_is_in_the_navigation():
    # docs/assets/ holds notes beside the asset files and docs/release/ the texts uploaded to Hugging Face: not pages
    inputs = (SITE, ROOT / "docs" / "assets", ROOT / "docs" / "release")
    documents = {str(p.relative_to(ROOT)) for p in (ROOT / "docs").rglob("*.md") if not any(d in p.parents for d in inputs)}
    assert documents - set(nav_sources()) == set()


def test_the_homepage_links_nowhere_outside_the_base():
    # Served under a base path (/LoopTitan/ on GitHub Pages), so every link and asset of the homepage is relative.
    html = (HOME / "index.html").read_text()
    assert re.findall(r"""(?:href|src)\s*=\s*["']/(?!/)[^"']*""", html) == []
    for path in [*HOME.glob("*.css"), *HOME.glob("*.js")]:
        assert re.findall(r"""url\(\s*["']?/(?!/)""", path.read_text()) == [], path.name
        assert re.findall(r"""["'`]/(?:docs|brand|fonts|data)\b""", path.read_text()) == [], path.name


def test_every_font_carries_its_licence():
    fonts = sorted(HOME.glob("fonts/*.woff2"))
    assert fonts
    for font in fonts:
        licence = HOME / "fonts" / f"OFL-{font.stem.split('-')[0]}.txt"
        assert "SIL Open Font License, Version 1.1" in licence.read_text(), font.name


def test_the_typed_expert_learning_rate_matches_the_recipes():
    typed = re.search(r"expertLr: '×([\d.]+)'", (HOME / "content.js").read_text()).group(1)
    for arm in ("m7-elr", "m4-elr"):
        recipe = json.loads((ROOT / "recipes" / "phase1" / f"{arm}-adamw.json").read_text())
        assert f"{recipe['optimizer']['expert_lr_multiplier']:.2f}" == typed, arm


def test_the_site_is_published_only_from_main_while_the_repository_is_public():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "pages.yml").read_text())
    on = wf[True]  # YAML 1.1 reads the key `on` as True
    assert on["push"] == {"branches": ["main"]}
    public = "github.event_name == 'push' && github.event.repository.private == false"
    assert public in wf["jobs"]["deploy"]["if"] and public in wf["jobs"]["build"]["env"]["PUBLISH"]
    assert set(wf["permissions"].values()) == {"read"}


def test_every_page_has_a_description():
    nav = (SITE / "nav.mjs").read_text()
    slugs = re.findall(r"\['[^']+', '([^']*)', '[^']*'\]", nav)
    block = nav[nav.index("export const DESCRIPTIONS") :]
    block = block[: block.index("\n};")]
    described = set(re.findall(r"^\t'?([\w/-]+)'?: ", block, re.M))
    assert slugs and set(slugs) - described == set()


def test_the_homepage_structured_data_follows_the_citation():
    html = (HOME / "index.html").read_text()
    graph = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S).group(1))["@graph"]
    node = {n["@type"]: n for n in graph}
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    paper, software = node["ScholarlyArticle"], node["SoftwareSourceCode"]
    cited = cff["preferred-citation"]
    assert paper["name"] == cited["title"] and paper["url"] == cited["url"] == paper["@id"]
    assert [a["name"] for a in paper["author"]] == [f"{a['given-names']} {a['family-names']}" for a in cited["authors"]]
    assert software["codeRepository"] == cff["repository-code"] and software["version"] == cff["version"]
    assert software["citation"]["@id"] == paper["@id"]


def test_llms_txt_cites_as_the_readme_does():
    bibtex = re.compile(r"```bibtex\n(.*?)```", re.S)
    readme = bibtex.search((ROOT / "README.md").read_text()).group(1)
    assert bibtex.search((SITE / "src" / "llms.md").read_text()).group(1) == readme


WHY = ROOT / "docs" / "why.md"
WHY_URL = "https://datamllab.github.io/LoopTitan/docs/why/"
JOIN_RULE = "An exploration may stay private until its authors publish it"


def test_the_why_page_cites_as_citation_cff():
    """docs/why.md gives the one BibTeX entry, rendered from CITATION.cff, and a plain citation with the same authors."""
    import readme_figures

    text = WHY.read_text()
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert re.findall(r"^```bibtex\n(.*?)^```", text, re.M | re.S) == [readme_figures.bibtex(cff) + "\n"]
    plain = re.search(r"^> (Zichen .*)$", text, re.M).group(1)
    cited = cff["preferred-citation"]
    names = [f"{a['given-names']} {a['family-names']}" for a in cited["authors"]]
    assert plain.startswith(", ".join(names[:-1]) + " and " + names[-1] + ". " + cited["title"])
    assert cited["url"] in plain and cited["identifiers"][0]["value"] in plain


def test_the_why_page_is_reachable_and_quotable():
    """The page is in the navigation, linked from the README, the homepage's footer and llms.txt, and its join rule
    is the one the contributing guide and llms.txt state."""
    assert "['docs/why.md', 'why', " in (SITE / "nav.mjs").read_text()
    assert "](docs/why.md)" in (ROOT / "README.md").read_text()
    assert '<a href="docs/why/">' in (HOME / "index.html").read_text()
    llms = (SITE / "src" / "llms.md").read_text()
    head = llms[: llms.index("## What LoopTitan does")]
    assert WHY_URL in head and "## How to cite" in head and "```bibtex" in head
    assert "12 studies and 482 runs" in llms and "12 studies and 482 runs" in WHY.read_text()
    assert JOIN_RULE in llms and JOIN_RULE in WHY.read_text()
    assert "](../.github/CONTRIBUTING.md)" in WHY.read_text() and "](../AGENTS.md)" in WHY.read_text()
    contributing = (ROOT / ".github" / "CONTRIBUTING.md").read_text()
    assert "you may enter it after its authors publish" in contributing and "full, auditable record and code" in contributing


LARGEST = ("Controlled comparisons reach 1.6×10²⁰ training FLOPs (3.0B stored parameters, 24B tokens), where the loop "
           "step stays within noise under both optimizers.")


def test_every_surface_states_the_largest_controlled_comparison_in_one_sentence():
    """The README, the results page, llms.txt, the why page and the homepage's study caption state the paper's
    largest controlled comparison with the same sentence."""
    for path in ("README.md", "docs/results/phase1.md", "docs/site/src/llms.md", "docs/why.md", "docs/site/home/app.js"):
        assert LARGEST.rstrip(".") in (ROOT / path).read_text(), path
    assert "| 1.6×10²⁰ |" in WHY.read_text()

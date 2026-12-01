"""Consistency checks on README.md: figures, equations and notation."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "README.md").read_text(encoding="utf-8")


def test_image_paths_exist():
    paths = [p for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", TEXT) if not p.startswith("http")]
    assert paths
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert not missing, missing


def test_figure_captions_numbered_in_order():
    nums = [int(n) for n in re.findall(r"^\*Figure (\d+)\.", TEXT, flags=re.MULTILINE)]
    assert nums == list(range(1, len(nums) + 1))
    images = re.findall(r"^!\[[^\]]*\]\((?!http)", TEXT, flags=re.MULTILINE)
    assert len(images) == len(nums)


def test_every_caption_names_a_script_or_original():
    for cap in re.findall(r"^\*Figure \d+\..*\*$", TEXT, flags=re.MULTILINE):
        assert "Script:" in cap or "original" in cap.lower(), cap[:60]


def test_referenced_scripts_exist():
    for s in set(re.findall(r"`(experiments/[\w]+\.py)`", TEXT)):
        assert (ROOT / s).exists(), s


def test_equation_tags_sequential():
    tags = [int(n) for n in re.findall(r"\\tag\{(\d+)\}", TEXT)]
    assert tags == list(range(1, len(tags) + 1))


def test_no_unicode_math_symbols():
    bad = set(re.findall("[\u03b1-\u03c9\u0391-\u03a9\u221a\u2192\u2264\u2265\u2248\u00d7\u2212]", TEXT))
    # Allow the box-drawing characters of the repository tree only (not matched above).
    assert not bad, bad


def test_no_licence_text():
    assert "licence badge" not in TEXT.lower()
    assert "All rights reserved" in TEXT

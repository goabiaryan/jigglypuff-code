from __future__ import annotations

from pathlib import Path

from cluster.slice import PLACEHOLDER, render, slice_mib

ROOT = Path(__file__).resolve().parents[1]
CLASS7 = ROOT.parent / "class7" / "k8s-config" / "hami" / "hami-lambda.yaml"


def test_two_gpus_cannot_share_a_card() -> None:
    assert slice_mib(40960, 2) == (22528, 22528)


def test_one_large_card_uses_the_d5_split() -> None:
    assert slice_mib(81920, 1) == (22528, 27648)


def test_one_small_card_keeps_the_manifest() -> None:
    assert slice_mib(40960, 1) is None


def test_render_replaces_both_placeholders_on_two_gpus() -> None:
    manifest = CLASS7.read_text(encoding="utf-8")
    assert manifest.count(PLACEHOLDER) == 2
    rendered = render(manifest, 40960, 2)
    assert PLACEHOLDER not in rendered
    assert rendered.count('nvidia.com/gpumem: "22528"') == 2
    assert render(rendered, 40960, 2) == rendered


def test_render_orders_the_d5_split_prefill_then_decode() -> None:
    manifest = f"prefill {PLACEHOLDER}\ndecode {PLACEHOLDER}\n"
    rendered = render(manifest, 81920, 1)
    assert rendered == 'prefill nvidia.com/gpumem: "22528"\ndecode nvidia.com/gpumem: "27648"\n'

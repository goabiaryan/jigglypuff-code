from __future__ import annotations

import pytest

from cluster.inventory import from_terraform_output, render


def test_inventory_is_one_host() -> None:
    text = render("203.0.113.10", "ubuntu", "~/.ssh/id_ed25519")
    assert "gpu:" in text
    assert "ansible_host: 203.0.113.10" in text
    assert "ansible_user: ubuntu" in text
    assert "ansible_ssh_private_key_file: ~/.ssh/id_ed25519" in text


def test_inventory_reads_terraform_output() -> None:
    text = from_terraform_output(
        {"public_ip": {"value": "198.51.100.20"}},
        "ubuntu",
        "/keys/lambda",
    )
    assert "ansible_host: 198.51.100.20" in text
    assert "ansible_ssh_private_key_file: /keys/lambda" in text


def test_inventory_rejects_a_non_address() -> None:
    with pytest.raises(ValueError):
        render("not a host", "ubuntu", "~/.ssh/id_ed25519")

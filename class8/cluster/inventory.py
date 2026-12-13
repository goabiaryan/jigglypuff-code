"""Render an Ansible inventory from `terraform output -json`."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

_IPV4 = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def render(ip: str, user: str, key_path: str) -> str:
    if not _IPV4.match(ip):
        raise ValueError(f"public_ip is not an IPv4 address: {ip!r}")
    return (
        "all:\n"
        "  hosts:\n"
        "    gpu:\n"
        f"      ansible_host: {ip}\n"
        f"      ansible_user: {user}\n"
        "      ansible_python_interpreter: /usr/bin/python3\n"
        f"      ansible_ssh_private_key_file: {key_path}\n"
    )


def from_terraform_output(doc: dict, user: str, key_path: str) -> str:
    try:
        ip = doc["public_ip"]["value"]
    except (KeyError, TypeError) as exc:
        raise ValueError("terraform output is missing public_ip.value") from exc
    if not isinstance(ip, str):
        raise ValueError("public_ip.value must be a string")
    return render(ip, user, key_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write ansible/inventory/hosts.yml from terraform output JSON on stdin.")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--user", default="ubuntu")
    parser.add_argument("--key", default=os.environ.get("LAMBDA_SSH_KEY", "~/.ssh/id_ed25519"))
    args = parser.parse_args(argv)
    doc = json.load(sys.stdin)
    text = from_terraform_output(doc, args.user, args.key)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

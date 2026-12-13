.PHONY: test inventory converge day2 heal ssh

export PYTHONPATH := $(CURDIR)

test:
	python3 -m pytest tests

inventory:
	bash -c 'set -a; [ -f .env ] && . ./.env; set +a; terraform -chdir=terraform output -json | python3 cluster/inventory.py -o ansible/inventory/hosts.yml --key "$${LAMBDA_SSH_KEY:-$$HOME/.ssh/id_ed25519}"'

converge:
	cd ansible && ansible-playbook playbooks/site.yml

day2:
	cd ansible && ansible-playbook playbooks/site.yml --tags day2

heal:
	cd ansible && ansible-playbook playbooks/heal.yml

ssh:
	bash setup/ssh.sh

#!/usr/bin/env bash
set -euo pipefail

export KUBECONFIG="${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}"
CLASS7="${CLASS7:-/home/ubuntu/class7}"
CLASS8="${CLASS8:-/home/ubuntu/class8}"

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo update prometheus-community >/dev/null
helm upgrade --install prometheus prometheus-community/prometheus \
  --namespace monitoring \
  --create-namespace \
  --values "$CLASS7/k8s-config/observability/prometheus-values.yaml" \
  --values "$CLASS8/k8s-config/cluster/prometheus-alerts.yaml" \
  --wait --timeout 10m

helm repo add grafana https://grafana.github.io/helm-charts >/dev/null
helm repo update grafana >/dev/null
helm upgrade --install grafana grafana/grafana \
  --namespace monitoring \
  --values "$CLASS7/k8s-config/observability/grafana-values.yaml" \
  --wait --timeout 10m

kubectl apply -f "$CLASS7/k8s-config/observability/dcgm-exporter.yaml" || true

(
  cd "$CLASS7"
  python3 -m observability.dashboards
)
kubectl -n monitoring create configmap class7-dashboards \
  --from-file="$CLASS7/k8s-config/observability/dashboards" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n monitoring label configmap class7-dashboards grafana_dashboard=1 --overwrite

echo "Day 2 is up."
echo "Grafana NodePort and admin password:"
kubectl -n monitoring get svc grafana
kubectl -n monitoring get secret grafana -o jsonpath='{.data.admin-password}' | base64 -d
echo

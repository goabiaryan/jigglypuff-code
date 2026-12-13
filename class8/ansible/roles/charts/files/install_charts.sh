#!/usr/bin/env bash
set -euo pipefail

export KUBECONFIG="${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}"
HAMI_VERSION="${HAMI_VERSION:-2.9.0}"

if ! command -v helm >/dev/null 2>&1; then
  curl -sfL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

ready="$(kubectl -n kube-system get deploy hami-scheduler -o jsonpath='{.status.readyReplicas}' 2>/dev/null || echo 0)"
if [[ "${ready:-0}" -ge 1 ]]; then
  echo "HAMi scheduler already Ready"
else
  helm repo add hami-charts https://project-hami.github.io/HAMi/ >/dev/null
  helm repo update hami-charts >/dev/null
  k8s_version="$(kubectl version -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)["serverVersion"]["gitVersion"].split("+")[0])')"
  helm upgrade --install hami hami-charts/hami \
    --version "${HAMI_VERSION}" \
    --namespace kube-system \
    --set scheduler.kubeScheduler.image.registry=registry.k8s.io \
    --set scheduler.kubeScheduler.image.repository=kube-scheduler \
    --set "scheduler.kubeScheduler.image.tag=${k8s_version}" \
    --set "scheduler.kubeScheduler.imageTag=${k8s_version}" \
    --set devicePlugin.deviceSplitCount=4 \
    --wait --timeout 10m
fi

helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm repo update kedacore >/dev/null
helm upgrade --install keda kedacore/keda \
  --namespace keda \
  --create-namespace \
  --set prometheus.operator.enabled=true \
  --set prometheus.metricServer.enabled=true \
  --wait --timeout 10m

echo "Charts are up (HAMi ${HAMI_VERSION} + KEDA)."

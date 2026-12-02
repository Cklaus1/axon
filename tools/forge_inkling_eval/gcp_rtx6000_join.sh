#!/usr/bin/env bash
# Join a Google Cloud RTX PRO 6000 Blackwell instance into the Fusen / Axon Fleet (:18360).
# Usage:
#   1. Run `./gcp_rtx6000_join.sh install-gcloud`   (installs Google Cloud SDK if absent)
#   2. Run `gcloud auth login && gcloud config set project <YOUR_GCP_PROJECT>`
#   3. Run `./gcp_rtx6000_join.sh create-vm <ZONE> <VM_NAME>`
#   4. Run `./gcp_rtx6000_join.sh tunnel <ZONE> <VM_NAME>` (bridges remote :18307 -> local 127.0.0.1:18360)
set -euo pipefail

cmd="${1:-help}"
case "$cmd" in
  install-gcloud)
    if command -v gcloud >/dev/null 2>&1; then
      gcloud --version
      exit 0
    fi
    curl -fsSL https://sdk.cloud.google.com | bash -s -- --disable-prompts --install-dir=/opt
    ln -sfn /opt/google-cloud-sdk/bin/gcloud /usr/local/bin/gcloud
    gcloud --version
    echo "Next: run 'gcloud auth login' and 'gcloud config set project <PROJECT_ID>'"
    ;;
  create-vm)
    ZONE="${2:-us-central1-a}"
    VM="${3:-axon-gcp-rtx6000}"
    echo "Creating GCP RTX PRO 6000 Blackwell VM ($VM in $ZONE)..."
    gcloud compute instances create "$VM" \
      --zone="$ZONE" \
      --machine-type=g4-standard-48 \
      --accelerator=type=nvidia-rtx-pro-6000,count=1 \
      --maintenance-policy=TERMINATE \
      --image-family=pytorch-latest-gpu \
      --image-project=deeplearning-platform-release \
      --boot-disk-size=500GB \
      --boot-disk-type=hyperdisk-balanced
    echo "VM created. Deploy CERE/vLLM on port 18307 inside $VM, then run: $0 tunnel $ZONE $VM"
    ;;
  tunnel)
    ZONE="${2:-us-central1-a}"
    VM="${3:-axon-gcp-rtx6000}"
    echo "Opening persistent IAP/SSH tunnel 127.0.0.1:18360 -> ${VM}:18307 ..."
    exec gcloud compute ssh "$VM" --zone="$ZONE" -- -N -o ServerAliveInterval=30 -L 127.0.0.1:18360:127.0.0.1:18307
    ;;
  *)
    echo "Usage: $0 {install-gcloud | create-vm [ZONE] [VM_NAME] | tunnel [ZONE] [VM_NAME]}"
    echo "Once tunneled to 127.0.0.1:18360, axon-fusen-router (:18496) & pipeline_telemetry.py detect it automatically."
    ;;
esac

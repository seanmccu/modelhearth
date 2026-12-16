#!/bin/sh
# What Docker Engine and its GPU support need on Linux or in WSL, installed as root. modelhearth setup copies this
# script to a temporary file and runs it with sudo (which asks for your password) only when something is missing.
# Idempotent: every step checks first. It stops at the first step that fails, and says which.
#   sh host-setup.sh USER WSL GPU
#   USER  added to the docker group      WSL  1 in WSL (systemd is switched on)      GPU  1: the NVIDIA toolkit too
set -eu
user=$1
wsl=$2
gpu=$3
export DEBIAN_FRONTEND=noninteractive

step='starting'
tmp=$(mktemp -d)
finish() {
  code=$?
  rm -rf "$tmp"
  [ "$code" = 0 ] || echo "stopped while $step (exit code $code)"
}
trap finish EXIT

has() { command -v "$1" >/dev/null 2>&1; }

# Downloads go to a file first: in "curl ... | sh", a failed download goes unnoticed
fetch() { curl -fsSL -o "$2" "$1"; }

# A package source of your own that doesn't answer is no reason to stop: the install says whether it has what it needs
apt_install() {
  apt-get update -qq || echo 'apt-get update failed for some package sources: going on with the rest'
  apt-get install -y -qq "$@"
}

if [ "$wsl" = 1 ] && [ "$(ps -p 1 -o comm=)" != systemd ]; then
  step='switching systemd on'
  grep -qs '^systemd=true' /etc/wsl.conf || printf '[boot]\nsystemd=true\n' >> /etc/wsl.conf
  echo 'systemd: on in /etc/wsl.conf (modelhearth setup restarts WSL for it)'
fi

toolkit=1
if [ "$gpu" = 1 ] && ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then toolkit=0; fi

# A fresh Debian or Ubuntu may have none of these
need=
has git || need="$need git"
if ! has docker || [ "$toolkit" = 0 ]; then
  has curl || need="$need curl ca-certificates"
fi
if [ "$toolkit" = 0 ]; then
  has gpg || need="$need gpg"
fi
if [ -n "$need" ]; then
  step="installing$need"
  has apt-get || { echo "no apt-get: install$need, then run modelhearth setup again"; exit 3; }
  # shellcheck disable=SC2086  # one word per package
  apt_install $need
fi

if ! has docker; then
  step='installing Docker Engine'
  echo 'Docker Engine: installing with get.docker.com'
  fetch https://get.docker.com "$tmp/get-docker.sh"
  sh "$tmp/get-docker.sh"
fi
if ! id -nG "$user" | tr ' ' '\n' | grep -qx docker; then
  step="adding $user to the docker group"
  usermod -aG docker "$user"
  echo "added $user to the docker group"
fi
systemctl enable --now docker >/dev/null 2>&1 || true

if [ "$toolkit" = 0 ]; then
  step='installing the NVIDIA Container Toolkit'
  if ! has apt-get; then
    echo 'no apt-get: install the NVIDIA Container Toolkit by hand, then run modelhearth setup again:'
    echo 'https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html'
    exit 3
  fi
  echo 'NVIDIA Container Toolkit: installing'
  fetch https://nvidia.github.io/libnvidia-container/gpgkey "$tmp/key"
  fetch https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list "$tmp/list"
  keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  gpg --dearmor --yes -o "$keyring" "$tmp/key"
  sed "s#deb https://#deb [signed-by=$keyring] https://#g" "$tmp/list" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt_install nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker >/dev/null 2>&1 || true
fi

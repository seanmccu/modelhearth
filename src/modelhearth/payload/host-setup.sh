#!/bin/sh
# What Docker Engine and its GPU support need on Linux or in WSL, installed as root. modelhearth setup copies this
# script to a temporary file and runs it with sudo (which asks for your password) only when something is missing.
# Idempotent: every step checks first.
#   sh host-setup.sh USER WSL GPU
#   USER  added to the docker group      WSL  1 in WSL (systemd is switched on)      GPU  1: the NVIDIA toolkit too
set -eu
user=$1
wsl=$2
gpu=$3

if [ "$wsl" = 1 ] && [ "$(ps -p 1 -o comm=)" != systemd ]; then
  grep -qs '^systemd=true' /etc/wsl.conf || printf '[boot]\nsystemd=true\n' >> /etc/wsl.conf
  echo 'systemd: on in /etc/wsl.conf (modelhearth setup restarts WSL for it)'
fi

if ! command -v git >/dev/null; then
  command -v apt-get >/dev/null || { echo 'no git and no apt-get: install git, then run modelhearth setup again'; exit 3; }
  apt-get update -qq && apt-get install -y -qq git
fi

if ! command -v docker >/dev/null; then
  echo 'Docker Engine: installing with get.docker.com'
  curl -fsSL https://get.docker.com | sh
fi
if ! id -nG "$user" | tr ' ' '\n' | grep -qx docker; then
  usermod -aG docker "$user"
  echo "added $user to the docker group"
fi
systemctl enable --now docker >/dev/null 2>&1 || true

if [ "$gpu" = 1 ] && ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
  if ! command -v apt-get >/dev/null; then
    echo 'no apt-get: install the NVIDIA Container Toolkit by hand, then run modelhearth setup again:'
    echo 'https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html'
    exit 3
  fi
  echo 'NVIDIA Container Toolkit: installing'
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker >/dev/null 2>&1 || true
fi

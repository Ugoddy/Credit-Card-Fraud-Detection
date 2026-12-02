#!/bin/bash
# EC2 "User data" script - paste into Advanced details -> User data when launching
# an Ubuntu 24.04 instance. It installs Docker, clones the repo and starts the app.
# Progress log on the server:  sudo tail -f /var/log/cloud-init-output.log
set -euxo pipefail

REPO_URL="https://github.com/Ugoddy/Credit-Card-Fraud-Detection.git"   # <- change if your repo name differs
APP_DIR=/home/ubuntu/fraud-app

# 1. 2 GB swap so small (free-tier) instances don't run out of memory while building
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# 2. Docker Engine + compose plugin (official convenience script)
apt-get update -y
apt-get install -y git curl
curl -fsSL https://get.docker.com | sh
usermod -aG docker ubuntu
systemctl enable --now docker

# 3. Get the code and start API (8000) + dashboard (8501)
sudo -u ubuntu git clone "$REPO_URL" "$APP_DIR" || (cd "$APP_DIR" && sudo -u ubuntu git pull)
cd "$APP_DIR"
docker compose up --build -d

#!/usr/bin/env bash
# Run only on fresh, isolated Debian 12 lab VMs. No cloud credentials required.
# Coordinator is 10.83.0.10. Workers are 10.83.0.11 through 10.83.0.18.
set -eu
role=${1:?expected coordinator or worker}
case "$role" in
  coordinator) pkg=nfs-kernel-server ;;
  worker) pkg=nfs-common ;;
  *) exit 2 ;;
esac
sudo apt-get -q update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -qy "$pkg" openjdk-17-jre-headless python3-venv curl rsync
sudo mkdir -p /srv/ivf
if [ "$role" = coordinator ]; then
  sudo chown "$(id -u):$(id -g)" /srv/ivf
  sudo mkdir -p /etc/exports.d
  echo '/srv/ivf 10.83.0.0/24(rw,sync,no_subtree_check,root_squash)' | sudo tee /etc/exports.d/ivf.exports
  sudo systemctl restart nfs-kernel-server
  sudo exportfs -ra
  cd /srv/ivf
  python3 -m venv venv
  venv/bin/python -m pip install --upgrade pip
else
  sudo mount -t nfs -o vers=4 10.83.0.10:/srv/ivf /srv/ivf
  test -w /srv/ivf
fi

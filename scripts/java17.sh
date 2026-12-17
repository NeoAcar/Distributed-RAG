#!/usr/bin/env bash
# Ubuntu development machines only. Extract a project-private JRE using the local APT index.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD/.runtime
mkdir -p "$root"
if [[ -x "$root/java17/bin/java" ]]; then
  "$root/java17/bin/java" -version
  exit
fi
package=openjdk-17-jre-headless
version=$(apt-cache policy "$package" | awk '/Candidate:/{print $2}')
metadata=$(apt-cache show "$package=$version")
file=$(awk '/^Filename:/{print $2;exit}' <<<"$metadata")
sha=$(awk '/^SHA256:/{print $2;exit}' <<<"$metadata")
[[ $file == pool/* && $sha =~ ^[a-f0-9]{64}$ ]]
tmp=$(mktemp -d "$root/tmp.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 "https://archive.ubuntu.com/ubuntu/$file" -o "$tmp/jre.deb"
echo "$sha  $tmp/jre.deb" | sha256sum -c -
stage="$tmp/extracted"
dpkg-deb -x "$tmp/jre.deb" "$stage"
jdk="usr/lib/jvm/java-17-openjdk-$(dpkg --print-architecture)"
# Debian normally installs JRE settings below /etc. Retarget the local copy only.
while IFS= read -r -d '' link; do
  target=$(readlink "$link")
  if [[ "$target" == /etc/* && -e "$stage$target" ]]; then
    ln -sfn "$(realpath --relative-to="$(dirname "$link")" "$stage$target")" "$link"
  fi
done < <(find "$stage/$jdk" -type l -print0)
"$stage/$jdk/bin/java" -version
mv "$stage" "$root/jre-$sha"
ln -s "jre-$sha/$jdk" "$root/java17"

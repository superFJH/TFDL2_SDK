#!/bin/bash
# Install the project's tools under their canonical names on every update.
set -eu
cd -- "$(dirname -- "$0")"
bindir="${DESTDIR:-}/usr/local/bin"
for tool in tfsmi tfsmbios; do
  if [[ ! -s "$tool" ]]; then
    echo "Missing project tool: $tool" >&2
    exit 1
  fi
done
mkdir -p -- "$bindir"
install -m 0755 tfsmi tfsmbios "$bindir/"

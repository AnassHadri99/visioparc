#!/usr/bin/env bash
# Decide ce que la livraison doit faire selon les fichiers modifies.
# Usage : scripts/changes.sh <commit_de_la_derniere_livraison_reussie> <commit_apres>
set -euo pipefail
before="$1"
after="$2"

if ! git cat-file -e "${before}^{commit}" 2>/dev/null; then
  files="$(git ls-files)" # premiere livraison : tout est nouveau
else
  files="$(git diff --name-only "$before" "$after")"
fi

matches() { grep -qE "$1" <<<"$files" && echo true || echo false; }

echo "train=$(matches '^(data/dataset\.dvc|configs/train\.yaml|ml/(model|train|vjepa)\.py)$')"
echo "app=$(matches '^(app/|k8s/|Dockerfile$|requirements\.(txt|lock)$)')"

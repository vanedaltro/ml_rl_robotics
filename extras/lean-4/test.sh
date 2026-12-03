#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lean_bin="${LEAN_BIN:-lean}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

"$lean_bin" --version
"$lean_bin" -DwarningAsError=true LeanExtra.lean >"$tmp/check.txt" 2>&1 || {
  cat "$tmp/check.txt"
  exit 1
}
cat "$tmp/check.txt"

for proof in modusPonens andSwap addZero concreteAdd doubleEven; do
  grep -F "'LeanExtra.$proof' does not depend on any axioms" "$tmp/check.txt" >/dev/null
done

# Este exemplo é deliberadamente falso e só existe na pasta temporária.
cat >"$tmp/FalseClaim.lean" <<'LEAN'
example : (2 : Nat) + 2 = 5 := by
  decide
LEAN
if "$lean_bin" "$tmp/FalseClaim.lean" >"$tmp/rejected.txt" 2>&1; then
  echo "ERRO: esperava a rejeição de 2 + 2 = 5." >&2
  exit 1
fi
grep -Ei 'decide.*(false|proved)' "$tmp/rejected.txt" >/dev/null || {
  cat "$tmp/rejected.txt"
  exit 1
}
cat "$tmp/rejected.txt"
echo "OK: cinco provas verificadas, nenhum axioma e uma afirmação falsa rejeitada."

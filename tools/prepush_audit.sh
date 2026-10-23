#!/usr/bin/env bash
# Pre-push audit for the public release of this repository.
#
#   bash tools/prepush_audit.sh          # audit the working tree
#   bash tools/prepush_audit.sh --strict # also fail while the history is exposed
#
# Answers, in order:
#   1. is anything from the excluded trees staged as an addition?
#   2. does any tracked file carry a credential-shaped string?
#   3. does any tracked code or artefact file carry an absolute local path?
#   4. is anything heavy tracked outside data/?
#   5. are the exclusion rules actually in .gitignore?
#   6. what does the *history* still contain?
#
# On (6): `git rm -r --cached` fixes the tree of the next commit only.  Anything
# already committed stays fetchable at its old object id, so a repository that
# must not contain docs/ or scripts/ at all needs a history rewrite
# (`git filter-repo --path docs --path scripts --invert-paths`) plus a force-push,
# or a fresh repository.  Do that while the repository is still private.
set -uo pipefail

cd "$(git rev-parse --show-toplevel)" || exit 1
STRICT=0
[[ "${1:-}" == "--strict" ]] && STRICT=1
FAIL=0
EXCLUDED_RE='^(docs|scripts|[.]vscode)/'

hdr() { printf '\n== %s ==\n' "$1"; }
ok()  { printf '  OK   %s\n' "$1"; }
bad() { printf '  FAIL %s\n' "$1"; FAIL=1; }
warn(){ printf '  WARN %s\n' "$1"; }

# 1 ---------------------------------------------------------------------------
hdr "1. staging area"
# Only additions / modifications / renames matter: a staged *deletion* is the
# `git rm --cached` that takes the excluded tree out of the index, which is the
# whole point.  An A/M/R under those paths means something is being (re)added.
staged=$(git diff --cached --name-status | awk '$1 ~ /^[AMRC]/ {print $2}' \
         | grep -E "$EXCLUDED_RE" || true)
if [[ -n "$staged" ]]; then
  bad "excluded trees staged for commit:"; printf '       %s\n' $staged
else
  ok "nothing from docs/, scripts/ or .vscode/ is staged as an addition"
fi
removed=$(git diff --cached --name-status | awk '$1 ~ /^D/ {print $2}' \
          | grep -cE "$EXCLUDED_RE" || true)
[[ "$removed" -gt 0 ]] && ok "$removed file(s) from those trees staged as deletions"

# 2 ---------------------------------------------------------------------------
hdr "2. credentials in tracked files"
# The scanner excludes itself: SECRET_RE below literally contains the patterns it
# searches for, which is a self-detection, not a leak.
SECRET_RE='hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|sk-ant-|AIza[A-Za-z0-9_-]{30,}|'
SECRET_RE+='gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-|'
SECRET_RE+='-----BEGIN [A-Z ]*PRIVATE KEY-----|'
SECRET_RE+='(api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd|'
SECRET_RE+='client[_-]?secret)[[:space:]]*[=:][[:space:]]*["][^"]{8,}'
hits=$(git grep -nIE "$SECRET_RE" -- . \
        ':(exclude)tools/prepush_audit.sh' 2>/dev/null || true)
if [[ -n "$hits" ]]; then
  bad "credential-shaped strings in tracked files:"; printf '       %s\n' "$hits"
else
  ok "no credential-shaped string in any tracked file"
fi

# 3 ---------------------------------------------------------------------------
hdr "3. absolute local paths in tracked files"
# Scoped to code, config and artefact files.  The cached model generations under
# evaluation/results/responses/ are *dataset text* and legitimately contain things
# like "C:\Windows\System32" inside a DuReader passage, which is not a leak, so
# they are excluded and reported separately.
PATH_RE='(/home/[a-zA-Z0-9_.-]+|/mnt/[a-z]/|/Users/[a-zA-Z0-9_.-]+|[A-Z]:[\\/])'
hits=$(git grep -nIE "$PATH_RE" -- '*.py' '*.sh' '*.yaml' '*.yml' '*.md' '*.txt' \
        '*.example' 'results/*.json' 'evaluation/results/*.json' \
        ':(exclude)evaluation/results/responses/*' \
        ':(exclude)tools/prepush_audit.sh' 2>/dev/null || true)
if [[ -n "$hits" ]]; then
  bad "absolute paths in tracked code or artefacts:"; printf '       %s\n' "$hits"
else
  ok "no absolute local path in tracked code or artefacts"
fi
cached=$(git grep -lIE '[A-Z]:[\\/]' -- 'evaluation/results/responses/*' 2>/dev/null | wc -l)
[[ "$cached" -gt 0 ]] && warn "$cached cached-generation file(s) carry Windows paths inside dataset text (expected)"

# 4 ---------------------------------------------------------------------------
hdr "4. large files"
# The committed training pairs are intentional -- they are what the paper's pair
# construction produces -- so they are reported rather than failed.  Anything
# heavy outside data/ is a failure.
big=""
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  s=$(stat -c%s "$f")
  if [[ "$s" -gt 10485760 ]]; then
    if [[ "$f" == data/* ]]; then
      printf '  NOTE %s (%s MB, intentional: committed training pairs)\n' "$f" "$((s / 1048576))"
    else
      big+="$f ($((s / 1048576)) MB)"$'\n'
    fi
  fi
done < <(git ls-files)
if [[ -n "$big" ]]; then
  bad "tracked files over 10 MB outside data/:"; printf '       %s\n' "$big"
else
  ok "no heavy artefact outside data/"
fi
untracked_big=$(find . -path ./.git -prune -o -type f -size +10M -print 2>/dev/null | head -1)
[[ -n "$untracked_big" ]] && warn "large files on disk that must stay ignored (e.g. $untracked_big)"

# 5 ---------------------------------------------------------------------------
hdr "5. ignore rules"
# Written with character classes rather than backslash escapes, and the CR is
# stripped once into a variable: the file is CRLF on this checkout, GNU grep -E
# does not expand a backslash-r in a pattern, and `tr | grep -q` under
# `set -o pipefail` reports 141 when grep exits early and kills tr -- which made
# this check pass or fail depending on how far down the file the match sat.
gitignore_crlf=$(tr -d '\015' < .gitignore)
rules='^docs/$ ^scripts/$ ^[.]vscode/$ ^checkpoints ^__pycache__/$ ^[*][.]safetensors$ ^[*][.]pt$ ^[.]DS_Store$'
for rule in $rules; do
  if grep -qE "$rule" <<< "$gitignore_crlf"; then ok ".gitignore has $rule"
  else bad ".gitignore is missing $rule"; fi
done

# 6 ---------------------------------------------------------------------------
hdr "6. history exposure"
for tree in docs scripts .vscode; do
  n=$(git log --all --oneline -- "$tree" | wc -l)
  if [[ "$n" -gt 0 ]]; then warn "$tree appears in $n commit(s) across all branches"
  else ok "$tree never committed"; fi
done
printf '  note: see the header of this script for what to do about (6).\n'

hdr "result"
if [[ $FAIL -eq 0 ]]; then echo "  AUDIT PASSED - safe to commit and push"
else echo "  AUDIT FAILED - fix the items above before pushing"; fi
if [[ $STRICT -eq 1 && $FAIL -eq 0 ]]; then
  exposed=$(git log --all --oneline -- docs scripts | wc -l)
  if [[ "$exposed" -gt 0 ]]; then
    echo "  --strict: history still exposes docs/ or scripts/ in $exposed commit(s)"
    exit 1
  fi
fi
exit $FAIL


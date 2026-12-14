#!/bin/bash
# check_public.sh [--patterns FILE] [--skip-authors] : scan this git repository before publishing it. Passes (exit 0)
# only with 0 hits.
#
# Scanned, case-insensitive (grep -E -i), binary files included (grep -a):
#   - every tracked file and every untracked file that is not ignored,
#   - the full history: `git log --all -p` (all diffs and commit messages) and the author/committer names and emails
#     of every commit, plus branch and tag names.
# Patterns:
#   - built in: credentials (tokens, keys, private keys, password assignments), e-mail addresses (except
#     example.com/org/net/invalid and GitHub noreply), private IPv4 addresses, absolute home directories
#     (binary files are scanned as they are in the work tree; history shows them only as "Binary files differ")
#   - --patterns FILE (or $CHECK_PUBLIC_PATTERNS): one extended regex per line, '#' comments allowed. Keep
#     organisation-specific words (company, host, user, project names) in that file OUTSIDE the repository, so the
#     scanner itself does not publish them.
# --skip-authors: do not scan the author/committer names and e-mails of commits (neither the list nor the
#     Author:/Commit: lines of `git log -p`), e.g. for a private mirror whose commits carry a work identity that is
#     rewritten before a public release. File contents, diffs and commit messages are still scanned.
# Vendored upstream sources (third_party/<name>/, except our PATCHES.md) are scanned with the built-in patterns only:
# they are copies of public code, listed in NOTICE, where generic words of the --patterns file would only be noise.
set -uo pipefail
PAT_FILE=${CHECK_PUBLIC_PATTERNS:-}
SKIP_AUTHORS=0
while (( $# )); do
    case $1 in
        --skip-authors) SKIP_AUTHORS=1; shift ;;
        --patterns) PAT_FILE=${2:?}; shift 2 ;;
        --patterns=*) PAT_FILE=${1#*=}; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 64 ;;
    esac
done
cd "$(git rev-parse --show-toplevel)" || exit 2

pats=$(mktemp); bpats=$(mktemp); trap 'rm -f "$pats" "$bpats"' EXIT
cat > "$pats" <<'EOF'
-----BEGIN [A-Z ]*PRIVATE KEY
\bhf_[A-Za-z0-9]{20,}
\bgh[pousr]_[A-Za-z0-9]{20,}
\bgithub_pat_[A-Za-z0-9_]{20,}
\bAKIA[0-9A-Z]{16}\b
\bsk-[A-Za-z0-9_-]{20,}
\bxox[abprs]-[A-Za-z0-9-]{10,}
\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}
(api[_-]?key|secret|passw(or)?d|access[_-]?token|auth[_-]?token)["']?\s*[:=]\s*["'][^"' ]{8,}
[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}
\b10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b
\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b
\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}\b
/home/[a-z][a-z0-9._-]+/
/Users/[A-Za-z][A-Za-z0-9._-]+/
EOF
cp "$pats" "$bpats"
if [[ -n $PAT_FILE ]]; then
    [[ -f $PAT_FILE ]] || { echo "pattern file $PAT_FILE not found" >&2; exit 2; }
    grep -v -E '^\s*(#|$)' "$PAT_FILE" >> "$pats"
    echo "patterns: built-in + $(grep -c -v -E '^\s*(#|$)' "$PAT_FILE") from $PAT_FILE"
else
    echo "patterns: built-in only (no --patterns file: organisation-specific words are NOT checked)"
fi
# allowed e-mail addresses and placeholders
allow='@(example\.(com|org|net|invalid)|users\.noreply\.github\.com)\b'

hits=0
vendored() { [[ $1 == third_party/*/* && $1 != third_party/*/PATCHES.md ]]; }

scan() {   # label [pattern file], then text on stdin
    local label=$1 pf=${2:-$pats} out
    out=$(grep -a -n -i -E -f "$pf" | grep -a -v -i -E "$allow" | cut -c1-200)
    if [[ -n $out ]]; then
        echo "== $label"; echo "$out" | head -50
        hits=$((hits + $(echo "$out" | wc -l)))
    fi
}

files=$( { git ls-files; git ls-files --others --exclude-standard; } | sort -u)
nfiles=0
while IFS= read -r f; do
    [[ -f $f ]] || continue
    nfiles=$((nfiles + 1))
    if vendored "$f"; then scan "file $f" "$bpats" < "$f"; else scan "file $f" < "$f"; fi
    scan "file name $f" <<< "$f"
done <<< "$files"

ncommits=0
if git rev-parse --verify -q HEAD >/dev/null; then
    ncommits=$(git rev-list --all | wc -l)
    if (( SKIP_AUTHORS )); then
        echo "commit authors/committers: not scanned (--skip-authors)"
        logfmt="commit %H%n%n%B"
    else
        logfmt=fuller
        scan "commit authors/committers" < <(git log --all --format='%an <%ae> | %cn <%ce>' | sort -u)
    fi
    scan "git log -p --all" "$bpats" < <(git log --all -p --format="$logfmt")
    scan "git log -p --all (not vendored)" < <(git log --all -p --format="$logfmt" -- . ':(exclude)third_party' \
                                                    ':(glob)third_party/*/PATCHES.md')
    scan "refs" < <(git for-each-ref --format='%(refname)')
fi

echo "scanned $nfiles files, $ncommits commits: $hits hits"
if (( hits )); then echo "FAIL"; exit 1; fi
echo "PASS"

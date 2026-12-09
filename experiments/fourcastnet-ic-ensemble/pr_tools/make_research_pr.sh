#!/usr/bin/env bash
# Build the separate research pull request from the experiment folder.
#
# Run on your Mac, from anywhere:
#   bash make_research_pr.sh ~/cybershuttle-ai4science-foundry
# It copies experiments/fourcastnet-ic-ensemble from branch exp-fcn-ic-ensemble, creates a NEW
# branch from upstream/main (so nothing from PR #48's branch is included), commits the files
# under registry/models/climate/fourcastnet/ic-ensemble-research/, pushes, and opens the PR.
# It refuses to continue while README.md or PR_DESCRIPTION.md still has a pending marker.
set -euo pipefail
# Everything is inside main() so bash reads the whole script before git switches branches.
main() {
  CLONE="${1:?usage: make_research_pr.sh <path to your local clone>}"
  SRC_BRANCH=exp-fcn-ic-ensemble
  NEW_BRANCH=research-fourcastnet-ic-ensemble
  SRC_DIR=experiments/fourcastnet-ic-ensemble
  DEST=registry/models/climate/fourcastnet/ic-ensemble-research
  TMP="$(mktemp -d)"

  cd "$CLONE"
  git fetch --all --prune
  git checkout "$SRC_BRANCH"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "ERROR: uncommitted changes on $SRC_BRANCH. Commit or stash them first." >&2; exit 1
  fi
  if grep -q "RESULTS PENDING\|MANUAL INPUT" "$SRC_DIR/README.md" "$SRC_DIR/pr_tools/PR_DESCRIPTION.md"; then
    echo "ERROR: README.md or PR_DESCRIPTION.md still has a pending marker. Fill it first." >&2; exit 1
  fi
  if [ ! -f "$SRC_DIR/outputs_a6/a6_summary.md" ]; then
    echo "ERROR: $SRC_DIR/outputs_a6/a6_summary.md is missing. Copy the Assignment 6 outputs back first." >&2; exit 1
  fi
  cp "$SRC_DIR/pr_tools/PR_DESCRIPTION.md" "$TMP/PR_DESCRIPTION.md"
  mkdir -p "$TMP/src"
  rsync -a \
    --exclude 'MANUAL_STEPS.md' --exclude 'PRESENTATION_SCRIPT*.md' --exclude 'REPORT.md' \
    --exclude 'report_assets' --exclude 'pr_tools' --exclude '__pycache__' --exclude '*.pyc' \
    --exclude 'ic0_fields.npz' --exclude '.DS_Store' \
    "$SRC_DIR/" "$TMP/src/"

  git checkout -b "$NEW_BRANCH" upstream/main
  mkdir -p "$DEST"
  rsync -a "$TMP/src/" "$DEST/"
  git add "$DEST"
  git status --short | head -40
  du -sh "$DEST"
  git commit -m "Add FourCastNet initial-condition ensemble and Assignment 6 diagnostics research"
  git push -u origin "$NEW_BRANCH"
  gh pr create --repo cyber-shuttle/cybershuttle-ai4science-foundry --base main \
    --head "$(git remote get-url origin | sed -E 's#.*github.com[:/]([^/]+)/.*#\1#'):$NEW_BRANCH" \
    --title "FourCastNet research: initial-condition ensembles and ACC diagnostics (Assignments 5 and 6)" \
    --body-file "$TMP/PR_DESCRIPTION.md"
}
main "$@"
exit $?

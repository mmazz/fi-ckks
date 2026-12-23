#!/bin/bash
# Exports the thesis figures to the lab repo. The data never goes into that repo: it is
# published as a GitHub release asset of fi-ckks, and the Makefile downloads it.
#
#   scripts/export_thesis.sh <thesis dir>          scripts only (Makefile, *.py, utils/)
#   scripts/export_thesis.sh <thesis dir> <tag>    also collapse the results, publish them
#                                                  as release <tag> and pin the thesis to it
#
#   <thesis>/figures/          the part of analysis/ the thesis figures use: anything added
#                              there by hand is deleted on the next export (except img/,
#                              data.mk and numbers.txt, the output of `make numbers`)
#   <thesis>/figures/data.mk   pinned data release + where the Makefile finds it
#   <thesis>/data/             downloaded by make on first use, never committed
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 <thesis dir> [data tag]" >&2; exit 1; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$1"
DEST="$(cd "$1" && pwd)"
TAG="${2:-}"

# Only what the thesis targets (ch1, ch2, ev, nn, explore, numbers) run or import. The rest
# of analysis/ (collapse, check_results, flat_curve, register_map_compare, utils/collapse,
# utils/config, utils/sites) only runs in fi-ckks. --delete-excluded removes files an older
# export left behind; P protects the figures and the data pin.
KEEP=(Makefile requirements.txt bit_curve.py encode_shift.py step_heatmap.py register_map.py utils/sites.py limb_curve.py
      nn_sdc_curve.py build_ml_dataset.py utils/__init__.py utils/results.py slot_share.py register_map_compare.py
      master_curve.py thesis_numbers.py analytic_baseline.py theory_check.py nn_table.py nn_profile.py p_sdc.py
  )
filters=(--filter='P /img/' --filter='P /data.mk' --filter='P /numbers.txt' --include='/utils/')
for f in "${KEEP[@]}"; do filters+=(--include="/$f"); done
rsync -a --delete-excluded "${filters[@]}" --exclude='*' "$ROOT/analysis/" "$DEST/figures/"

if [ -n "$TAG" ]; then
    if (cd "$ROOT" && gh release view "$TAG" >/dev/null 2>&1); then
        # Already published (e.g. the thesis dir was recreated): only pin it again. A release
        # is never overwritten; new data needs a new tag.
        echo "release $TAG already exists: pinning it, nothing is collapsed or published"
    else
        # The release tag points at HEAD: uncommitted code would not be reproducible from it.
        git -C "$ROOT" diff --quiet HEAD || { echo "commit fi-ckks first" >&2; exit 1; }
        git -C "$ROOT" fetch -q
        [ -n "$(git -C "$ROOT" branch -r --contains HEAD)" ] \
            || { echo "push fi-ckks first: the release tag points at HEAD" >&2; exit 1; }
        STAGE="$ROOT/export"                               # gitignored in fi-ckks

        # The collapse only rewrites an experiment when its SET of campaigns changes, not when
        # the code that computes its columns changes. Rebuild everything if that code changed.
        CODE_HASH="$(cat "$ROOT/analysis/utils/collapse.py" "$ROOT/analysis/utils/results.py" \
                     | sha1sum | cut -d' ' -f1)"
        for pair in client:results_client server:results_server nn:results_NN burst:results_burst; do
            name="${pair%%:*}"; raw="$ROOT/${pair#*:}"; out="$STAGE/data/$name"
            [ -d "$raw" ] || { echo "skip $raw (missing)"; continue; }
            # Only a header line: nothing finished yet (e.g. the NN campaigns are still running).
            [ "$(wc -l < "$raw/campaigns_end.csv" 2>/dev/null || echo 0)" -gt 1 ] \
                || { echo "skip $raw (no finished campaigns)"; continue; }
            force=""
            [ "$(cat "$out/COLLAPSE_CODE" 2>/dev/null || true)" = "$CODE_HASH" ] || force="--force"
            python3 "$ROOT/analysis/collapse.py" "$raw" --out "$out" $force
            echo "$CODE_HASH" > "$out/COLLAPSE_CODE"
        done
        # Coefficient 0 of the NN logit. Published raw, not collapsed: nn_coeff0.py needs one
        # row per injection (misclassified AND undetected cannot be recovered from the means).
        # The numbers in the thesis come from the repeated run.
        COEFF0="$ROOT/results_NN_coeff0"
        [ -s "$COEFF0/campaigns_end.csv" ] || { echo "missing $COEFF0" >&2; exit 1; }
        mkdir -p "$STAGE/data/nn_coeff0"
        rsync -a --delete --delete-excluded --include='/campaigns_*.csv' --include='/data/' \
            --include='/data/*.csv.gz' --exclude='*' "$COEFF0/" "$STAGE/data/nn_coeff0/"
        git -C "$ROOT" rev-parse HEAD > "$STAGE/data/VERSION"

        TARBALL="$STAGE/thesis-data.tar.gz"
        rm -f "$TARBALL"
        tar -czf "$TARBALL" --exclude=COLLAPSE_CODE -C "$STAGE/data" .
        (cd "$ROOT" && gh release create "$TAG" "$TARBALL" --target "$(git rev-parse HEAD)" \
            --title "Thesis data $TAG" --notes "Collapsed results for the thesis figures.")
    fi
    REPO="$(cd "$ROOT" && gh repo view --json nameWithOwner -q .nameWithOwner)"

    cat > "$DEST/figures/data.mk" <<MK
# Written by fi-ckks/scripts/export_thesis.sh. The Makefile downloads this release into
# ../data the first time it plots, and again whenever DATA_TAG changes.
DATA_TAG = $TAG
DATA_URL = https://github.com/$REPO/releases/download/$TAG/thesis-data.tar.gz
RES1     = ../data/client
RES2     = ../data/server
RES_NN   = ../data/nn
RES_BURST = ../data/burst
MK
fi

[ -f "$DEST/figures/data.mk" ] || echo "WARNING: no data.mk yet: run once with a tag"
echo "exported fi-ckks $(git -C "$ROOT" rev-parse --short HEAD) -> $DEST/figures" \
     "(data: $(sed -n 's/^DATA_TAG = //p' "$DEST/figures/data.mk" 2>/dev/null || echo none))"

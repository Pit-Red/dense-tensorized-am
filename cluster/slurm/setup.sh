#!/bin/bash
# One-time setup on a login node, from the repository root:
#
#     bash cluster/slurm/setup.sh
#
# 1. creates results/ and logs/, in DTAM_STORAGE if set (linked into the
#    repository; existing folders are moved there first),
# 2. builds the Python runtime (see env.sh): a venv, or a container image
#    built by the site's `site_build_container` hook (site.sh),
# 3. downloads MNIST and Fashion-MNIST into data/ (compute nodes then never
#    touch the network),
# 4. runs the cluster tests inside the runtime as a smoke check.
# Safe to rerun: every step skips what already exists. FORCE=1 rebuilds the
# runtime.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/slurm/env.sh

echo "== storage: ${DTAM_STORAGE:-in the repository}"
for name in results logs; do
    if [[ -z "$DTAM_STORAGE" ]]; then
        mkdir -p "$name"
        echo "  $name/ in $(pwd)"
        continue
    fi
    mkdir -p "$DTAM_STORAGE"
    if [[ -L "$name" ]]; then
        :
    elif [[ -e "$name" ]]; then
        # Move an existing folder, unless the storage already holds one: then
        # which to keep is the user's call.
        if [[ -n "$(ls -A "$DTAM_STORAGE/$name" 2>/dev/null)" ]]; then
            echo "  both $name/ and $DTAM_STORAGE/$name hold files: merge" \
                 "them into the latter, delete $name/, then rerun" >&2
            exit 1
        fi
        echo "  moving $name/ ($(find "$name" | wc -l) files) to $DTAM_STORAGE"
        rmdir "$DTAM_STORAGE/$name" 2>/dev/null || true
        mv "$name" "$DTAM_STORAGE/$name"
        ln -s "$DTAM_STORAGE/$name" "$name"
    else
        mkdir -p "$DTAM_STORAGE/$name"
        ln -s "$DTAM_STORAGE/$name" "$name"
    fi
    echo "  $name -> $(readlink "$name")"
done

echo "== runtime: $DTAM_RUNTIME"
if [[ "$DTAM_RUNTIME" == "container" ]]; then
    if [[ -f "$DTAM_SIF" && -z "${FORCE:-}" ]]; then
        echo "  $DTAM_SIF exists (FORCE=1 to rebuild)"
    elif declare -F site_build_container > /dev/null; then
        mkdir -p "$(dirname "$DTAM_SIF")"
        # Builds the image at $DTAM_SIF from cluster/slurm/environment.yml.
        site_build_container
    else
        echo "  no image at $DTAM_SIF: build one from" \
             "cluster/slurm/environment.yml, or define site_build_container" \
             "in cluster/slurm/site.sh" >&2
        exit 1
    fi
else
    if [[ -x "$DTAM_VENV/bin/python" && -z "${FORCE:-}" ]]; then
        echo "  $DTAM_VENV exists (FORCE=1 to rebuild)"
    else
        python3 -m venv "$DTAM_VENV"
        "$DTAM_VENV/bin/pip" install --upgrade pip
        "$DTAM_VENV/bin/pip" install -r requirements.txt \
            --extra-index-url https://download.pytorch.org/whl/cpu
    fi
fi

echo "== datasets"
run_py - <<'EOF'
from src.patterns.mnist import load_mnist
for dataset in ("mnist", "fashion_mnist"):
    for split in ("train", "test"):
        images, _ = load_mnist(split=split, dataset=dataset)
        print(f"  {dataset} {split}: {len(images)} images")
EOF

echo "== smoke test"
run_py -m pytest -q -p no:cacheprovider tests/cluster tests/test_dynamics_base.py

echo "setup done. Next: bash cluster/slurm/submit.sh configs/<name>.yaml"

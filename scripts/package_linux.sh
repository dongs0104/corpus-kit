#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) == "Linux x86_64" ]]
version=${1:?pass a tag such as v0.1.0}
[[ $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
export CARGO_PROFILE_RELEASE_STRIP=symbols
export RUSTFLAGS="-C target-cpu=x86-64 --remap-path-prefix=$HOME=/build"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
name=corpus-kit-linux-x86_64
pkg="$work/$name"
mkdir -p "$pkg" dist
for binary in tierdata-rs pt-tok; do
    grep -Fqx "version = \"${version#v}\"" "$binary/Cargo.toml"
    cargo build --locked --release --manifest-path "$binary/Cargo.toml"
    install -m755 "$CARGO_TARGET_DIR/release/$binary" "$pkg/"
done
install -m755 scripts/corpus-kit tierdata-rs/scripts/dedup_multinode.sh "$pkg/"
cp LICENSE NOTICE "$pkg/"
mkdir -p "$pkg/python/corpus_mix"
cp python/corpus_mix/*.py "$pkg/python/corpus_mix/"
cp python/{requirements-mix.txt,pt_tokenize.py} "$pkg/python/"
cp docs/mixer.md "$pkg/MIXER.md"
cp docs/pipeline.md "$pkg/PIPELINE.md"
mkdir -p "$pkg/examples/data"
cp examples/pipeline{.yaml,-eval.jsonl} "$pkg/examples/"
cp examples/data/sample.parquet "$pkg/examples/data/"
cp docs/experiments.md "$pkg/EXPERIMENTS.md"
cp examples/canary_events.jsonl "$pkg/"
"$pkg/corpus-kit" experiments export --help >/dev/null
"$pkg/corpus-kit" mix index --help >/dev/null
"$pkg/corpus-kit" mix route --help >/dev/null
cp docs/profiles.md "$pkg/PROFILES.md"
cp examples/compare_profiles.py "$pkg/"
"$pkg/corpus-kit" dedup --help >/dev/null
"$pkg/corpus-kit" profiles >/dev/null
"$pkg/corpus-kit" tokenizer --help >/dev/null
cp examples/mix_demo.py "$pkg/"
cp python/requirements.txt "$pkg/python/"
cp docs/binaries.md "$pkg/GUIDE.md"
cp examples/data/sample.parquet "$pkg/"
echo "Corpus Kit $version" > "$pkg/VERSION"
python3 scripts/release_licenses.py "$pkg/licenses"
"$pkg/corpus-kit" --version
"$pkg/corpus-kit" dedup all --sources "demo=$pkg/sample.parquet" --run "$work/demo" --threads 2 --partitions 4
test -s "$work/demo/summary.json"
"$pkg/corpus-kit" multinode check --run "$work/demo" --hosts localhost
tar -C "$work" --mode='u+rwX,go+rX,go-w' --owner=0 --group=0 --numeric-owner -czf "dist/$name.tar.gz" "$name"
(cd dist && sha256sum "$name.tar.gz" > SHA256SUMS)

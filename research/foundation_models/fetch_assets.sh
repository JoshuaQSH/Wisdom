#!/usr/bin/env bash
# Use public, pinned assets only. Existing verified files are reused.
set -euo pipefail
test "$(git branch --show-current)" = extension/wisdom-foundation
root="$PWD/models_info/saved_models/foundation"
receipt="$PWD/results/foundation_models/assets"
mkdir -p "$root"/{qwen3-0.6b,qwen3-plt,pretrained-sae,vit-b-16} "$receipt"

check() {
  printf '%s  %s\n' "$1" "$2" | sha256sum -c --status
}
fetch() {
  local url=$1 dest=$2 digest=${3:-}
  if [[ -s "$dest" ]]; then
    if [[ -n "$digest" ]]; then check "$digest" "$dest"; fi
    return
  fi
  curl --fail --location --silent --show-error --retry 1 --connect-timeout 20 --max-time 900 \
    "$url" -o "$dest.part"
  if [[ -n "$digest" ]]; then check "$digest" "$dest.part"; fi
  mv "$dest.part" "$dest"
}
export -f check fetch
qwen=c1899de289a04d12100db370d81485cdf75e47ca
public=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$qwen
for name in LICENSE config.json generation_config.json tokenizer.json tokenizer_config.json; do
  fetch "$public/$name" "$root/qwen3-0.6b/$name"
done
fetch "$public/model.safetensors?download=true" "$root/qwen3-0.6b/model.safetensors" \
  f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b

repo=mwhanna/qwen3-0.6b-transcoders-lowl0
rev=f28e5268fa1f3f685e028a8ba64a553e862dc7c3
export plt_url="https://huggingface.co/$repo/resolve/$rev" plt_dir="$root/qwen3-plt"
fetch "https://huggingface.co/api/models/$repo/revision/$rev?blobs=true" "$receipt/transcoder-release.json"
jq -er '.siblings[] | select(.rfilename | test("^layer_[0-9]+.safetensors$")) |
    [.rfilename,.lfs.sha256] | @tsv' "$receipt/transcoder-release.json" > "$receipt/transcoder-shas.tsv"
test "$(wc -l < "$receipt/transcoder-shas.tsv")" -eq 28
fetch "$plt_url/config.yaml" "$plt_dir/config.yaml"
xargs -n2 -P4 bash -c 'set -eu; fetch "$plt_url/$0?download=true" "$plt_dir/$0" "$1"' < "$receipt/transcoder-shas.tsv"

release=https://huggingface.co/gzxiong/sae-qwen3-0.6b/resolve/6398f8d9551739564a5ec3a90df29aabe90871bc
fetch "$release/README.md" "$root/pretrained-sae/README.md"
fetch "$release/layers.14/cfg.json" "$root/pretrained-sae/cfg.json"
fetch "$release/layers.14/sae.safetensors?download=true" "$root/pretrained-sae/sae.safetensors" \
  3241f4756af584e94c178a886dc25997c160cb0c49faa6d5c1244e4f754dc9ca
fetch https://download.pytorch.org/models/vit_b_16-c867db91.pth "$root/vit-b-16/vit_b_16-c867db91.pth" \
  c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9

cache="$root/hf/hub/models--Qwen--Qwen3-0.6B"
mkdir -p "$cache"/{snapshots,refs}
if [[ ! -e "$cache/snapshots/$qwen" ]]; then
  ln -s "$root/qwen3-0.6b" "$cache/snapshots/$qwen"
fi
test -s "$cache/snapshots/$qwen/model.safetensors"
if [[ -s "$cache/refs/main" ]]; then
  test "$(cat "$cache/refs/main")" = "$qwen"
else
  printf '%s' "$qwen" > "$cache/refs/main"
fi
printf '%s\n' 'Verified the pinned Qwen, PLT, pretrained SAE and ViT checkpoint hashes.'

#!/usr/bin/env bash
set -euo pipefail
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
deps_dir="$project_dir/.deps"
vendor_dir="$project_dir/vendor"
diffusers_commit=f37ab93e621d5ce206c9662e8291ca8b67d9c555
transformers_commit=2eaaa20ac8aca4c7b0fa9bc36919a82a7d72449d
peft_version=0.18.0
mkdir -p "$deps_dir" "$vendor_dir"

checkout_commit() {
  local repository=$1 destination=$2 commit=$3
  if [[ ! -d "$destination/.git" ]]; then git clone --depth 1 "$repository" "$destination"; fi
  git -C "$destination" fetch --depth 1 origin "$commit"
  git -C "$destination" checkout --detach "$commit"
  [[ "$(git -C "$destination" rev-parse HEAD)" == "$commit" ]]
}

checkout_commit https://github.com/huggingface/diffusers.git "$vendor_dir/diffusers" "$diffusers_commit"
checkout_commit https://github.com/huggingface/transformers.git "$vendor_dir/transformers" "$transformers_commit"
python3 -m pip install --target "$deps_dir" --upgrade --no-deps "$vendor_dir/diffusers" "$vendor_dir/transformers"
python3 -m pip install --target "$deps_dir" --upgrade -r "$project_dir/requirements-project.txt"
python3 -m pip install --target "$deps_dir" --upgrade --no-deps "peft==$peft_version"

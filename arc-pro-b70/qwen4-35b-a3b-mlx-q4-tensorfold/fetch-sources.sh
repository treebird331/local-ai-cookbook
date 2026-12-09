#!/usr/bin/env bash
# Fetch the TensorFold B70 build inputs without sudo (2026-12-08): Zig, TensorFold at a pinned commit, xgrammar v0.2.8
# (libtfgrammar, needed for tool_choice=required), and oneDNN's nGEN headers. The Intel 26.40 user-space stack is
# unpacked separately (~/.local/opt/intel-cr-26.40.40196.8). Tools land in ~/.local/opt, sources in $B70_DIR/src.
set -euo pipefail
B70_DIR="${B70_DIR:-$HOME/b70-tensorfold}"
OPT=$HOME/.local/opt; SRC="$B70_DIR/src"; DL="$B70_DIR/vendor"
ZIG_VER=0.17.0                                           # build.zig.zon minimum; the PRs' receipts used 0.17.0
TF_SHA=8024fd45f8a7cc12c8b8690f97bc1d4162dcf966          # main 2026-12-08; no XPU source change since the DFlash2 merge
TF_DFLASH2_MERGE=4f660c380babd32316f859ad1a8f694f1b102ec7
ONEDNN=v3.14.2                                           # TensorFold pins no nGEN version; latest oneDNN release
mkdir -p "$OPT" "$SRC" "$DL"

fetch_zig() {
  [ -x "$OPT/zig-$ZIG_VER/zig" ] && { "$OPT/zig-$ZIG_VER/zig" version; return; }
  # ziglang.org is slow; community mirrors serve the same file. The sha256 always comes from ziglang.org's index.
  curl -fsS https://ziglang.org/download/index.json -o "$DL/zig-index.json"
  local sum f=zig-x86_64-linux-$ZIG_VER.tar.xz
  sum=$(jq -r --arg v $ZIG_VER '.[$v]["x86_64-linux"].shasum' "$DL/zig-index.json")
  for m in https://ziglang.freetls.fastly.net https://pkg.hexops.org/zig https://zigmirror.hryx.net/zig \
           https://zig.linus.dev/zig https://pkg.earth/zig "https://ziglang.org/download/$ZIG_VER"; do
    if curl -fsSL --max-time 600 "$m/$f" -o "$DL/$f" && echo "$sum  $DL/$f" | sha256sum -c --quiet -; then
      echo "zig from $m: sha256 ok"; break
    fi
    echo "zig mirror failed: $m"; rm -f "$DL/$f"
  done
  [ -f "$DL/$f" ] || { echo "zig: every mirror failed"; return 1; }
  mkdir -p "$OPT/zig-$ZIG_VER" && tar -xJf "$DL/$f" -C "$OPT/zig-$ZIG_VER" --strip-components=1
  "$OPT/zig-$ZIG_VER/zig" version
}

fetch_tensorfold() {
  [ -d "$SRC/TensorFold/.git" ] || git clone -q --filter=blob:none https://github.com/ashhart/TensorFold.git "$SRC/TensorFold"
  git -C "$SRC/TensorFold" -c advice.detachedHead=false checkout -q --detach "$TF_SHA"
  git -C "$SRC/TensorFold" merge-base --is-ancestor "$TF_DFLASH2_MERGE" HEAD && echo "TensorFold: DFlash2 merge is an ancestor"
  if [ -f "$SRC/TensorFold/.gitmodules" ]; then git -C "$SRC/TensorFold" submodule update --init --recursive -q; fi
  git -C "$SRC/TensorFold" log -1 --format='TensorFold HEAD %H %cI %s'
}

fetch_xgrammar() {
  [ -d "$SRC/xgrammar/.git" ] || git clone -q --branch v0.2.8 --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/mlc-ai/xgrammar "$SRC/xgrammar"
  echo "xgrammar $(git -C "$SRC/xgrammar" describe --tags)"
}

fetch_ngen() {
  [ -f "$SRC/ngen/ngen.hpp" ] && { echo "ngen present"; return; }
  gh release download "$ONEDNN" -R uxlfoundation/oneDNN --archive=tar.gz -D "$DL" --clobber
  local arc d hdr
  arc=$(ls "$DL"/oneDNN-*.tar.gz | head -1); sha256sum "$arc" > "$arc.sha256"
  d=$(mktemp -d "$DL/onednn.XXXX"); tar -xzf "$arc" -C "$d"
  hdr=$(find "$d" -name ngen.hpp | head -1); [ -n "$hdr" ] || { echo "ngen.hpp not found"; return 1; }
  rm -rf "$SRC/ngen"; cp -a "$(dirname "$hdr")" "$SRC/ngen"; rm -rf "$d"
  echo "ngen from ${hdr#"$d"/}"
}

fetch_zig > "$DL/.zig.log" 2>&1 & z=$!
fetch_tensorfold > "$DL/.tensorfold.log" 2>&1 & t=$!
fetch_xgrammar > "$DL/.xgrammar.log" 2>&1 & x=$!
fetch_ngen > "$DL/.ngen.log" 2>&1 & n=$!
rc=0
for p in "$z:zig" "$t:tensorfold" "$x:xgrammar" "$n:ngen"; do
  if wait "${p%%:*}"; then echo "== ${p#*:}: ok"; else echo "== ${p#*:}: FAILED"; rc=1; fi
  cat "$DL/.${p#*:}.log" 2>/dev/null | tail -4 | sed 's/^/   /'
done
exit $rc

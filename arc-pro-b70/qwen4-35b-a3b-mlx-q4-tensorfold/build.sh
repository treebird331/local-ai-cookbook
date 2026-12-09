#!/usr/bin/env bash
# Build TensorFold for the Arc B70 (no card needed): the OpenAI server, the standalone Flash Next runner and the
# grammar library (tool_choice=required, JSON schema). Then the host-only test suites the recipe PRs ran.
# Usage: build.sh [--no-tests]      Log: $B70_DIR/logs/build.log (caller redirects)
set -euo pipefail
B="${B70_DIR:-$HOME/b70-tensorfold}"
Z="${ZIG:-$HOME/.local/opt/zig-0.17.0/zig}"
TF=${TF_DIR:-$B/src/TensorFold}   # TF_DIR: another checkout (the pre-refusal DFlash2 worktree)
FLAGS=(-Doptimize=ReleaseFast "-Dngen-include=$B/src/ngen" "-Docloc=$B/bin/ocloc" -Dxpu-device=bmg)
cd "$TF"
echo "== TensorFold $(git rev-parse HEAD) zig $($Z version) ocloc $("$B/bin/ocloc" --version 2>&1 | head -1)"

t0=$(date +%s)
nice -n 10 "$Z" build xpu-native xpu-flashnext "${FLAGS[@]}"
echo "== xpu-native + xpu-flashnext: $(( $(date +%s) - t0 )) s"

t0=$(date +%s)
nice -n 10 "$Z" build grammar -Doptimize=ReleaseFast "-Dxgrammar=$B/src/xgrammar"
mkdir -p zig-out/xpu/lib && cp zig-out/native/lib/libtfgrammar.so zig-out/xpu/lib/   # the XPU server looks next to itself
echo "== grammar: $(( $(date +%s) - t0 )) s"

ls -la zig-out/xpu/bin/ zig-out/xpu/lib/ zig-out/bin/ 2>/dev/null | grep -vE '^total|^d'
sha256sum zig-out/xpu/bin/tensorfold-native zig-out/xpu/lib/libtfgrammar.so > "$B/logs/build-$(basename "$TF").sha256" || true

[ "${1:-}" = "--no-tests" ] && exit 0
t0=$(date +%s)
nice -n 10 "$Z" build test-flashnext-xpu-host test-environment-host test-gradient-serving test-draft-xpu-host "${FLAGS[@]}"
echo "== host tests PASS: $(( $(date +%s) - t0 )) s"

#!/usr/bin/env bash
# Assemble a self-contained ROCm user-mode runtime next to a HIP build, so the
# binaries run on a host without /opt/rocm (this host has none: today the only
# way to run a HIP build is `distrobox enter steambox`).
#
#   bundle_rocm.sh OUT_DIR [BIN_DIR] [--arch gfx1152] [--check]
#
# OUT_DIR/lib      the runtime .so set (closure of libggml-hip.so) + rocblas
#                  Tensile assets trimmed to --arch
# OUT_DIR/run.sh   wrapper that sets LD_LIBRARY_PATH for BIN_DIR
# OUT_DIR/info.txt ROCm version, arch, file count, size - record it with the tag
#
# Only user-mode pieces are bundled. The kernel driver (amdgpu/KFD) is the
# host's, exactly as it is for the container. Builds still need the container
# (the full toolkit is 18 GB); rocprofv3 still needs it too (own stack).
set -u
ROOT=${ROOT:-/var/home/fine/llama-swap/bench/direct}
BIN_DIR=${BIN_DIR:-$ROOT/src/llama-igpu/build/bin}
OUT=${1:-$ROOT/dist/rocm}
ARCH=${ARCH:-gfx1152}
[ -n "${2:-}" ] && BIN_DIR=$2

die() { echo "bundle_rocm: $*" >&2; exit 2; }
IN_RUNTIME=(-d /opt/rocm)
[ -f "$BIN_DIR/libggml-hip.so" ] || die "no libggml-hip.so in $BIN_DIR"
HOST_LIB=$(readlink -f "$BIN_DIR/libggml-hip.so")

mkdir -p "$OUT/lib"

# 1. closure: ldd of the HIP backend, two levels, keeping only /opt/rocm paths.
#    glibc / libstdc++ / libdrm stay the host's (they are ABI-stable and present).
distrobox enter steambox -- bash -lc "
set -e
L=/opt/rocm/lib
ldd '$HOST_LIB' | awk '/=> \//{print \$3}' | sort -u > /tmp/deps1
while read -r f; do ldd \"\$f\" 2>/dev/null | awk '/=> \//{print \$3}'; done < /tmp/deps1 | sort -u >> /tmp/deps1
sort -u /tmp/deps1 | grep '^/opt/rocm/' > /tmp/deps2 || true
echo \"closure: \$(wc -l < /tmp/deps2) files under /opt/rocm\"
# copy each soname (ldd's path, a symlink) as a real file, keeping the soname
while read -r f; do cp -L \"\$f\" '$OUT/lib/'\$(basename \"\$f\"); done < /tmp/deps2
# rocblas Tensile kernels: this arch only (untrimmed the directory is 878 MB for
# 4149 files; gfx1152 alone is 150 files / 19 MB)
mkdir -p '$OUT/lib/rocblas/library'
cp -L \$L/rocblas/library/*$ARCH* '$OUT/lib/rocblas/library/' 2>/dev/null || true
for f in \$L/rocblas/library/*; do
    case \"\$(basename \"\$f\")\" in *gfx*) ;; *) cp -L \"\$f\" '$OUT/lib/rocblas/library/' 2>/dev/null || true;; esac
done
"
[ $? -eq 0 ] || die "closure copy failed (is the container up?)"

# 2. record what this bundle is
rocver=$(distrobox enter steambox -- bash -lc 'cat /opt/rocm/.info/version 2>/dev/null || command -v rocminfo >/dev/null && rocminfo 2>/dev/null | grep -m1 -oE "ROCm [0-9.]+" | cut -d" " -f2 || echo unknown')
{
    echo "# generated $(date -Is) by bench/bundle_rocm.sh"
    echo "rocm=$rocver arch=$ARCH"
    echo "files=$(find "$OUT/lib" -type f | wc -l) size=$(du -sh "$OUT/lib" | cut -f1)"
    echo "bins=$BIN_DIR"
} >"$OUT/info.txt"
cat "$OUT/info.txt"

# 3. wrapper: LD_LIBRARY_PATH, not RPATH - one file, no patchelf dependency
cat >"$OUT/run.sh" <<WRAP
#!/usr/bin/env bash
# run a binary from this bundle without any ROCm install on the host
export LD_LIBRARY_PATH="$OUT/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "\$@"
WRAP
chmod +x "$OUT/run.sh"

# 4. validate in an empty environment: if this prints ROCm0 without the
#    container, the bundle is complete (a missing .so fails loudly here)
if [ "${1:-}" != "--check" ]; then
    echo "--- validation: --list-devices under env -i"
    env -i HOME="$HOME" PATH=/usr/bin:/bin "$OUT/run.sh" "$BIN_DIR/llama-bench" --list-devices 2>&1 | head -8
fi

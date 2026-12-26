#!/bin/sh
# R91's comparison app (stock llama.cpp against campaign 1's shipped Vollie): APK, BUILD file and SHA256SUMS.
# usage: tools/cmp_build_app.sh <app copy> <2.3.0+45 lib/arm64-v8a> <kit r28-stock APK>
#   <app copy>: app 2.3.0+45 + patches/app-c2/0001..0014 + patches/app-cmp/0001 (e.g. lab/app-cmp)
#   TEST=1: gate waits of 6 s instead of 90 s (--dart-define=VOLLIE_CMP_TEST=true), APK into <OUT>/test
# out: OUT (default lab/dist-cmp). No library is compiled here: all are taken as they are and checked by sha256.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd); APP=$(cd "$1" && pwd); V1=$(cd "$2" && pwd); STOCK=$3; O=${OUT:-$R/lab/dist-cmp}
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
want() { [ "$(sha "$1")" = "$2" ] || { echo "wrong sha256: $1"; exit 1; }; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
want "$STOCK" "$(sed -n 's/^apk .* sha256 //p' "$R/lab/dist-c2/BUILD-r28-stock.txt")"
unzip -q "$STOCK" 'lib/arm64-v8a/*' -d "$T"; S=$T/lib/arm64-v8a
L=libllama.so; C=libggml-cpu-android_armv8.2_2.so
want "$V1/$L" d2dfa639b8be98b02b8644eab2639c5ebea5c270300f70d71acafa87f5cd2508
want "$V1/$C" 195bed88cd12d530de61696b79befcd824e9fcfe3bcd3bfe6021d5b4d71a7f54
want "$S/$L" de2ccec771c869b15f237e66112830fe43c2391eae807522ee58c0620c45cb8c
want "$S/$C" 604e0f69c12b5972dd2ba46f1b24fd462f6cf9e4fefe6041afcff45b4d68cd0d

J=$APP/android/app/src/main/jniLibs/arm64-v8a; B=$APP/third_party/llamadart/third_party/bin/android-arm64
cp "$V1/$L" "$J/libllama_rt_vollie1.so"; cp "$V1/$C" "$J/libggml_cpu_rt_vollie1.so"
cp "$S/$L" "$J/libllama_rt_stock.so"; cp "$S/$C" "$J/libggml_cpu_rt_stock.so"
cp "$S/$L" "$B/$L"; cp "$S/$C" "$J/$C" # standard names: only there because the bundle needs them; never mapped

V=$(sed -n 's/^version: //p' "$APP/pubspec.yaml")
grep -q "static const app = '$V';" "$APP/lib/research.dart" || { echo "pubspec version $V != Research.app"; exit 2; }
python3 -I - "$APP/assets/kit_build.json" "$V" "$R/patches/app-cmp/0001-r91-comparison.patch" "$J" <<'PY'
import hashlib, json, os, sys
out, v, patch, j = sys.argv[1:]
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
def rt(n, source): return {**{k: {'file': f, 'sha256': sha(f'{j}/{f}')} for k, f in
    (('llama', f'libllama_rt_{n}.so'), ('cpu', f'libggml_cpu_rt_{n}.so'))}, 'source': source}
json.dump({'kit': 'r91', 'app': v, 'llama_cpp': '620d2225cc436ab0b001e3200e590e3b286ef9ab',
  'app_patch_sha256': sha(patch) if os.path.exists(patch) else None,
  'runtimes': {'stock': rt('stock', 'kit r28-stock APK: 620d2225c, no patch'),
               'vollie1': rt('vollie1', 'app 2.3.0+45 bundle: 620d2225c + patches/llama.cpp 0001-0003')}},
  open(out, 'w'), indent=1)
PY
# built in a temporary copy: Flutter writes the build folder's path into libapp.so
rsync -a --exclude build --exclude .dart_tool --exclude .gradle --exclude .kotlin "$APP/" "$T/app/"
(cd "$T/app" && flutter pub get --offline --enforce-lockfile >/dev/null &&
  LLAMADART_ALLOW_LEGACY_LOCAL_BUNDLES=1 flutter build apk --release ${TEST:+--dart-define=VOLLIE_CMP_TEST=true})
A=$T/app/build/app/outputs/flutter-apk/app-release.apk; unzip -q "$A" 'lib/*' 'assets/flutter_assets/assets/*' -d "$T/apk"; P=$T/apk/lib/arm64-v8a
for rt in stock vollie1; do for l in libllama_rt_$rt.so libggml_cpu_rt_$rt.so; do cmp "$P/$l" "$J/$l"; done; done
# everything the two runtimes share must be 2.3.0+45's own
for l in libggml.so libggml-base.so libllama-common.so libllamadart.so; do cmp "$P/$l" "$V1/$l"; done
cmp "$T/apk/assets/flutter_assets/assets/kit_build.json" "$APP/assets/kit_build.json"
! strings -a "$P/libapp.so" | grep -F "$HOME" || { echo "private path in libapp.so"; exit 1; }
[ -z "${TEST:-}" ] || O=$O/test
mkdir -p "$O"; N=vollie-vs-stock-$V-r91.apk; cp "$A" "$O/$N"
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}; BT=$(ls -d "$SDK"/build-tools/* | tail -1)
{ echo "apk $N $(wc -c < "$A" | tr -d ' ') B sha256 $(sha "$A")${TEST:+ TEST BUILD}"
  "$BT/aapt2" dump badging "$A" | grep -E "^package|^application-label:"
  "$BT/apksigner" verify --print-certs "$A" | grep "SHA-256" | head -1
  cat "$APP/assets/kit_build.json"; echo
  (cd "$P" && shasum -a 256 *.so); } > "$O/BUILD-r91.txt"
(cd "$O" && shasum -a 256 "$N" BUILD-r91.txt > SHA256SUMS)
cat "$O/BUILD-r91.txt"

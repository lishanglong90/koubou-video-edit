#!/usr/bin/env bash
# 检查系统里的工具，下载模型和乐器录音。仓库里不带这些文件，都从各自的官方发布页下，下完核对校验和。
#
#   bash setup.sh                 全装
#   bash setup.sh --no-cover      不要封面抠图模型（省 171 MB）
#   bash setup.sh --no-music      不要乐器录音（省 187 MB）
#   bash setup.sh --sensevoice    多装一个听写模型，用来对照（多 230 MB）
#
# 默认放在 ~/.cache/koubou-video-edit。要换地方，先设环境变量 KOUBOU_HOME。
set -euo pipefail
export ORT_DISABLE_TELEMETRY=1 # onnxruntime 默认会往微软发使用统计，关掉

cover=1 music=1 sensevoice=0
for arg in "$@"; do
  case "$arg" in
    --no-cover) cover=0 ;;
    --no-music) music=0 ;;
    --sensevoice) sensevoice=1 ;;
    *) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
  esac
done

home="${KOUBOU_HOME:-$HOME/.cache/koubou-video-edit}"
models="$home/models"
mkdir -p "$models"

# ---- 系统里要有的 ----
missing=""
for tool in python3 ffmpeg ffprobe fc-match git curl tar bzip2; do
  command -v "$tool" >/dev/null || missing="$missing $tool"
done
[ -z "$missing" ] || { echo "系统里缺：${missing}。Ubuntu、Debian 上：sudo apt-get install ffmpeg fontconfig git curl bzip2"; exit 1; }
filters="$(ffmpeg -hide_banner -filters 2>/dev/null)" encoders="$(ffmpeg -hide_banner -encoders 2>/dev/null)"
[[ "$filters" == *" ass "* ]] || { echo "这个 ffmpeg 没带 libass，烧不了字幕，换一个带的。"; exit 1; }
[[ "$encoders" == *libx264* ]] || { echo "这个 ffmpeg 没带 libx264，换一个带的。"; exit 1; }
for weight in Bold Black; do
  [[ "$(fc-match -f '%{family}|%{style}' "Noto Sans CJK SC:style=$weight")" == *"Noto Sans CJK SC"*"|"*"$weight"* ]] ||
    { echo "没装字体 Noto Sans CJK SC 的 $weight 粗细。Ubuntu、Debian 上装 fonts-noto-cjk 和 fonts-noto-cjk-extra。"; exit 1; }
done

digest() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

verify() { # 文件 校验和
  [ "$(digest "$1")" = "$2" ] || { echo "校验和对不上，删掉重来：$1"; rm -f "$1"; exit 1; }
}

fetch() { # 地址 文件 校验和
  [ -f "$2" ] || { echo "下载 $(basename "$2")"; curl -fL --retry 3 -sS -o "$2.part" "$1"; mv "$2.part" "$2"; }
  verify "$2" "$3"
}

speech_model() { # 名字 模型校验和
  local url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$1.tar.bz2"
  if [ ! -f "$models/$1/model.int8.onnx" ]; then
    echo "下载 $1"
    curl -fL --retry 3 -sS -o "$models/$1.tar.bz2" "$url"
    tar -xjf "$models/$1.tar.bz2" -C "$models"
    rm "$models/$1.tar.bz2"
  fi
  verify "$models/$1/model.int8.onnx" "$2"
}

# ---- 降噪、听写 ----
release="https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) build=x86_64-unknown-linux-musl sum=70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da ;;
  Linux-aarch64) build=aarch64-unknown-linux-gnu sum=14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166 ;;
  Darwin-arm64) build=aarch64-apple-darwin sum=4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081 ;;
  Darwin-x86_64) build=x86_64-apple-darwin sum=d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f ;;
  *) echo "DeepFilterNet 没有给 $(uname -s) $(uname -m) 的现成程序，降噪要自己想办法。"; exit 1 ;;
esac
fetch "$release-$build" "$models/deep-filter" "$sum"
chmod +x "$models/deep-filter"
fetch https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx \
  "$models/silero_vad.onnx" 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6
speech_model sherpa-onnx-paraformer-zh-2023-09-14 f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945
if [ "$sensevoice" = 1 ]; then
  speech_model sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51
fi

# ---- 封面抠图 ----
if [ "$cover" = 1 ]; then
  [ -f "$models/isnet-general-use.onnx" ] || echo "留意：封面抠图用的 ISNet 权重没有单独写许可，商用之前看一眼 THIRD_PARTY.md。不想装，就加 --no-cover。"
  fetch https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx \
    "$models/isnet-general-use.onnx" 60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a
fi

# ---- 乐器录音：只取用得上的 129 个文件，固定在一个版本上 ----
recordings() { find "$home/vsco" -name '*.wav' 2>/dev/null | wc -l | tr -d ' '; }
if [ "$music" = 1 ] && [ "$(recordings)" != 129 ]; then
  echo "下载乐器录音 VSCO 2 CE"
  rm -rf "${home:?}/vsco"
  git init -q "$home/vsco"
  (
    cd "$home/vsco"
    git remote add origin https://github.com/sgossner/VSCO-2-CE
    git config remote.origin.promisor true
    git config remote.origin.partialclonefilter blob:none
    git sparse-checkout set --no-cone --stdin <<'LIST'
/LICENSE
/Keys/Upright Nr1/*_mf_RR1.wav
/Keys/Upright Nr1/*_pp_RR1.wav
/Strings/Cello Section/susvib/*_v1_1.wav
/Strings/Cello Section/pizzT/*_v1_RR1.wav
/Strings/Violin Section/susVib/*_v1.wav
/Strings/Violin Section/Pizz/*_v1_rr1.wav
/Strings/Viola Section/susvib/*_v1_1.wav
/Strings/Solo Contrabass/SusVib/*_v1_rr1.wav
/Strings/Harp/*_mf.wav
/Percussion/Glock/*.wav
/Percussion/BDrumNewhit_v1_rr1_Sum.wav
/Percussion/BDrumNewhit_v2_rr1_Sum.wav
/Percussion/BDrumNewhit_v3_rr1_Sum.wav
LIST
    git fetch -q --depth 1 --filter=blob:none origin 52ceb8232052f43e60090dbdccc6eff7d0252ac2
    git checkout -q FETCH_HEAD
    rm -rf .git
  )
  [ "$(recordings)" = 129 ] || { echo "乐器录音没下全，再跑一次。"; exit 1; }
fi

# ---- Python 包 ----
python3 - <<'PY' || { echo "Python 包没装全：python3 -m pip install -r requirements.txt"; exit 1; }
import cv2, numpy, onnxruntime, PIL, scipy, sherpa_onnx, soundfile  # noqa
PY

echo "都齐了，放在 $home"

# 用到的第三方：作者、来源和许可

这个项目自己写的脚本、文档、模板和示例图用 MIT 许可证，见 [LICENSE](LICENSE)。下面这些是别人的东西，不归它管，各按各的条款。

包里没有打包任何第三方的程序、模型、录音或字体。它们要么装在系统里，要么安装时从各自的发布页下载。

下面是 2026 年 12 月 26 日照着各家的许可文件整理的，不是法律意见。拿去商用，或者要连同这些东西一起打包分发，请自己再看一遍原文。

## 先看这两条

1. **ISNet 抠图模型（只做封面用）**：代码是 Apache-2.0，权重没有单独写许可。作者自己的训练集 DIS5K，[使用条款](https://github.com/xuebinqin/DIS/blob/main/DIS5K-Dataset-Terms-of-Use.pdf)只许非商业的研究和教学使用。这份权重能不能商用，没有查到明确的说法。拿不准，装的时候加 `--no-cover`，封面另外做。
2. **ffmpeg**：这里要用 libx264 和 hqdn3d，这两样都要带 GPL 的编译版本，所以你用的 ffmpeg 是 GPL-2.0 以上。脚本把它当外部命令调用，没有链接，也没有打包。

## 系统里装的

| 名字 | 作者 | 测试时的版本 | 做什么 | 许可 |
|---|---|---|---|---|
| [Python](https://www.python.org/) | Python Software Foundation | 3.12.3 | 跑脚本 | PSF |
| [FFmpeg](https://ffmpeg.org/legal.html) | FFmpeg 开发者 | 6.1.1 | 解码、滤镜、编码 | 默认 LGPL-2.1 以上。带 GPL 部分的，整个是 GPL-2.0 以上 |
| [x264](https://www.videolan.org/developers/x264.html) | x264 project | 0.164 | 编 H.264 | GPL-2.0 以上，另有商业授权 |
| [libass](https://github.com/libass/libass) | libass contributors | 0.17.1 | 烧字幕 | ISC |
| [Fontconfig](https://www.freedesktop.org/wiki/Software/fontconfig/) | Keith Packard 等 | 2.15.0 | 找字体 | 它自己的宽松许可 |
| [Noto Sans CJK SC](https://github.com/notofonts/noto-cjk) | Noto 字体项目 | 20230817 | 字幕和封面的字 | SIL OFL 1.1 |
| git、curl、tar、bzip2 | 各自的开发者 | 系统自带 | 只在安装时下载、解压 | 各自的许可 |

## Python 包

版本写死在 `requirements.txt` 里。

| 名字 | 作者 | 版本 | 做什么 | 许可 |
|---|---|---|---|---|
| [numpy](https://numpy.org/) | NumPy Developers | 2.5.3 | 算数 | BSD-3-Clause，里面有几块是 0BSD、MIT、Zlib、CC0-1.0 |
| [scipy](https://scipy.org/) | Enthought，SciPy Developers | 1.18.1 | 滤波、卷积 | BSD-3-Clause |
| [opencv-python-headless](https://github.com/opencv/opencv-python) | OpenCV Team，Olli-Pekka Heinisuo 打包 | 5.0.0.93 | 画面合成 | OpenCV 是 Apache-2.0，打包脚本是 MIT。安装包里带着 FFmpeg（LGPL-2.1）等 |
| [Pillow](https://python-pillow.org/) | Jeffrey 'Alex' Clark 等 | 13.0.0 | 封面、角标上的字 | MIT-CMU |
| [soundfile](https://github.com/bastibe/python-soundfile) | Bastian Bechtold | 0.14.0 | 读写 wav | BSD-3-Clause。安装包里带着 libsndfile、libmp3lame、libmpg123（都是 LGPL）等 |
| [onnxruntime](https://onnxruntime.ai/) | Microsoft | 1.29.0 | 跑模型 | MIT。官方包默认会往微软发使用统计，这里的脚本运行时关掉了 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | sherpa-onnx 开发组 | 2.0.4 | 听写 | Apache-2.0 |

它们会顺带装上：cffi（MIT-0）、pycparser（BSD-3-Clause）、typing_extensions（PSF-2.0）、flatbuffers（Apache-2.0）、protobuf（BSD-3-Clause）、packaging（Apache-2.0 或 BSD-2-Clause）、sherpa-onnx-core（Apache-2.0）。numpy 和 scipy 的安装包里还带着 OpenBLAS（BSD-3-Clause）、libgfortran（GPL-3.0 以上，带 GCC 运行库例外）和 libquadmath（LGPL-2.1 以上）。

## setup.sh 下载的模型和录音

每个大文件下完都核对 SHA-256，乐器录音固定在一个提交上。

| 名字 | 作者 | 大小 | 做什么 | 许可 |
|---|---|---|---|---|
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) 0.5.6 的 `deep-filter` | Hendrik Schröter | 35 MB | 降噪 | 代码和权重都是 MIT 或 Apache-2.0，二选一 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Silero Team | 0.6 MB | 判断有没有在说话 | MIT |
| [Paraformer](https://huggingface.co/funasr/paraformer-zh)，用的是 sherpa-onnx [转好的包](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) `sherpa-onnx-paraformer-zh-2023-09-14` | 阿里巴巴 FunASR 团队 | 234 MB | 听写，每个字带时间 | Apache-2.0。上游页面和下载包里都这么写。自检用的测试录音也在这个包里 |
| [ISNet general use](https://github.com/xuebinqin/DIS)，从 [rembg](https://github.com/danielgatis/rembg)（Daniel Gatis，MIT）的发布页下载 | Xuebin Qin 等 | 171 MB | 封面抠人像。`--no-cover` 不装 | 见上面第 1 条 |
| [VSCO 2 CE](https://github.com/sgossner/VSCO-2-CE) | Versilian Studios，Sam Gossner 和 Simon Dalzell 录制，Elan Hickler 剪切 | 187 MB | 配乐用的乐器录音。`--no-music` 不装 | CC0 1.0 |
| [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) | 阿里巴巴 FunAudioLLM / FunASR 团队 | 230 MB | 第二遍听写，对照用。加 `--sensevoice` 才装 | FunASR 模型协议 1.1。[官方说明](https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md)可以商用，要注明出处和作者，保留模型名 |

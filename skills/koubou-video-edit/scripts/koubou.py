#!/usr/bin/env python3
"""剪口播的命令入口。

  koubou.py new 文件夹 原片.mp4      建一个片子文件夹，抄好 plan.py 和 score.py 的模板
下面这些都在片子文件夹里运行。时间写成 83.5 或 1:23.5 都行：
  koubou.py listen [--second]        抽声音、降噪、听写、列空档（--second 用另一个模型再听一遍，对照用）
  koubou.py frames 秒 秒 ...         抽几帧原片，带坐标格，用来量脸的位置、挑封面用哪一帧
  koubou.py grid 图 图 ...           给网页截图画上坐标格，用来量要划线的字在哪
  koubou.py cut                      按 plan.py 的 KEEP 拼人声，复听一遍，再列空档
  koubou.py align                    把 lines.txt 和 second.txt 对回时间，出 srt
  koubou.py still [V|H] 秒 秒 ...    抽几张成片的图看版式（成片的秒，默认竖屏 V）
  koubou.py sound                    跑 score.py 出配乐，再混音
  koubou.py cover [V|H]              出封面（不写就按 COVER 里有的出）
  koubou.py render [V|H] 输出.mp4 [从第几秒 做几秒]
  koubou.py check [V|H] 成片.mp4     交片前自检
"""

import inspect
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
# onnxruntime 的官方包默认会往微软发使用统计，还会在家目录里存一个设备标识。剪片子用不着，先关掉再往下走
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


def new(folder, source):
    folder, source = Path(folder), Path(source).resolve()
    if not source.exists():
        sys.exit(f"找不到原片 {source}")
    if (folder / "plan.py").exists():
        sys.exit(f"{folder} 里已经有 plan.py 了，换个文件夹名，免得盖掉。")
    wanted = "stream=width,height,color_transfer:stream_side_data=rotation:format=duration"
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", wanted, "-of", "json", str(source)], capture_output=True, text=True)
    if probe.returncode or not json.loads(probe.stdout or "{}").get("streams"):
        sys.exit(f"这个文件里读不到视频画面：{source}\n{probe.stderr.strip()}")
    info = json.loads(probe.stdout)
    stream = info["streams"][0]
    width, height = stream["width"], stream["height"]
    turned = next((abs(int(d["rotation"])) for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    if turned % 180 == 90:  # 手机竖着拍，文件里常常存成横的再标一个旋转
        width, height = height, width
    duration = float(info["format"]["duration"])
    (folder / "mat").mkdir(parents=True, exist_ok=True)
    target = folder / f"source{source.suffix.lower()}"
    shutil.copyfile(source, target)
    text = (SKILL / "templates" / "plan.py").read_text(encoding="utf-8")
    text = re.sub("^SOURCE = .*$", f'SOURCE = "{target.name}"', text, flags=re.M)
    text = re.sub("^SIZE = .*$", f"SIZE = ({width}, {height})", text, flags=re.M)
    text = re.sub("^KEEP = .*$", f"KEEP = [(0.0, {int(duration * 100) / 100})]", text, flags=re.M)
    (folder / "plan.py").write_text(text, encoding="utf-8")
    shutil.copyfile(SKILL / "templates" / "score.py", folder / "score.py")
    print(f"建好了 {folder}：原片 {width}x{height}，{duration:.1f} 秒。进这个文件夹，接着跑 koubou.py listen。")
    if stream.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        print("注意：这条原片是 HDR 的，这里按普通颜色处理，出来会发灰。先转成 SDR 再剪，或者录的时候关掉 HDR。")


def _report_gaps(wav, words):
    from listen import describe_gap, find_gaps

    gaps = find_gaps(wav, words)
    print(f"\n一秒以上的空档，{len(gaps)} 处：")
    for gap in gaps:
        print(" ", describe_gap(*gap))


def _print_lines(lines):
    for start, end, text in lines:
        print(f"{start:7.2f} 到 {end:7.2f}  {text}")


def listen(*args):
    from common import WORK, load_json, plan
    from listen import extract, transcribe

    if "--second" in args:
        load_json("words.json")  # 没听过第一遍的，在这里拦下来
        _print_lines(transcribe(WORK / "voice0_16k.wav", WORK / "words_second.json", "sensevoice"))
        return
    extract(plan.SOURCE)
    _print_lines(transcribe(WORK / "voice0_16k.wav", WORK / "words.json"))
    _report_gaps(WORK / "voice0_16k.wav", load_json("words.json"))
    print("\n时间都是源视频的秒。看完写 plan.py 的 KEEP，再跑 koubou.py cut。")


def _save_with_grid(img, name):
    """每 100 像素画一条线，标上坐标，存到 work/frames/。"""
    import cv2

    from common import WORK

    img = img.copy()
    h, w = img.shape[:2]
    size, thick = max(0.7, w / 1200), 1 + w // 1000
    for x in range(100, w, 100):
        cv2.line(img, (x, 0), (x, h), (255, 220, 0), thick)
    for y in range(100, h, 100):
        cv2.line(img, (0, y), (w, y), (255, 220, 0), thick)
    spots = [(x, (x + 3, int(28 * size))) for x in range(100, w, 100)] + [(y, (3, y - 5)) for y in range(100, h, 100)]
    for value, at in spots:
        cv2.putText(img, str(value), at, 0, size, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, str(value), at, 0, size, (255, 220, 0), thick, cv2.LINE_AA)
    path = WORK / "frames" / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img[..., ::-1])
    print(path)


def frames(first, *more):
    from common import grab, seconds

    for t in map(seconds, (first, *more)):
        _save_with_grid(grab(t), f"{t:g}")


def grid(first, *more):
    import cv2

    for path in map(Path, (first, *more)):
        img = cv2.imread(str(path))
        if img is None:
            sys.exit(f"读不到这张图：{path}")
        _save_with_grid(img[..., ::-1], path.stem)


def cut():
    import voice
    from common import TOTAL, WORK, clock, load_json, mark_done
    from listen import transcribe

    voice.splice()
    level = voice.master()
    mark_done("cut")
    print(f"成片人声 {clock(TOTAL)}，响度 {level[0]} LUFS，真峰值 {level[2]} dBFS\n")
    _print_lines(transcribe(WORK / "voice_16k.wav", WORK / "words_cut.json"))
    _report_gaps(WORK / "voice_16k.wav", load_json("words_cut.json"))
    print("\n时间都是成片的秒。逐个接缝对一遍字，不对就改 KEEP 再跑一次 cut。")


def align():
    from common import mark_done
    from subtitles import align as run_align

    notes = run_align()
    mark_done("align")
    print("\n".join(notes) if notes else "全部对上了。")


def _format(args):
    """参数里第一个如果是 V 或 H，就是版式；没写就是竖屏。"""
    args = list(args)
    fmt = args.pop(0).upper() if args and args[0].upper() in ("V", "H") else "V"
    return fmt, args


def still(*args):
    from common import need_fresh, seconds
    from render import stills

    fmt, times = _format(args)
    if not times:
        sys.exit("要抽第几秒？例如 koubou.py still V 3 12.5 1:20")
    need_fresh("align")
    for path in stills(fmt, map(seconds, times)):
        print(path)


def sound():
    from common import clock, mark_done, need_fresh
    from mix import mix

    need_fresh("cut")
    if Path("score.py").exists():
        runpy.run_path("score.py", run_name="__main__")
    else:
        import music

        print("没有 score.py，只加小音效，不加配乐。")
        music.finish()
    level, room = mix()
    mark_done("sound")
    print(f"整条 {level[0]} LUFS，起伏 {level[1]} LU，真峰值 {level[2]} dBFS")
    for at, db in room:
        print(f"  {clock(at)} 起，" + (f"人声比配乐高 {db:.1f} dB" if db < 60 else "没有配乐"))


def cover(*args):
    import cover as maker
    from common import plan

    spec = getattr(plan, "COVER", {})
    want = [a.upper() for a in args] or [f for f, key in (("V", "vertical"), ("H", "horizontal")) if key in spec]
    if not want:
        sys.exit("plan.py 里还没写 COVER。")
    for fmt in want:
        print(maker.vertical() if fmt == "V" else maker.horizontal())


def render(*args):
    from common import need_fresh, seconds
    from render import render as run_render

    fmt, rest = _format(args)
    if not 1 <= len(rest) <= 3:
        sys.exit("写法：koubou.py render [V|H] 输出.mp4 [从第几秒 做几秒]")
    need_fresh("cut", "align", "sound")
    out, *span = rest
    run_render(fmt, out, *map(seconds, span))
    print(out)


def check(*args):
    from check import check as run_check

    fmt, rest = _format(args)
    if len(rest) != 1:
        sys.exit("写法：koubou.py check [V|H] 成片.mp4")
    sys.exit(0 if run_check(fmt, rest[0]) else 1)


COMMANDS = dict(new=new, listen=listen, frames=frames, grid=grid, cut=cut, align=align, still=still, sound=sound, cover=cover, render=render, check=check)


def main():
    name, *rest = sys.argv[1:] or ["help"]
    if name not in COMMANDS:
        sys.exit(__doc__)
    try:
        inspect.signature(COMMANDS[name]).bind(*rest)
    except TypeError:
        usage = next(line.strip() for line in __doc__.splitlines() if line.startswith(f"  koubou.py {name}"))
        sys.exit(f"参数不对。写法：{usage}")
    try:
        COMMANDS[name](*rest)
    except BrokenPipeError:  # 输出接到 head 这类命令上，被提前关掉了。该写的文件在打印之前就写好了
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


if __name__ == "__main__":
    main()

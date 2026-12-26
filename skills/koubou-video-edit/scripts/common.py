"""公共部分：读 plan.py、换算时间、几个小工具。

每条片子一个文件夹，里面放 plan.py（剪哪里、画面怎么排）和 score.py（配乐）。
所有命令都在那个文件夹里运行，中间文件放在 work/ 下面。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

try:
    import plan
except ModuleNotFoundError as err:
    if err.name != "plan":
        raise
    sys.exit("这个文件夹里没有 plan.py。先用 koubou.py new 建一个片子文件夹，再进去运行。")

FPS = 30
TAIL = 1.5  # 说完以后画面再停这么久，用来收尾
WORK = Path("work")
CACHE = Path(os.environ.get("KOUBOU_HOME") or Path.home() / ".cache" / "koubou-video-edit")
MODELS = CACHE / "models"


def opt(name, default):
    """plan.py 里没写的可选项，用默认值。"""
    return getattr(plan, name, default)


# ---- 时间换算 ----------------------------------------------------------------

# 留下的每一段：(在成片里从第几秒开始, 源视频起, 源视频止)
SEGMENTS = []
TOTAL = 0.0
for _start, _end in opt("KEEP", []):
    if _end <= _start:
        sys.exit(f"plan.py 的 KEEP 里，({_start}, {_end}) 的止不能早于起。")
    if SEGMENTS and _start < SEGMENTS[-1][2]:
        sys.exit(f"plan.py 的 KEEP 要按时间排好，不能重叠：({_start}, {_end})。")
    SEGMENTS.append((TOTAL, _start, _end))
    TOTAL += _end - _start


def to_output(t):
    """源视频的秒 -> 成片的秒。落在剪掉的地方，就算到下一段开头。"""
    for out, start, end in SEGMENTS:
        if t <= end:
            return out + max(0.0, t - start)
    return TOTAL


def to_source(out_t):
    """成片的秒 -> 源视频的秒。"""
    for out, start, end in SEGMENTS:
        if out_t < out + end - start:
            break
    return max(start + out_t - out, opt("HOLD_FRAME", {}).get(start, 0))


def is_kept(t):
    """源视频的这一秒，有没有留在成片里。"""
    return any(start <= t <= end for _, start, end in SEGMENTS)


if not SEGMENTS:
    sys.exit("plan.py 的 KEEP 是空的，先写上要留下哪几段。")


# ---- 哪一步是按哪个 KEEP 做的 ------------------------------------------------


def _stamps():
    path = WORK / "stamps.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def mark_done(step):
    """记下这一步是按现在这个 KEEP 做的。"""
    save_json("stamps.json", {**_stamps(), step: [list(span) for span in plan.KEEP]})


def need_fresh(*steps):
    """KEEP 改过以后，前面的步骤没重跑，就停下来说清楚。不然声音、字幕和画面会对不上。"""
    now, done = [list(span) for span in plan.KEEP], _stamps()
    old = [step for step in steps if done.get(step) != now]
    if old:
        sys.exit(f"KEEP 改过了，或者还没做到这一步。先跑 koubou.py {'，再跑 koubou.py '.join(old)}。")


# ---- 小工具 ------------------------------------------------------------------


def run(cmd):
    """跑一条外部命令。出错就停，不往下走。"""
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit(f"没有 {cmd[0]}。先跑 setup.sh。")
    except subprocess.CalledProcessError:
        sys.exit(f"{Path(cmd[0]).name} 没跑成功，看上面的报错。")


def ask(cmd):
    """跑一条外部命令，把两路输出都拿回来。"""
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


MADE_BY = {"words.json": "listen", "words_cut.json": "cut", "subs.json": "align", "second.json": "align"}


def load_json(name):
    path = WORK / name
    if not path.exists():
        sys.exit(f"还没有 {path}，先跑 koubou.py {MADE_BY.get(name, 'listen')}。")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(name, data):
    WORK.mkdir(exist_ok=True)
    (WORK / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def loudness(path):
    """量响度，返回 (整体响度 LUFS, 起伏 LU, 真峰值 dBFS)。"""
    log = ask(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
    summary = log[log.rfind("Summary") :]
    return tuple(float(summary.split(key)[1].split()[0]) for key in ("I:", "LRA:", "Peak:"))


SOURCE_FPS = f"fps={FPS}:start_time=0"  # 不管原片多少帧、稳不稳，都从第 0 秒起换算成每秒 30 帧
LEAD = 15  # 从中间读起的时候，多往前读这么多帧，免得头一帧取偏


def seek_args(index):
    """从原片的第 index 帧（每秒 30 帧来数）读起。返回 (ffmpeg 的参数, 读出来的头一帧是第几帧)。"""
    first = index - LEAD
    return (["-ss", f"{first / FPS:.6f}"], first) if first > 0 else ([], 0)


def grab(t):
    """取原片第 t 秒那一帧，RGB。和渲染走同一条路，竖拍的旋转、帧率都一样处理。"""
    import numpy as np

    index = round(float(t) * FPS)
    seek, first = seek_args(index)
    width, height = plan.SIZE
    pick = f"{SOURCE_FPS},select=eq(n\\,{index - first})"
    done = subprocess.run(["ffmpeg", "-v", "error", *seek, "-i", plan.SOURCE, "-an", "-vf", pick, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if len(done.stdout) != width * height * 3:
        problem = done.stderr.decode(errors="replace").strip() or "超出原片的长度了，或者 plan.py 的 SIZE 和原片对不上。"
        sys.exit(f"原片里读不到第 {t:.2f} 秒：{problem}")
    return np.frombuffer(done.stdout, np.uint8).reshape(height, width, 3)


def ui_font(style, size):
    """按名字找 Noto Sans CJK SC。找不到就直说，不悄悄换成别的字体、别的粗细。"""
    from PIL import ImageFont

    found = ask(["fc-match", "-f", "%{family}|%{style}|%{file}|%{index}", f"Noto Sans CJK SC:style={style}"]).stdout
    family, weight, path, index = found.split("|")
    if "Noto Sans CJK SC" not in family or style not in weight:
        sys.exit(f"没找到字体 Noto Sans CJK SC 的 {style} 粗细。Ubuntu、Debian 上装 fonts-noto-cjk 和 fonts-noto-cjk-extra。")
    return ImageFont.truetype(path, size, index=int(index))


def clock(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def seconds(text):
    """把 83.5 或 1:23.5 这样的写法，换成秒。"""
    total = 0.0
    try:
        for part in str(text).split(":"):
            total = total * 60 + float(part)
    except ValueError:
        sys.exit(f"看不懂这个时间：{text}。写成 83.5 或 1:23.5。")
    return total

"""出图和渲染：抽几张带字幕的图看版式，或者把整条片子渲染出来。"""

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from common import FPS, SOURCE_FPS, TAIL, TOTAL, WORK, clock, grab, opt, plan, run, seek_args, to_source
from compose import SRC_H, SRC_W, Composer
from subtitles import build_ass

DENOISE = opt("VIDEO_DENOISE", "hqdn3d=1.5:1.2:6:5")  # 手机原片噪点多，轻轻降一点，文件小很多


def _source_index(out_t):
    """成片这一刻，用原片的第几帧。

    剪口正好落在两帧正中间时，一律取后一帧。Python 的 round 遇到 .5 会一会儿往前一会儿往后，那一段就会重一帧、跳一帧。
    """
    return int(to_source(out_t) * FPS + 0.5 + 1e-6)


def stills(fmt, times, folder="stills"):
    """抽图。times 是成片的秒。画面和真正渲染时一样，只是没做视频降噪。"""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    ass = build_ass(fmt)
    composer = Composer(fmt)
    paths = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in times:
            if t > TOTAL:
                raise SystemExit(f"成片里说到 {clock(TOTAL)} 就完了，没有第 {t:g} 秒。")
            snapped = round(t * FPS) / FPS
            picture = composer.frame(grab(_source_index(snapped) / FPS), snapped)
            raw = f"{tmp}/frame.png"
            cv2.imwrite(raw, picture[..., ::-1])
            path = out / f"{fmt}_{t:g}.jpg"
            run(["ffmpeg", "-y", "-v", "error", "-itsoffset", str(t), "-i", raw, "-vf", f"ass={ass}", "-frames:v", "1", "-q:v", "2", str(path)])
            paths.append(path)
    return paths


def render(fmt, out_path, start=0.0, duration=None, sound=WORK / "mix.wav", crf=25):
    """渲染。不写 start 和 duration 就是整条；写了就只做那一段，用来单独重做一处。"""
    if not Path(sound).exists():
        raise SystemExit("还没有混好的声音，先跑 koubou.py sound。")
    ass = build_ass(fmt)
    composer = Composer(fmt)
    width, height = composer.width, composer.height
    length = TOTAL + TAIL
    first = round(start * FPS)
    last = round(length * FPS) if duration is None else round((start + duration) * FPS)
    speech_end = int(TOTAL * FPS) - 1
    offset = first / FPS

    source_first = _source_index(min(first, speech_end) / FPS)
    seek, at = seek_args(source_first)
    at -= 1
    size = SRC_W * SRC_H * 3
    # fmt: off
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", *seek, "-i", plan.SOURCE, "-an", "-vf", f"{DENOISE},{SOURCE_FPS}" if DENOISE else SOURCE_FPS,
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=size * 4)
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
         "-ss", str(offset), "-i", str(sound), "-map", "0:v", "-map", "1:a",
         "-vf", f"setpts=PTS+{offset}/TB,ass={ass},setpts=PTS-{offset}/TB,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", "faster", "-crf", str(crf), "-profile:v", "high", "-g", str(FPS * 2),
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(out_path)],
        stdin=subprocess.PIPE)
    # fmt: on
    frame = None
    for k in range(first, last):
        while at < _source_index(min(k, speech_end) / FPS):
            data = reader.stdout.read(size)
            at += 1
            if len(data) < size:  # 原片到头了，就停在最后一帧
                break
            frame = np.frombuffer(data, np.uint8).reshape(SRC_H, SRC_W, 3)
        if frame is None:
            writer.kill()
            raise SystemExit("读不到原片的画面，检查 plan.py 的 SOURCE、SIZE 和 KEEP。")
        t = k / FPS
        picture = composer.frame(frame, min(t, TOTAL - 0.001))
        if k > speech_end:  # 说完停住，慢慢推近、收黑
            z = 1 + 0.02 * (k - speech_end) / FPS
            move = np.float32([[z, 0, width / 2 * (1 - z)], [0, z, height / 2 * (1 - z)]])
            dim = min(1, max(0, (length - t) / 0.95)) ** 1.2
            picture = cv2.convertScaleAbs(cv2.warpAffine(picture, move, (width, height)), alpha=dim)
        try:
            writer.stdin.write(picture.tobytes())
        except BrokenPipeError:  # 编码那头先停了，下面会报
            break
        if (k - first) % (FPS * 20) == FPS * 20 - 1:
            print(f"  {(k - first + 1) / (last - first):.0%}", flush=True)
    reader.kill()
    try:
        writer.stdin.close()
    except BrokenPipeError:
        pass
    if writer.wait() != 0:
        raise SystemExit("ffmpeg 编码没成功，看上面的报错。")

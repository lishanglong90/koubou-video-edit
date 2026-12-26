"""交片前查成片：坏帧、黑场、定格、响度，声音和画面对不对得上。"""

import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from common import FPS, TOTAL, WORK, ask, loudness
from render import stills


def check(fmt, path):
    """把查到的一条一条打出来。返回 True 表示没发现问题。"""
    if not Path(path).exists():
        raise SystemExit(f"没有这个文件：{path}")
    good = True
    errors = ask(["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"]).stderr.strip()
    print("解码报错：", errors[:300] or "无")
    good &= not errors
    probe = ask(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,width,height,nb_read_packets,duration", "-of", "csv=p=0", path])
    print("音视频流：", " | ".join(probe.stdout.split()))

    log = ask(["ffmpeg", "-hide_banner", "-i", path, "-vf", "blackdetect=d=0.1:pix_th=0.06,freezedetect=n=0.0006:d=0.6", "-an", "-f", "null", "-"]).stderr
    black = re.findall("black_start:[0-9.]+ black_end:[0-9.]+", log)
    frozen = re.findall("freeze_[a-z]+: [0-9.]+", log)
    print("黑场：", black or "无", " 定格：", frozen or "无")
    good &= not black and not frozen
    level = loudness(path)
    print(f"响度 {level[0]} LUFS，起伏 {level[1]} LU，真峰值 {level[2]} dBFS" + ("，过了 0，有的地方会破音" if level[2] > 0 else ""))
    good &= level[2] <= 0

    times = [round(TOTAL * k, 1) for k in (0.03, 0.2, 0.4, 0.6, 0.8, 0.97)]
    with tempfile.TemporaryDirectory() as tmp:
        ask(["ffmpeg", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "48000", f"{tmp}/a.wav"])
        final = sf.read(f"{tmp}/a.wav", dtype="float32")[0]
        mixed = sf.read(WORK / "mix.wav", dtype="float32")[0].mean(1)
        for t in times[::2]:
            i = int(t * 48000)
            want, got = mixed[i : i + 144000], final[i : i + 144000]
            late = (int(np.argmax(fftconvolve(got, want[::-1]))) - len(want) + 1) / 48
            print(f"{t} 秒：声音偏 {late:.2f} 毫秒")
            good &= abs(late) < 1000 / FPS

        video = cv2.VideoCapture(path)
        for t, still in zip(times, stills(fmt, times, tmp)):  # 抽帧和该有的画面比，看差几帧
            want = _small(cv2.imread(str(still)))
            video.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t * FPS) - 3))
            back = min(3, round(t * FPS))
            misfit = []
            for _ in range(7):
                ok, frame = video.read()
                misfit.append(float(((_small(frame) - want) ** 2).mean()) if ok else float("inf"))
            best = int(np.argmin(misfit))
            if misfit[back] < misfit[best] * 1.25 + 0.5:  # 画面几乎没动的时候，前后几帧都像，算对得上
                best = back
            off = best - back
            print(f"{t} 秒：画面差 {off:+d} 帧")
            good &= abs(off) <= 1
    print("没发现问题。" if good else "有问题，看上面。")
    return good


def _small(img):
    return cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)

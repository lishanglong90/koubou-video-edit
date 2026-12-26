"""人声：按 KEEP 拼起来，均衡、压缩，做到统一的响度。"""

import numpy as np
import soundfile as sf

from common import SEGMENTS, TOTAL, WORK, loudness, opt, run
from listen import to_16k

TARGET = -15.2  # 人声响度 LUFS。加上配乐以后整条是 -14
# 均衡：切掉低频轰鸣，减一点闷，提一点清楚。每个人的声音和话筒不一样，不合适就在 plan.py 里写 VOICE_EQ
EQ = opt(
    "VOICE_EQ",
    "highpass=f=78,equalizer=f=220:t=q:w=1.1:g=1.2,equalizer=f=420:t=q:w=1.2:g=-2.2,equalizer=f=3000:t=q:w=1:g=2.6,highshelf=f=8500:g=2",
)


def splice():
    """按 KEEP 拼人声。每个接缝叠化 12 毫秒，不出咔哒声。"""
    if not (WORK / "voice0.wav").exists():
        raise SystemExit("还没有 work/voice0.wav，先跑 koubou.py listen。")
    sound, rate = sf.read(WORK / "voice0.wav", dtype="float32")
    if SEGMENTS[-1][2] > len(sound) / rate + 0.1:
        raise SystemExit(f"plan.py 的 KEEP 写到了第 {SEGMENTS[-1][2]} 秒，原片只有 {len(sound) / rate:.2f} 秒。")
    total = round(TOTAL * rate)
    out = np.zeros(total + rate, np.float32)
    half = int(0.006 * rate)
    ramp = np.sin(np.linspace(0, np.pi / 2, 2 * half)) ** 2
    for at, start, end in SEGMENTS:
        i, j = round(start * rate), round(end * rate)
        lead = i - max(0, i - half)
        piece = sound[i - lead : j + half].copy()
        piece[-2 * half :] *= ramp[::-1]
        if lead:
            piece[: 2 * half] *= ramp
        k = round(at * rate) - lead
        skip = max(0, -k)
        out[k + skip : k + len(piece)] += piece[skip:]
    sf.write(WORK / "cut.wav", out[:total], rate, subtype="FLOAT")


def master():
    """均衡、两级压缩、限幅，响度做到 TARGET。出 work/voice.wav 和复查用的 work/voice_16k.wav。"""
    before = -16.1 - loudness(WORK / "cut.wav")[0]
    gain = 6.0
    for _ in range(5):
        chain = (
            f"{EQ},volume={before}dB,acompressor=threshold=-24dB:ratio=2.6:attack=6:release=130:knee=6,"
            "deesser=i=0.28:m=0.4:f=0.5,acompressor=threshold=-15dB:ratio=3:attack=1.5:release=60:knee=5,"
            f"volume={gain}dB,alimiter=limit=0.80:attack=5:release=55:level=false"
        )
        run(["ffmpeg", "-y", "-v", "error", "-i", str(WORK / "cut.wav"), "-af", chain, "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", str(WORK / "voice.wav")])
        level = loudness(WORK / "voice.wav")
        if abs(level[0] - TARGET) < 0.15:
            break
        gain += TARGET - level[0]
    to_16k(WORK / "voice.wav", WORK / "voice_16k.wav")
    return level

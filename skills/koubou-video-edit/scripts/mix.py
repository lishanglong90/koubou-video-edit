"""混音：配乐给人声让位，整条做到 -14 LUFS。"""

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from common import SEGMENTS, WORK, loudness, opt, run, to_output

RATE = 48000
TARGET = -14.0
MUSIC_DB = -5.6  # 配乐平时的音量。某一段要高要低，在 plan.py 的 MUSIC_LEVEL 里写
DUCK_DB = 4.6  # 一开口再让多少


def _read(name):
    if not (WORK / name).exists():
        raise SystemExit(f"还没有 work/{name}，先跑 koubou.py cut。" if name == "voice.wav" else f"没有 work/{name}。score.py 的最后一行要是 finish()。")
    return sf.read(WORK / name, dtype="float32")[0]


def _rms_db(x):
    return 20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)


def mix():
    """返回 (整条响度, [(这一段从第几秒开始, 人声比配乐高多少 dB), ...])。"""
    music, effects, voice = _read("music.wav"), _read("effects.wav"), _read("voice.wav")
    n = len(music)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]

    step = RATE // 100  # 每 10 毫秒算一次音量
    count = n // step
    times = np.arange(count) * step / RATE
    speaking = np.sqrt((voice[: count * step].reshape(-1, step) ** 2).mean(1)) > 0.012
    duck = uniform_filter1d(maximum_filter1d(speaking.astype(np.float32), 25), 31)
    level = np.full(count, MUSIC_DB)
    for start, end, db0, db1 in opt("MUSIC_LEVEL", []):
        a = to_output(start)
        b = max(to_output(end), a + 0.05)
        level = np.where(times >= a, db0 + (db1 - db0) * np.clip((times - a) / (b - a), 0, 1), level)
    gain = np.interp(np.arange(n) / RATE, times, 10 ** ((level - DUCK_DB * duck) / 20)).astype(np.float32)

    bed = music * gain[:, None]
    out = voice[:, None] + bed + effects * 0.8
    fade = int(0.55 * RATE)
    out[-fade:] *= (np.cos(np.linspace(0, np.pi / 2, fade)) ** 2)[:, None].astype(np.float32)
    sf.write(WORK / "mix0.wav", out, RATE, subtype="FLOAT")

    boost = 1.2
    for _ in range(5):
        chain = f"volume={boost}dB,alimiter=limit=0.84:attack=4:release=60:level=false"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(WORK / "mix0.wav"), "-af", chain, "-c:a", "pcm_s16le", str(WORK / "mix.wav")])
        result = loudness(WORK / "mix.wav")
        if abs(result[0] - TARGET) < 0.12:
            break
        boost += TARGET - result[0]

    room = []
    for at, start, end in SEGMENTS:
        i, j = int(at * RATE), int((at + end - start) * RATE)
        room.append((at, _rms_db(voice[i:j]) - _rms_db(bed[i:j])))
    return result, room

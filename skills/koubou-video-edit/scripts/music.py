"""配乐工具箱：用 VSCO 2 CE 的真乐器录音（公有领域，CC0）现拼，哪段配什么写在 score.py。

score.py 里的时间都是源视频的秒。最后一行要是 finish()，它负责写出 work/music.wav 和 work/effects.wav。
"""

import glob
import os
import re
from functools import cache

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

from common import CACHE, TAIL, TOTAL, WORK, opt, run, to_output

__all__ = ["bars", "note", "drum", "chill", "pluck", "ending", "finish", "to_output"]

RATE = 48000
LENGTH = TOTAL + TAIL
SAMPLES = int(LENGTH * RATE) + RATE
LIBRARY = CACHE / "vsco"
PITCHES = {name: i for i, name in enumerate("C C# D D# E F F# G G# A A# B".split())}

BEAT = 60 / 88.0  # 一分钟 88 拍
EIGHTH = BEAT / 2
BAR = 4 * BEAT


# ---- 乐器 --------------------------------------------------------------------


def _stereo(x):
    return x if x.ndim > 1 else np.stack([x, x], 1)


def _load(pattern, shift, sustained=False, skip=None):
    """一件乐器的录音：{音高: (波形, 采样率)}。shift 是文件名和 MIDI 音高差几个半音。"""
    notes = {}
    for path in sorted(glob.glob(str(LIBRARY / pattern))):
        found = re.search("_([A-G]#?)([0-9])(?=[_.])", os.path.basename(path))
        if not found or (skip and skip in path):
            continue
        x, rate = sf.read(path, dtype="float32")
        x = _stereo(x)
        level = np.abs(x).max(1)
        x = x[max(0, int(np.argmax(level > 0.03 * level.max())) - int(0.004 * rate)) :]  # 切掉开头的空白
        if sustained:  # 长音按中段的响度拉齐，短音按最响处拉齐
            x = x * (0.09 / np.sqrt((x[int(0.5 * rate) : int(2.5 * rate)] ** 2).mean()))
        else:
            x = x * (0.5 / np.abs(x).max())
        notes[PITCHES[found[1]] + 12 * (int(found[2]) + 1) + shift] = (x, rate)
    if not notes:
        raise SystemExit(f"没找到乐器录音 {pattern}。先跑 setup.sh，别带 --no-music。")
    return notes


INSTRUMENTS = {
    "piano": ("Keys/Upright Nr1/*_mf_RR1.wav", 0),
    "piano_soft": ("Keys/Upright Nr1/*_pp_RR1.wav", 0),
    "cello": ("Strings/Cello Section/susvib/*_v1_1.wav", 12, True),
    "violin": ("Strings/Violin Section/susVib/*_v1.wav", 12, True),
    "viola": ("Strings/Viola Section/susvib/*_v1_1.wav", 12, True),
    "bass": ("Strings/Solo Contrabass/SusVib/*_v1_rr1.wav", 12, True),
    "harp": ("Strings/Harp/*_mf.wav", 0),
    "cello_pizz": ("Strings/Cello Section/pizzT/*_v1_RR1.wav", 12, False, "_D4_"),
    "violin_pizz": ("Strings/Violin Section/Pizz/*_v1_rr1.wav", 12),
    "bells": ("Percussion/Glock/*.wav", 12),
}


@cache
def _instrument(name):  # 用到哪件才读哪件。没装乐器录音，也能只出小音效
    return _load(*INSTRUMENTS[name])


@cache
def _drum_sound(i):
    path = LIBRARY / f"Percussion/BDrumNewhit_v{i + 1}_rr1_Sum.wav"
    if not path.exists():
        raise SystemExit("没找到鼓的录音。先跑 setup.sh，别带 --no-music。")
    x, rate = sf.read(path, dtype="float32")
    return _stereo(x) * (0.6 / np.abs(x).max()), rate


_music = np.zeros((SAMPLES, 2), np.float32)
_effects = np.zeros((SAMPLES, 2), np.float32)
_rng = np.random.default_rng(11)


def _put(track, x, t, gain=1.0, pan=0.0):
    i = int(t * RATE)
    x = x[max(0, -i) :]
    i = max(0, i)
    n = min(len(x), len(track) - i)
    if n > 0:
        track[i : i + n] += x[:n] * (gain * 1.414 * np.sqrt([0.5 * (1 - pan), 0.5 * (1 + pan)])).astype(np.float32)


def _resample(x, ratio, n):
    at = np.arange(n) * ratio
    return np.stack([np.interp(at, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1).astype(np.float32)


def note(instrument, pitch, t, length, volume, pan=0.0, attack=0.004, release=0.25):
    """弹一个音。pitch 是 MIDI 音高，t 是成片的秒（要用源视频的秒，先套一层 to_output）。"""
    notes = _instrument(instrument)
    nearest = min(notes, key=lambda k: abs(k - pitch))
    x, rate = notes[nearest]
    ratio = 2 ** ((pitch - nearest) / 12) * rate / RATE
    n = int(min((length + release) * RATE, (len(x) - 2) / ratio))
    envelope = np.ones(n, np.float32)
    a = min(n, int(attack * RATE))
    envelope[:a] = np.linspace(0, 1, a) ** 1.4
    r = int(min(n, release * RATE))
    envelope[n - r :] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    _put(_music, _resample(x, ratio, n) * envelope[:, None], t + _rng.normal(0, 0.004), volume, pan)


def drum(t, volume, kind=0, track=None):
    """一声低音鼓。kind 0 到 2，越大越重。t 是成片的秒。"""
    x, rate = _drum_sound(kind)
    _put(_music if track is None else track, _resample(x, rate / RATE, int(len(x) * RATE / rate)), t, volume)


# ---- 一段一段的写法 ----------------------------------------------------------

# 和弦：(低音, 三个中音)。Gsus 用在要收尾的前一小节
CHORDS = {
    "Am": (33, [57, 60, 64]),
    "F": (29, [57, 60, 65]),
    "C": (36, [55, 60, 64]),
    "G": (31, [55, 59, 62]),
    "Dm": (38, [57, 62, 65]),
    "E": (28, [56, 59, 64]),
    "Gsus": (31, [55, 60, 62]),
}


def _low(bass):
    return bass if bass >= 33 else bass + 12


def bars(start, end, chords, style, volume=1.0, ramp=(1, 1)):
    """从 start 到 end（源视频的秒）循环一组和弦。

    style: sus 悬着；sneak、sneak+ 踮着脚逗；inv 一步步往下查；drive 推着走；calm 讲道理；warm 由轻到满。
    """
    begin, stop = to_output(start), to_output(end) - 0.06
    chords = chords.split()
    count = int(np.ceil((stop + 0.06 - begin) / BAR - 0.05))
    for i in range(count):
        t = begin + i * BAR
        chord = chords[i % len(chords)]
        bass, tones = CHORDS[chord]
        low = _low(bass)
        progress = i / max(1, count - 1)
        v = volume * (ramp[0] + (ramp[1] - ramp[0]) * progress)

        def play(instrument, pitch, eighths, length, loud, **how):
            at = t + eighths * EIGHTH
            if at < stop:
                note(instrument, pitch, at, min(length, stop - at), loud * v, **how)

        if style == "sus":
            play("bass", low, 0, BAR, 0.55, attack=0.5, release=0.6)
            play("cello", low + 12, 0, BAR, 0.32, attack=0.8, release=0.6)
            third = 3 if "m" in chord else 4
            for k, (at, interval) in enumerate([(0, 0), (2, 7), (3, 12), (5, 7), (6, third)]):
                play("cello_pizz", low + 12 + interval, at, 0.5, 0.34 if k else 0.44, pan=-0.15)
            if i % 2 == 0:
                play("harp", tones[2] + 12, 4, 1.6, 0.20, pan=0.35)

        elif style in ("sneak", "sneak+"):
            play("cello_pizz", low + 12, 0, 0.5, 0.52, pan=-0.12)
            play("cello_pizz", low + 19 if low < 40 else low + 7, 4, 0.5, 0.42, pan=-0.12)
            if i % 4 == 3:
                play("cello_pizz", low + 14, 6, 0.4, 0.36, pan=-0.12)
                play("cello_pizz", low + 15, 7, 0.4, 0.36, pan=-0.12)
            for at in (2, 6):
                for tone in tones[1:]:
                    play("violin_pizz", tone + 12, at, 0.35, 0.20, pan=0.28)
            if i % 2:
                play("violin_pizz", tones[2] + 12, 3, 0.3, 0.16, pan=0.3)
            if style == "sneak+":
                play("bass", low, 0, BAR * 0.95, 0.34, attack=0.3, release=0.4)
                drum(t, 0.12 * v)
                play("harp", tones[0] + 12, 1, 1.2, 0.15, pan=0.4)
                play("harp", tones[1] + 12, 5, 1.2, 0.15, pan=0.4)
            if i % 4 == 2:
                play("bells", tones[2] + 24, 7, 1.0, 0.05, pan=0.2)

        elif style in ("inv", "drive"):
            for at in range(8):
                octave = 12 if at in (3, 6) else 0
                play("cello_pizz", low + 12 + octave, at, 0.32, 0.42 if at in (0, 4) else 0.27, pan=-0.1)
            play("bass", low, 0, BAR, 0.42, attack=0.25, release=0.4)
            for tone in tones[:2]:
                play("viola", tone, 0, BAR, 0.13, attack=0.9, release=0.7, pan=0.15)
            motif = [(0, tones[2]), (3, tones[1]), (6, tones[0])] if i % 2 == 0 else [(2, tones[1])]
            for at, tone in motif:
                play("piano_soft", tone + 12, at, 1.6, 0.30, pan=0.18)
            if style == "drive":
                drum(t, 0.20 * v)
                for at in (2, 6):
                    for tone in tones[1:]:
                        play("violin_pizz", tone + 12, at, 0.3, 0.13, pan=0.3)
                if t + BEAT * 2.5 < stop:
                    drum(t + BEAT * 2.5, 0.12 * v)

        elif style == "calm":
            play("cello", low + 12, 0, BAR, 0.34, attack=0.6, release=0.8)
            for k, tone in enumerate([tones[0], tones[1], tones[2], tones[1] + 12, tones[2], tones[1]]):
                play("piano_soft", tone, k + (k > 2), 1.7, 0.25 if k else 0.36, pan=0.05)

        elif style == "warm":
            full = min(1, max(0, (progress - 0.28) / 0.55))  # 前面只有钢琴和大提琴，弦乐慢慢铺满
            play("piano", low, 0, BAR, 0.40)
            play("piano", low + 12, 0, BAR, 0.26)
            play("cello", low + 12, 0, BAR, 0.42 * (0.5 + 0.5 * full), attack=0.4, release=0.7)
            for at, k in enumerate((0, 1, 2, 0, 2, 1, 2, 1)):
                play("piano", tones[k] + 12 * (at == 3), at, 1.5, 0.30 if at in (0, 4) else 0.21, pan=0.06)
            if full > 0:
                for tone in tones:
                    play("viola", tone, 0, BAR, 0.24 * full, attack=0.55, release=0.7, pan=0.2)
                for tone in tones[1:]:
                    play("violin", tone + 12, 0, BAR, 0.30 * full, attack=0.6, release=0.8, pan=-0.22)
                play("bass", low, 0, BAR, 0.42 * full, attack=0.3, release=0.6)
            if full > 0.45:
                for k, tone in enumerate(tones + [x + 12 for x in tones]):
                    play("harp", tone, k * 0.5, 1.6, 0.16 * full, pan=0.42)

        else:
            raise SystemExit(f"score.py 里没有这种写法：{style}")


def chill(t):
    """让人心里一紧的那一下：低音闷一声，小提琴在高处拉一根细线。t 是源视频的秒。"""
    t = to_output(t)
    note("bass", 28, t, 2.9, 0.75, attack=0.05, release=0.9)
    for pitch, pan in ((88, -0.4), (89, 0.4), (83, 0)):
        note("violin", pitch, t + 0.05, 2.3, 0.26, attack=1.1, release=0.6, pan=pan)
    drum(t, 0.55, 2)
    drum(t + 0.62, 0.22, 1)
    drum(t + 1.45, 0.18, 1)


def pluck(t, pitch=48, volume=0.5):
    """包袱落地，拨一下弦。t 是源视频的秒。"""
    t = to_output(t)
    note("cello_pizz", pitch, t, 0.6, volume)
    note("violin_pizz", pitch + 24, t, 0.4, volume * 0.5)


def ending(build, quiet, last, joke=None):
    """结尾。build 起由轻到满；quiet 起只剩钢琴；last 那句话落到 C 和弦上收住；后面还有句玩笑，就在 joke 再拨两下。

    四个时间都是源视频的秒。
    """
    count = int(np.ceil((to_output(quiet) - to_output(build)) / BAR - 0.05))
    chords = (["Am", "F", "C", "G", "Am", "Dm", "G", "C"] * 9)[: max(0, count - 3)] + ["Am", "F", "Gsus"]
    bars(build, quiet, " ".join(chords), "warm", 1.12, (0.72, 1.12))

    t, z, i = to_output(quiet), to_output(last), 0
    while t < z - 0.3:
        bass, tones = CHORDS[("C", "Am", "F", "G")[i % 4]]
        low = _low(bass)
        length = min(BAR, z - t)
        note("piano", low, t, length, 0.42)
        note("cello", low + 12, t, length, 0.40, attack=0.35, release=0.6)
        note("bass", low, t, length, 0.28, attack=0.4, release=0.6)
        for k, pitch in enumerate([tones[0], tones[1], tones[2], tones[0] + 12, tones[2], tones[1], tones[2], tones[0] + 12]):
            if k * EIGHTH < length - 0.05:
                note("piano", pitch, t + k * EIGHTH, min(1.4, length - k * EIGHTH), 0.27, pan=0.05)
        t += BAR
        i += 1

    for pitch, volume in ((36, 0.5), (48, 0.34), (55, 0.30), (60, 0.30), (64, 0.32), (72, 0.24)):
        note("piano", pitch, z, 4.6, volume, release=1.2)
    for instrument, pitch, volume, pan in (("cello", 48, 0.42, 0), ("viola", 55, 0.24, 0.2), ("viola", 64, 0.2, 0.25), ("violin", 72, 0.26, -0.2), ("violin", 76, 0.2, -0.25)):
        note(instrument, pitch, z, 3.2, volume, attack=0.5, release=1.6, pan=pan)
    if joke is not None:
        t = to_output(joke)
        note("cello_pizz", 55, t, 0.5, 0.50)
        note("violin_pizz", 79, t, 0.4, 0.24, pan=0.2)
        t += EIGHTH * 0.9
        note("cello_pizz", 48, t, 0.8, 0.62)
        note("violin_pizz", 84, t, 0.5, 0.26, pan=0.2)
        note("bells", 96, t, 1.6, 0.06)


# ---- 小音效和收尾 ------------------------------------------------------------


def _breeze(length, f0, f1, shape):
    """一阵风：噪声从 f0 扫到 f1。"""
    n = int(length * RATE)
    noise = _rng.normal(0, 1, (n, 2)).astype(np.float32)
    out = np.zeros_like(noise)
    bands = 8
    for k in range(bands):
        centre = f0 * (f1 / f0) ** ((k + 0.5) / bands)
        band = sosfilt(butter(2, [centre * 0.62, centre * 1.6], "band", fs=RATE, output="sos"), noise, axis=0).astype(np.float32)
        out += band * np.clip(1 - abs(np.arange(n) - (k + 0.5) * n / bands) / (n / bands * 1.05), 0, 1)[:, None]
    out *= shape(np.linspace(0, 1, n))[:, None]
    return out / abs(out).max()


def finish(hits=()):
    """加小音效和房间感，写出文件。hits 是重音：[(源视频的秒, 力度, 鼓的轻重 0 到 2), ...]。"""
    page_in = _breeze(0.52, 380, 3600, lambda u: np.sin(np.pi * u**0.8) ** 2)
    page_out = _breeze(0.40, 2600, 320, lambda u: np.sin(np.pi * u**0.6) ** 2)
    marker = _breeze(0.30, 2400, 6200, lambda u: np.sin(np.pi * u) ** 1.4)
    shows = sorted(((to_output(s["start"]), to_output(s["end"]), s.get("marks", [])) for s in opt("SHOWS", [])), key=lambda s: s[0])
    for i, (start, end, marks) in enumerate(shows):
        fresh = i == 0 or start - shows[i - 1][1] > 0.05
        _put(_effects, page_in, start - 0.16, 0.115 if fresh else 0.06, -0.2)
        for t, _ in marks:
            _put(_effects, marker, to_output(t) - 0.02, 0.055, 0.1)
        if i == len(shows) - 1 or shows[i + 1][0] - end > 0.05:
            _put(_effects, page_out, end - 0.20, 0.07, 0.2)
    for t, volume, kind in hits:
        drum(to_output(t), volume, kind, _effects)
    if hits:
        _put(_effects, _breeze(1.1, 200, 1800, lambda u: u**3), to_output(hits[0][0]) - 1.08, 0.10)

    n = int(1.9 * RATE)
    room = _rng.normal(0, 1, (n, 2)) * np.exp(-np.arange(n) / RATE / 0.42)[:, None]
    room = sosfilt(butter(2, [180, 5200], "band", fs=RATE, output="sos"), room, axis=0)
    room /= np.sqrt((room**2).sum(0)).max()
    wet = np.stack([fftconvolve(_music[:, c], room[:, c])[:SAMPLES] for c in (0, 1)], 1)
    keep = int(LENGTH * RATE)
    WORK.mkdir(exist_ok=True)
    dry = (_music + 0.34 * np.roll(wet, int(0.018 * RATE), 0))[:keep].astype(np.float32)
    sf.write(WORK / "music0.wav", dry, RATE, subtype="FLOAT")
    sf.write(WORK / "effects.wav", _effects[:keep], RATE, subtype="FLOAT")
    # 在人声最要紧的频段挖掉一点，说话更清楚
    chain = "highpass=f=42,equalizer=f=2900:t=q:w=.8:g=-4.5,equalizer=f=320:t=q:w=1:g=-1.5,highshelf=f=9000:g=-3,acompressor=threshold=-22dB:ratio=2:attack=30:release=300"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(WORK / "music0.wav"), "-af", chain, "-c:a", "pcm_f32le", str(WORK / "music.wav")])

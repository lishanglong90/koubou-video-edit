"""字幕：把改好的字幕行对回时间，出 srt，排成 ass 烧进画面。

lines.txt    他说的话，一行一条
second.txt   另一种语言，每行「起-止 译文」，例如「5-6 Start with the easy part」，一条管一到三行。不要双语就不建这个文件
"""

import difflib
import re
from pathlib import Path

from common import TOTAL, WORK, is_kept, load_json, opt, save_json, to_output, ui_font

# main 他说的那种话：竖直中心、字号；second 另一种语言；big 大字；wrap 一行最宽多少像素。
# 字号是 ass 的行高，真正的字大约是它的 0.69
LAYOUT = {
    "V": dict(size=(1080, 1920), main=(1420, 71), second=(1488, 52), big=(1400, 108), wrap=960),
    "H": dict(size=(1920, 1080), main=(952, 58), second=(1012, 45), big=(936, 98), wrap=1640),
}
LINE_HEIGHT = 1.448  # Noto Sans CJK 的行高是字号的多少倍


# ---- 对时间 ------------------------------------------------------------------


def _heard_characters():
    """听写出来的字，只要留在成片里的，拆成单个字。"""
    words = load_json("words.json")
    heard = []
    for i, (t, token) in enumerate(words):
        if not is_kept(t + 0.03):
            continue
        token = token.replace("@@", "").strip().lower() or "_"
        until = min(words[i + 1][0] if i + 1 < len(words) else t + 0.2, t + 0.25)
        heard += [(ch, t + (until - t) * k / len(token)) for k, ch in enumerate(token)]
    return heard


def _character_times(written, heard):
    """写好的每个字，在源视频里是第几秒。没对上的字按前后插。"""
    matched = [None] * len(written)
    blocks = difflib.SequenceMatcher(None, [h[0] for h in heard], [w[0] for w in written], autojunk=False)
    for a, b, n in blocks.get_matching_blocks():
        for k in range(n):
            matched[b + k] = heard[a + k][1]
    known = [i for i, t in enumerate(matched) if t is not None]
    if not known:
        raise SystemExit("lines.txt 和听写结果一个字都对不上，检查是不是放错了文件。")
    times = matched[:]
    for i, t in enumerate(matched):
        if t is not None:
            continue
        p = max((k for k in known if k < i), default=None)
        q = min((k for k in known if k > i), default=None)
        if p is None:
            times[i] = matched[q] - 0.13 * (q - i)
        elif q is None:
            times[i] = matched[p] + 0.13 * (i - p)
        elif matched[q] - matched[p] < 1.2:
            times[i] = matched[p] + (matched[q] - matched[p]) * (i - p) / (q - p)
        elif written[p][1] == written[i][1]:
            times[i] = matched[p] + 0.16 * (i - p)
        else:
            times[i] = matched[q] - 0.16 * (q - i)
    return times, matched


def align():
    """lines.txt + second.txt + 听写时间 -> work/subs.json、work/second.json 和 srt。返回要人看一眼的提醒。"""
    if not Path("lines.txt").exists():
        raise SystemExit("没有 lines.txt。先把他说的话一行一条写进去。")
    lines = [s.strip() for s in Path("lines.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    written = [(ch, i) for i, line in enumerate(lines) for ch in "".join(line.split()).lower()]
    times, matched = _character_times(written, _heard_characters())
    notes, subs = [], []
    for i, line in enumerate(lines):
        mine = [j for j, (_, owner) in enumerate(written) if owner == i]
        subs.append([to_output(times[mine[0]] - 0.04), to_output(times[mine[-1]]) + 0.42, line])
        hit = sum(matched[j] is not None for j in mine) / len(mine)
        if hit < 0.6:
            notes.append(f"第 {i + 1} 行只对上 {hit:.0%}，去听一遍：{line}")
    for a, b in zip(subs, subs[1:]):  # 隔得近就连上，不闪
        if a[1] > b[0] - 0.30:
            a[1] = b[0]
    subs[-1][1] = TOTAL - 0.15
    save_json("subs.json", subs)

    chinese = bool(re.search("[一-龥]", "".join(lines[:9])))
    second, more = _read_second(subs, limit=21 if chinese else 9)
    save_json("second.json", second)
    names = ("中文.srt", "English.srt") if chinese else ("English.srt", "中文.srt")
    write_srt(names[0], subs)
    if second:
        write_srt(names[1], second)
    return notes + more


def _read_second(subs, limit):
    path = Path("second.txt")
    if not path.exists():
        return [], ["没有 second.txt，只出一种字幕。"]
    second, notes, covered = [], [], set()
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        try:
            span, text = row.strip().split(None, 1)
            first, last = (int(v) for v in (span.split("-") * 2)[:2])
        except ValueError:
            raise SystemExit(f"second.txt 里这一行看不懂：{row}\n写成「起-止 译文」，例如：5-6 Start with the easy part") from None
        if not 1 <= first <= last <= len(subs):
            raise SystemExit(f"second.txt 里的 {span} 不对，lines.txt 一共 {len(subs)} 行。")
        second.append([subs[first - 1][0], subs[last - 1][1], text])
        covered |= set(range(first, last + 1))
        speed = len(text) / (second[-1][1] - second[-1][0])
        if speed > limit:
            notes.append(f"译文 {span} 太长，看不完（每秒 {speed:.0f} 个字符），改短：{text}")
    missing = [i for i in range(1, len(subs) + 1) if i not in covered]
    if missing:
        notes.append(f"没有译文的行：{missing}")
    return second, notes


def write_srt(name, rows):
    def stamp(t):
        return f"{int(t // 3600):02d}:{int(t // 60) % 60:02d}:{int(t) % 60:02d},{int(t * 1000) % 1000:03d}"

    blocks = (f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for i, (a, b, text) in enumerate(rows, 1))
    Path(name).write_text("\n".join(blocks), encoding="utf-8")


# ---- 排版 --------------------------------------------------------------------


def wrap(text, font, limit):
    """太长就拆成两行，挑最匀的地方断。有空格的按词断，没有的按字断。"""
    if font.getlength(text) <= limit:
        return [text]
    joint = " " if " " in text else ""
    parts = text.split(" ") if joint else list(text)
    splits = ([joint.join(parts[:i]), joint.join(parts[i:])] for i in range(1, len(parts)))
    return min(splits, key=lambda rows: max(map(font.getlength, rows)))


def _plain(text):
    """他说的话里要是有大括号、反斜杠，换成全角的，免得被当成排版命令。"""
    return text.translate(str.maketrans({"{": "｛", "}": "｝", "\\": "＼"}))


def _highlight(text, words):
    """把要紧的词点黄，一行最多点一处，长的词优先。"""
    text = _plain(text)
    for word in sorted(map(_plain, words), key=len, reverse=True):
        if word in text:
            return text.replace(word, r"{\c&H48D8FF&}" + word + r"{\c&HFFFFFF&}", 1)
    return text


def _outside_big(rows, big):
    """大字在的时候，小字幕让开：大字压在一句中间，就把这句拆成前后两截。剩下不到 0.38 秒的不出。"""
    for start, end, text in rows:
        for b_start, b_end in sorted(big):
            if b_end <= start or b_start >= end:
                continue
            if b_start - start > 0.12:
                if b_start - start >= 0.38:
                    yield start, b_start, text
                if b_end >= end - 0.4:  # 大字后面没剩多少了，不再出
                    start = end
                    break
            start = min(end, b_end)
        if end - start >= 0.38:
            yield start, end, text


def build_ass(fmt):
    """排好这一版的字幕，写成 work/V.ass 或 work/H.ass。"""
    layout = LAYOUT[fmt]
    (width, height), limit = layout["size"], layout["wrap"]
    (main_y, main_size), (second_y, second_size), (big_y, big_size) = layout["main"], layout["second"], layout["big"]
    cx = width // 2
    main_font = ui_font("Bold", round(main_size / LINE_HEIGHT))
    second_font = ui_font("Bold", round(second_size / LINE_HEIGHT))
    big_font = ui_font("Black", round(big_size / LINE_HEIGHT))
    big = [(to_output(b["start"]), to_output(b["end"]), b) for b in opt("BIG", [])]
    big_spans = [(a, b) for a, b, _ in big]

    def fit(rows, font):
        for row in rows:
            if font.getlength(row) > width - 40:
                print(f"这行字太长，会出画面，改短：{row}")
        return rows

    def second_line(text):
        rows = map(_plain, fit(wrap(text, second_font, limit), second_font))
        return rf"{{\an8\pos({cx},{second_y - second_size // 2})\fad(45,25)}}" + r"\N".join(rows)

    events = []
    for start, end, text in _outside_big(load_json("subs.json"), big_spans):
        rows = (_highlight(r, opt("HOT_WORDS", [])) for r in fit(wrap(text, main_font, limit), main_font))
        events.append((start, end, "Main", rf"{{\an2\pos({cx},{main_y + main_size // 2})\fad(45,25)}}" + r"\N".join(rows)))
    for start, end, text in _outside_big(load_json("second.json"), big_spans):
        events.append((start, end, "Second", second_line(text)))
    for start, end, item in big:
        rows = fit(item["lines"] if fmt == "V" else [" ".join(item["lines"])], big_font)
        y = big_y - (len(rows) - 1) * big_size // 2
        pop = r"\fad(30,40)\fscx124\fscy124\t(0,110,0.6,\fscx100\fscy100)"
        text = r"\N".join(_highlight(r, item.get("hot", [])) for r in rows)
        events.append((start, end, "Big", rf"{{\an5\pos({cx},{y}){pop}}}{text}"))
        if item.get("second"):
            events.append((start, end, "Second", second_line(item["second"])))

    def stamp(t):
        return f"{int(t // 3600)}:{int(t // 60) % 60:02d}:{t % 60:05.2f}"

    def style(name, face, size, bold, outline):
        return f"Style: {name},{face},{size},&H00FFFFFF,&H20101010,&H78000000,{bold},1,1,{outline},2"

    text = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Spacing, BorderStyle, Outline, Shadow",
        style("Main", "Noto Sans CJK SC", main_size, -1, 4),
        style("Second", "Noto Sans CJK SC", second_size, -1, 3),
        style("Big", "Noto Sans CJK SC Black", big_size, 0, 6),
        "[Events]",
        "Format: Layer, Start, End, Style, Text",
    ]
    text += [f"Dialogue: 0,{stamp(a)},{stamp(b)},{name},{body}" for a, b, name, body in sorted(events)]
    path = WORK / f"{fmt}.ass"
    path.write_text("\n".join(text), encoding="utf-8")
    return path

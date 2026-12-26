"""画面合成：人像取景、网页卡片、划线、特效。给一帧原片和一个时间，还一帧成片。

竖屏(V)：平时照原片的构图铺满；出网页时网页在上，人缩小挪到下面，底下压暗。
横屏(H)：平时人在中间，竖着拍的原片两边不够，用他自己的背景虚化补上；出网页时网页在左，人挪到右边。
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import SEGMENTS, load_json, opt, plan, to_output, to_source, ui_font

cv2.setNumThreads(2)

if not plan.FACE:
    raise SystemExit("plan.py 里的 FACE 还没填。先用 koubou.py frames 抽几帧，量出脸在哪、多宽。")
SRC_W, SRC_H = plan.SIZE
FACE_X, FACE_Y, FACE_W = plan.FACE

# 版式是按脸宽 440 像素的原片调出来的。换了原片，按脸宽折算，人在画面里还是一样大
SCALE = 440 / FACE_W

# full  平时，原片铺不满画面的时候：(放大几倍, 脸放在画面的 x, y)。铺得满的，照原片自己的构图来
# side  出网页时：同上
# card  网页卡片：(宽, 最高, 中心 x, 中心 y)
# 哪一项不合适，在 plan.py 里写 LAYOUT 单独改那一项
LAYOUT = {
    "V": dict(size=(1080, 1920), full=(1.5, 540, 705), side=(0.90, 540, 1063), card=(1000, 545, 540, 425), feather=64, label=30, backdrop_blur=4.2),
    "H": dict(size=(1920, 1080), full=(1.22, 960, 506), side=(1.22, 1490, 506), card=(1010, 800, 575, 470), feather=84, label=26, backdrop_blur=6.5),
}
for _fmt, _change in opt("LAYOUT", {}).items():
    LAYOUT[_fmt].update(_change)

MARKER = (255, 222, 70)  # 荧光笔的颜色
MARKER_FRAME = (255, 214, 50)  # 深色网页上改用黄框


# ---- 缓动 --------------------------------------------------------------------


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def ease_out(u):
    return 1 - (1 - min(1.0, max(0.0, u))) ** 3


def smooth_array(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


# ---- 调色 --------------------------------------------------------------------

# gain 红绿蓝各乘多少；contrast 反差；saturation 饱和度；sharpen 锐化。默认只加一点反差和锐化
GRADE = {"gain": (1.0, 1.0, 1.0), "contrast": 0.10, "saturation": 1.0, "sharpen": 0.55, **opt("GRADE", {})}
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _tone_curve(contrast, gain):
    v = np.clip(np.arange(256) / 255.0 * gain, 0, 1)
    return np.clip((v + 2 * contrast * (v - 0.5) * v * (1 - v)) * 255 + 0.5, 0, 255).astype(np.uint8)


_TONE = np.dstack([_tone_curve(GRADE["contrast"], g) for g in GRADE["gain"]]).reshape(1, 256, 3)
_SATURATION = np.float32(GRADE["saturation"] * np.eye(3) + (1 - GRADE["saturation"]) * _LUMA)
_COLD = np.float32([[0.30, 0.36, 0.10], [0.13, 0.68, 0.14], [0.12, 0.34, 0.80]])


def grade(frame):
    frame = cv2.transform(cv2.LUT(frame, _TONE), _SATURATION)
    k = GRADE["sharpen"]
    return cv2.addWeighted(frame, 1 + k, cv2.GaussianBlur(frame, (0, 0), 1.15), -k, 0) if k else frame


# ---- 贴图 --------------------------------------------------------------------


def paste(canvas, picture, alpha, x, y):
    """按透明度把 picture（一张图，或者一个灰度值）贴到 (x, y)，出画面的部分裁掉。"""
    height, width = canvas.shape[:2]
    h, w = alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    part = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
    under = canvas[y0:y1, x0:x1].copy()
    a = np.ascontiguousarray(alpha[part]).astype(np.float32)
    if np.isscalar(picture):
        over = np.full_like(under, picture)
    else:
        over = np.ascontiguousarray(picture[part]).astype(under.dtype)
    canvas[y0:y1, x0:x1] = cv2.blendLinear(over, under, a, 1 - a)


def rounded_mask(w, h, r=22):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - r - 1), 255, -1)
    for x in (r, w - r - 1):
        for y in (r, h - r - 1):
            cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA)
    return (m / 255.0).astype(np.float32)


# ---- 网页截图 ----------------------------------------------------------------


def _pixelate_circle(img, cx, cy, r):
    """头像打码。"""
    top, left = max(0, cy - r), max(0, cx - r)
    area = img[top : cy + r, left : cx + r].copy()
    h, w = area.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (cx - left, cy - top), r - 2, 255, -1, cv2.LINE_AA)
    mask = (mask / 255.0)[..., None]
    coarse = cv2.resize(cv2.resize(area, (7, 7), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
    img[top : cy + r, left : cx + r] = cv2.GaussianBlur(coarse, (0, 0), 3) * mask + area * (1 - mask)


class Page:
    """一张网页截图。头像打码；写了 blur 的，除了 keep 里的块，别的字都虚掉。"""

    def __init__(self, name):
        if name not in opt("PAGES", {}):
            raise SystemExit(f"plan.py 的 PAGES 里没有登记这张截图：{name}")
        spec = plan.PAGES[name]
        img = cv2.imread(f"mat/{name}.png")
        if img is None:
            raise SystemExit(f"找不到截图 mat/{name}.png")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.label = spec.get("label", "")
        avatars = spec.get("avatars", [])
        for cx, cy, r in avatars:
            _pixelate_circle(img, cx, cy, r)
        pad_x, pad_y = self.offset = spec.get("pad", (0, 0))
        edge = [int(v) for v in np.median(img[:, :3].reshape(-1, 3), 0)]
        self.sharp = img = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=edge)
        self.h, self.w = img.shape[:2]
        sigma = spec.get("blur", 0)
        self.blurred = cv2.GaussianBlur(img, (0, 0), sigma) if sigma else img
        if sigma:
            clear = list(spec.get("keep", [])) + [(max(0, cx - r), max(0, cy - r), 2 * r, 2 * r) for cx, cy, r in avatars]
            for x, y, w, h in clear:
                box = np.s_[y + pad_y : y + pad_y + h, x + pad_x : x + pad_x + w]
                self.blurred[box] = img[box]


class Appearance:
    """一张网页的一次出场：什么时候进出、镜头怎么推、什么时候划线。"""

    def __init__(self, show, layout):
        self.page = page = Page(show["page"])
        self.t0, self.t1 = to_output(show["start"]), to_output(show["end"])
        dx, dy = page.offset
        camera = show.get("camera") or [(show["start"], page.w / 2 - dx, page.h / 2 - dy, page.w)]
        self.camera = [(to_output(t), x + dx, y + dy, float(min(w, page.w))) for t, x, y, w in camera]
        self.marks = [(to_output(t), [(x + dx, y + dy, w, h) for x, y, w, h in boxes]) for t, boxes in show.get("marks", [])]
        width, max_height = layout["card"][:2]
        widest, closest = max(c[3] for c in self.camera), min(c[3] for c in self.camera)
        self.w = width
        self.h = int(min(max_height, page.h * width / widest)) // 2 * 2
        self.zoom = width / closest * 1.02  # 先放大到最近的那个镜头，后面只缩不放，字不糊
        how = cv2.INTER_AREA if self.zoom < 1 else cv2.INTER_CUBIC
        self.blurred, self.sharp = (cv2.resize(i, None, fx=self.zoom, fy=self.zoom, interpolation=how) for i in (page.blurred, page.sharp))
        self.mask = rounded_mask(self.w, self.h)

    def _view(self, t):
        """这一刻镜头对着网页的哪里：左上角 x、y 和宽度。"""
        keys = self.camera
        x, y, w = keys[0][1:] if t <= keys[0][0] else keys[-1][1:]
        for a, b in zip(keys, keys[1:]):
            if a[0] <= t <= b[0]:
                u = smooth((t - a[0]) / max(1e-3, b[0] - a[0]))
                x, y, w = (a[i] + (b[i] - a[i]) * u for i in (1, 2, 3))
                break
        w *= 1 - 0.022 * min(1, max(0, (t - self.t0) / max(4, self.t1 - self.t0)))  # 一直有一点很慢的推近
        h = w * self.h / self.w
        x = min(max(0, x - w / 2), max(0, self.page.w - w))
        y = min(max(0, y - h / 2), max(0, self.page.h - h))
        return x, y, w

    def picture(self, t):
        x, y, w = self._view(t)
        z = self.w / w
        move = np.float32([[z / self.zoom, 0, -x * z], [0, z / self.zoom, -y * z]])

        def look(img):
            return cv2.warpAffine(img, move, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        card = look(self.blurred)
        active = [m for m in self.marks if t >= m[0]]
        if not active:
            return card
        sharp = look(self.sharp)
        card = cv2.convertScaleAbs(card, alpha=1 - 0.11 * smooth((t - active[0][0]) / 0.35))
        for start, boxes in active:
            self._draw_marks(card, sharp, x, y, z, t - start, boxes)
        return card

    def _draw_marks(self, card, sharp, x, y, z, age, boxes):
        """荧光笔从左往右划过去，划到的字变清楚。"""
        total = sum(b[2] for b in boxes)
        inked = age / (0.30 + 0.00045 * total) * total
        for bx, by, bw, bh in boxes:
            part = min(1.0, max(0.0, inked / bw))
            inked -= bw
            x1, x2 = (min(self.w, max(0, int(round((v - x) * z)))) for v in (bx - 9, bx - 9 + (bw + 18) * part))
            y1, y2 = (min(self.h, max(0, int(round((v - y) * z)))) for v in (by - 8, by + bh + 8))
            if part <= 0 or x2 - x1 < 2 or y2 - y1 < 2:
                continue
            words = sharp[y1:y2, x1:x2]
            if words.mean() < 110:
                card[y1:y2, x1:x2] = words
                cv2.rectangle(card, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), MARKER_FRAME, 4, cv2.LINE_AA)
            else:
                card[y1:y2, x1:x2] = cv2.multiply(words, np.full_like(words, MARKER), scale=1 / 255.0)


# ---- 整个画面 ----------------------------------------------------------------


def _merge(spans, gap):
    """挨得近的时段并成一段。"""
    merged = []
    for start, end in spans:
        if merged and start - merged[-1][1] < gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


class Composer:
    def __init__(self, fmt):
        self.fmt = fmt
        self.vertical = fmt == "V"
        self.layout = LAYOUT[fmt]
        self.width, self.height = self.layout["size"]
        self.full = self._full_frame()
        self.shows = sorted((Appearance(s, self.layout) for s in opt("SHOWS", [])), key=lambda s: s.t0)
        self.page_on = _merge([(s.t0, s.t1) for s in self.shows], 0.55)
        self.big = _merge(sorted((to_output(b["start"]), to_output(b["end"])) for b in opt("BIG", [])), 0.12)
        self.cuts = self._reframe_points()
        rng = np.random.default_rng(3)
        grain = rng.integers(0, 4, (self.height // 2, self.width // 2, 1), np.uint8)
        self.grain = cv2.resize(np.repeat(grain, 3, 2), (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        self.floor = (1 - 0.86 * np.clip((np.arange(300, dtype=np.float32) - 70) / 170, 0, 1) ** 1.3)[:, None, None]
        self.shadows, self.labels = {}, {}
        for show in self.shows:
            self._draw_label(show.page.label)

    def _reframe_points(self):
        """在哪些时刻换景别：每个接缝都换；一段说得久，过 5 秒在句头再换一次。"""
        joins = [out for out, _, _ in SEGMENTS[1:]]
        lines = [line[0] for line in load_json("subs.json")]
        points = [0.0]
        for t, is_join in sorted([(j, 1) for j in joins] + [(s, 0) for s in lines]):
            long_enough = t - points[-1] > 5.2 and all(abs(t - j) > 1.2 for j in joins)
            if (is_join or long_enough) and t - points[-1] > 0.25:
                points.append(t)
        return points

    def _draw_label(self, text):
        size = self.layout["label"]
        font = ui_font("Bold", size)
        img = Image.new("L", (int(font.getlength(text)) + 24, size + 26))
        ImageDraw.Draw(img).text((12, 6), text, font=font, fill=255)
        ink = np.float32(img) / 255
        self.labels[text] = ink, np.clip(cv2.GaussianBlur(ink, (0, 0), 4) * 1.5, 0, 1) * 0.62

    # -- 人像 --

    def _full_frame(self):
        """平时怎么取景，返回 (放大几倍, 脸在画面的 x, y)。

        原片铺得满画面的，照它本来的构图铺满，脸尽量居中；横屏里放竖着拍的原片，铺满就只剩一张脸了，改成按脸的大小摆。
        """
        zoom, x, y = self.layout["full"]
        if not self.vertical and SRC_W < SRC_H * 1.6:
            return zoom * SCALE * opt("ZOOM", 1.0), x, y
        zoom = max(self.width / SRC_W, self.height / SRC_H) * max(1.0, opt("ZOOM", 1.0))
        left = min(0, max(self.width - SRC_W * zoom, x - FACE_X * zoom))
        top = min(0, max(self.height - SRC_H * zoom, y - FACE_Y * zoom))
        return zoom, left + FACE_X * zoom, top + FACE_Y * zoom

    def _framing(self, t):
        """人像怎么取景。返回放大倍数、原片左上角的位置，以及给网页让位让了多少（0 到 1）。"""
        aside = max([0.0] + [smooth((t - a + 0.10) / 0.46) * (1 - smooth((t - b + 0.06) / 0.42)) for a, b in self.page_on])
        i = max(k for k, cut in enumerate(self.cuts) if cut <= t + 1e-6)
        push = 1 + (0.0, 0.075)[i % 2] + 0.0028 * min(t - self.cuts[i], 9)
        for a, b in self.big:  # 大字弹出来的时候，脸跟着推近
            if a - 0.02 <= t <= b + 0.18:
                push = max(push, 1.075 + 0.085 * ease_out((t - a + 0.02) / 0.14) * (1 - smooth((t - b) / 0.18)))

        (full, full_x, full_y), (side, side_x, side_y) = self.full, self.layout["side"]
        near = full * (1 + (push - 1) * (1 if self.vertical else 0.85))
        far = side * SCALE * (1 + (push - 1) * 0.3)
        zoom = math.exp(math.log(near) * (1 - aside) + math.log(far) * aside)

        dx = dy = 0
        for moment in opt("SHAKE", []):
            d = t - to_output(moment)
            if 0 <= d < 0.42:
                k = (1 - d / 0.42) ** 2
                dx += 11 * k * math.sin(d * 92)
                dy += 9 * k * math.cos(d * 77)
        for start, _ in opt("COLD", []):
            d = t - to_output(start)
            if 0 <= d <= 0.9:
                dx += 3.2 * (1 - d / 0.9) * math.sin(d * 120)

        x = full_x + (side_x - full_x) * aside - FACE_X * zoom + dx
        y = full_y + (side_y - full_y) * aside - FACE_Y * zoom + dy
        if self.vertical and aside > 0:  # 手碰到原片左右边框的时候，人贴着画面那一边走，不露出被切断的手
            src = to_source(t)
            for a, b, edge in opt("AT_EDGE", []):
                pull = aside * smooth((src - a + 0.4) / 0.4) * (1 - smooth((src - b) / 0.4))
                x += -max(0, x) * pull if edge == "L" else max(0, self.width - x - SRC_W * zoom) * pull
        if self.vertical and aside < 1e-3:
            x = min(0, max(self.width - SRC_W * zoom, x))
            y = min(0, max(self.height - SRC_H * zoom, y))
        return zoom, x, y, aside

    def _person(self, frame, t):
        width, height = self.width, self.height
        zoom, x, y, aside = self._framing(t)
        right, bottom = x + SRC_W * zoom, y + SRC_H * zoom
        frame = grade(frame)
        if x <= 0 and y <= 0 and right >= width and bottom >= height:
            move = np.float32([[zoom, 0, x], [0, zoom, y]])
            return cv2.warpAffine(frame, move, (width, height), flags=cv2.INTER_CUBIC), aside

        canvas = self._backdrop(frame, zoom, x, y, right, aside)
        x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
        x1, y1 = min(width, math.ceil(right)), min(height, math.ceil(bottom))
        move = np.float32([[zoom, 0, x - x0], [0, zoom, y - y0]])
        person = cv2.warpAffine(frame, move, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        soft = self.layout["feather"]  # 四边羽化，和背景接上
        across, down = np.ones(x1 - x0, np.float32), np.ones(y1 - y0, np.float32)
        xs, ys = np.arange(x0, x1), np.arange(y0, y1)
        if x > 0:
            across *= smooth_array((xs - x - 1) / soft)
        if right < width:
            across *= smooth_array((right - 1 - xs) / soft)
        if y > 0:
            down *= smooth_array((ys - y - 1) / soft / 1.3)
        if bottom < height:
            down *= smooth_array((bottom - 1 - ys) / soft)
        alpha = np.outer(down, across).astype(np.float32)
        canvas[y0:y1, x0:x1] = cv2.blendLinear(person, canvas[y0:y1, x0:x1].copy(), alpha, 1 - alpha)
        return canvas, aside

    def _backdrop(self, frame, zoom, x, y, right, aside):
        """人两边空出来的地方，用他自己的背景虚化补上，越远越暗。"""
        width, height, step = self.width, self.height, 16
        w, h = width // step + 1, height // step + 1
        q = zoom * SRC_W / 90 / step
        small = cv2.resize(frame, (90, SRC_H * 90 // SRC_W), interpolation=cv2.INTER_AREA)
        move = np.float32([[q, 0, x / step], [0, q, y / step]])
        small = cv2.warpAffine(small, move, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        small = cv2.GaussianBlur(small, (0, 0), self.layout["backdrop_blur"])
        canvas = cv2.resize(small, (w * step, h * step), interpolation=cv2.INTER_LINEAR)[:height, :width]
        xs = np.arange(width, dtype=np.float32)
        away = np.maximum(np.maximum(x - xs, xs - right), 0)
        if self.vertical:
            light = 1 - (0.10 + 0.10 * np.clip(away / 300, 0, 1)) * aside
        else:
            light = 0.96 - 0.46 * np.clip(away / 900, 0, 1) ** 0.8
        light = np.broadcast_to(light[None, :, None], (height, width, 3)).astype(np.float32)
        return cv2.add(cv2.multiply(canvas, light, dtype=cv2.CV_8U), self.grain)

    # -- 网页卡片 --

    def _follows(self, i):
        """第 i 张网页是不是紧接着前一张换上来的。"""
        return 0 < i < len(self.shows) and abs(self.shows[i - 1].t1 - self.shows[i].t0) < 0.05

    def _put_card(self, canvas, i, t):
        show = self.shows[i]
        age, left = t - show.t0, show.t1 - t
        if self._follows(i):
            alpha, slide, scale = smooth(age / 0.18), 0.0, 1.0
        else:
            e = ease_out(age / 0.42)
            alpha, slide, scale = min(1, age / 0.20), (1 - e) * 56, 0.965 + 0.035 * e
        if not self._follows(i + 1) and left < 0.30:
            e = smooth(1 - left / 0.30)
            alpha *= 1 - e
            slide += e * 38
        if alpha <= 0:
            return
        card, mask = show.picture(t), show.mask
        if scale < 0.9995:
            size = int(show.w * scale) // 2 * 2, int(show.h * scale) // 2 * 2
            card = cv2.resize(card, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, size)
        h, w = card.shape[:2]
        cx, cy = self.layout["card"][2:]
        x = int(round(cx - w / 2 - (0 if self.vertical else slide)))
        y = int(round(cy - h / 2 - (slide if self.vertical else 0)))
        margin = 60
        paste(canvas, 0, self._shadow(w, h, margin) * alpha, x - margin, y - margin + 16)
        paste(canvas, card, mask * alpha, x, y)
        ink, glow = self.labels[show.page.label]
        lx, ly = (x + w - ink.shape[1] - 2 if self.vertical else x + 2), y + h + 14
        paste(canvas, 0, glow * alpha, lx, ly)
        paste(canvas, 255, ink * alpha * 0.96, lx, ly)

    def _shadow(self, w, h, margin):
        if (w, h) not in self.shadows:
            m = np.zeros((h + 2 * margin, w + 2 * margin), np.float32)
            m[margin : margin + h, margin : margin + w] = 1
            small = cv2.GaussianBlur(cv2.resize(m, None, fx=0.25, fy=0.25), (0, 0), 5.5)
            self.shadows[w, h] = 0.42 * cv2.resize(small, (w + 2 * margin, h + 2 * margin))
        return self.shadows[w, h]

    # -- 一帧 --

    def frame(self, source, t):
        canvas, aside = self._person(source, t)
        if self.vertical and aside > 0.01:  # 竖屏出网页时底下压暗
            dark = np.broadcast_to(1 - (1 - self.floor) * np.float32(aside), (300, self.width, 3)).copy()
            canvas[-300:] = cv2.multiply(canvas[-300:], dark, dtype=cv2.CV_8U)
        for i, show in enumerate(self.shows):  # 换页时上一页先垫着，不露底
            if show.t1 <= t < show.t1 + 0.20 and self._follows(i + 1):
                cx, cy = self.layout["card"][2:]
                fade = show.mask * (1 - smooth((t - show.t1) / 0.20))
                paste(canvas, show.picture(show.t1), fade, round(cx - show.w / 2), round(cy - show.h / 2))
        for i, show in enumerate(self.shows):
            if show.t0 <= t < show.t1:
                self._put_card(canvas, i, t)
        for start, end in opt("COLD", []):  # 整屏变冷
            a, b = to_output(start), to_output(end)
            if a <= t <= b:
                k = smooth((t - a) / 0.10) * (1 - smooth((t - b + 0.8) / 0.8)) * 0.78
                look = np.eye(3, dtype=np.float32) * (1 - k) + _COLD * k
                canvas = cv2.convertScaleAbs(cv2.transform(canvas, look), alpha=1 - 0.10 * k)
        return canvas

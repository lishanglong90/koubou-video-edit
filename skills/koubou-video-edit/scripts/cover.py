"""封面：纯色底、粗黑字、本人抠图、底下一条黑带。竖的 1080x1440，横的 1920x1080。内容写在 plan.py 的 COVER。"""

import cv2
import numpy as np
import onnxruntime
from PIL import Image, ImageDraw

from common import MODELS, grab, plan, ui_font
from compose import FACE_X, FACE_Y, SCALE, Page, paste, rounded_mask

WHITE = (255, 255, 255)
f32 = np.float32


def cut_out(t, zoom):
    """从原片第 t 秒抠出人来，返回 (图, 透明度)。边缘半透明的地方换成旁边头发、衣服的颜色，不带着墙的颜色。"""
    img = grab(t).astype(f32)
    h, w = img.shape[:2]

    model = MODELS / "isnet-general-use.onnx"
    if not model.exists():
        raise SystemExit("没找到抠图模型。先跑 setup.sh，别带 --no-cover。")
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    feed = (cv2.resize(img / 255, (1024, 1024)) - 0.5).transpose(2, 0, 1)[None]
    mask = session.run(None, {session.get_inputs()[0].name: feed})[0][0, 0]
    mask = cv2.resize((mask - mask.min()) / (mask.max() - mask.min()), (w, h))
    alpha = np.clip((mask - 0.08) / 0.84, 0, 1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8))
    if count < 2:
        raise SystemExit(f"第 {t} 秒没抠出人来，换一帧试试。")
    person = (labels == 1 + np.argmax(stats[1:, 4])).astype(np.uint8)  # 只留最大的一块
    alpha *= cv2.dilate(person, np.ones((31, 31), np.uint8))

    core = (alpha > 0.93).astype(f32)
    nearby = cv2.GaussianBlur(img * core[..., None], (0, 0), 5) / (cv2.GaussianBlur(core, (0, 0), 5) + 1e-4)[..., None]
    solid = np.clip((alpha - 0.55) / 0.4, 0, 1)[..., None]
    img = img * solid + nearby * (1 - solid)

    x = img / 255  # 封面要比视频里亮一点、反差大一点
    img = (np.clip((x + 0.64 * (x - 0.5) * x * (1 - x)) * 1.05, 0, 1) * 255 * f32((0.985, 1.0, 1.02))).astype(f32)
    size = int(w * zoom), int(h * zoom)
    img = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)
    img = np.clip(img * 1.55 - cv2.GaussianBlur(img, (0, 0), 1.6) * 0.55, 0, 255)
    return img, np.clip(cv2.resize(alpha.astype(f32), size, interpolation=cv2.INTER_CUBIC), 0, 1)


def _shadow(canvas, alpha, x, y, strength, blur, dx, dy):
    pad = 3 * blur
    paste(canvas, 0, strength * cv2.GaussianBlur(np.pad(alpha, pad), (0, 0), blur), x + dx - pad, y + dy - pad)


def _text(canvas, x, y, text, size, color, centre=None):
    """写字，y 是字的底线。给了 centre（画面宽）就居中。返回写到哪里了。"""
    font = ui_font("Black", size)
    if centre:
        x = (centre - font.getlength(text)) / 2
    if x < 0 or x + font.getlength(text) > canvas.shape[1]:
        print(f"封面上这行字太宽，会出画面，改短或者把字号改小：{text}")
    img = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    ImageDraw.Draw(img).text((x, y), text, font=font, fill=color, anchor="ls")
    canvas[:] = np.array(img)
    return x + font.getlength(text)


def _colors():
    spec = plan.COVER
    return spec.get("background", (255, 209, 59)), spec.get("ink", (20, 20, 24))


def vertical(path="cover_vertical.png"):
    """竖封面：上面三行字，最后一行最大；人在中下；底下黑带一行白字。"""
    spec = plan.COVER
    background, ink = _colors()
    width, height, band = 1080, 1440, 1262
    canvas = np.zeros((height, width, 3), f32)
    canvas[:] = background
    (line1, size1), (line2, size2), (line3, size3) = spec["vertical"]
    _text(canvas, 66, 214, line1, size1, ink)
    _text(canvas, 66, 352, line2, size2, ink)
    _text(canvas, 0, 594, line3, size3, ink, centre=width)
    zoom = 0.93 * SCALE
    person, alpha = cut_out(spec["time"], zoom)
    face_x, face_y = spec.get("vertical_face", (540, 900))  # 头顶稍微压住大字的脚
    x, y = int(face_x - FACE_X * zoom), int(face_y - FACE_Y * zoom)
    _shadow(canvas, alpha, x, y, 0.32, 26, 18, 22)
    paste(canvas, person, alpha, x, y)
    canvas[band:] = ink
    _text(canvas, 0, 1368, *spec["vertical_band"], WHITE, centre=width)
    Image.fromarray(canvas.clip(0, 255).astype(np.uint8)).save(path)
    return path


def horizontal(path="cover_horizontal.jpg"):
    """横封面：左边三行字，下面可以放一块真截图；右边是人；底下黑带。"""
    spec = plan.COVER
    background, ink = _colors()
    width, height, band = 1920, 1080, 938
    canvas = np.zeros((height, width, 3), f32)
    canvas[:] = background
    for (text, size), y in zip(spec["horizontal"], (164, 372, 582)):
        _text(canvas, 90, y, text, size, ink)
    if spec.get("page"):
        name, top, (x, y, w, h) = spec["page"]
        page = Page(name)
        img = page.blurred.astype(f32)
        words = np.s_[y - 9 : y + h + 9, x - 10 : x + w + 10]
        img[words] = page.sharp[words] * f32((255, 214, 60)) / 255
        k = 964 / page.w
        img = cv2.resize(img[top : top + int(300 / k)], (964, 300), interpolation=cv2.INTER_AREA)
        mask = rounded_mask(964, 300, 20)
        _shadow(canvas, mask, 92, 632, 0.26, 20, 6, 10)
        paste(canvas, img, mask, 92, 632)
    zoom = 1.12 * SCALE
    person, alpha = cut_out(spec["time"], zoom)
    face_x, face_y = spec.get("horizontal_face", (1484, 512))
    x, y = int(face_x - FACE_X * zoom), int(face_y - FACE_Y * zoom)
    _shadow(canvas, alpha, x, y, 0.32, 26, 18, 22)
    paste(canvas, person, alpha, x, y)
    canvas[band:] = ink
    parts, size = spec["horizontal_band"]
    x = 92
    for text, hot in parts:
        x = _text(canvas, x, 1038, text, size, (255, 214, 60) if hot else WHITE)
    Image.fromarray(canvas.clip(0, 255).astype(np.uint8)).save(path, quality=95)
    return path

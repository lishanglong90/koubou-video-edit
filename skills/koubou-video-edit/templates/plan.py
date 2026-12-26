# plan.py  这条片子怎么剪、画面怎么排。每条片子只改这个文件和 score.py。
# 时间都是源视频的秒，坐标都是图上的像素。每一项怎么写、怎么量，看 skill 里的 references/plan.md。

SOURCE = "source.mp4"
SIZE = (1080, 1920)
FACE = None  # 脸的中心 x、y 和脸宽，例如 (540, 700, 440)。用 koubou.py frames 抽几帧，对着坐标格量

# 留下的段。没写进来的都剪掉
KEEP = [(0.0, 10.0)]

# 网页截图：图放在 mat/名字.png
PAGES = {
    # "post": dict(label="某某网  2026.1.1", blur=6.5, keep=[(130, 30, 700, 90)], avatars=[(80, 76, 42)]),
}
SHOWS = [
    # dict(page="post", start=12.0, end=16.5,
    #      camera=[(12.0, 600, 330, 1200), (13.0, 420, 200, 820)],
    #      marks=[(12.7, [(286, 178, 148, 46)])]),
]

# 大字和点黄的词
BIG = [
    # dict(start=31.0, end=32.4, lines=["这一步", "千万别省"], hot=["千万别省"], second="Don't skip this step"),
]
HOT_WORDS = []

# 特效，用得上再写
COLD = []  # 整屏变冷：[(起, 止)]
SHAKE = []  # 画面抖一下：[秒]

# 配乐要高要低：[(起, 止, 从多少 dB, 到多少 dB)]，走到止就停在后一个数上，等下一条再变。一开始是 -5.6
MUSIC_LEVEL = []

COVER = dict(
    time=3.0,  # 抠人用源视频的第几秒，挑正脸、睁着眼的
    vertical=[("第一行", 118), ("第二行", 116), ("最大这行", 230)],
    vertical_band=("黑带里的一行白字", 66),
    # 要横封面，再写这几项：
    # horizontal=[("小字一行", 78), ("大字一行", 196), ("大字二行", 196)],
    # horizontal_band=([("白字", 0), ("黄字", 1), ("白字", 0)], 84),
    # page=("post", 0, (286, 178, 148, 46)),
)

# 平时用不着，画面不对劲再加：ZOOM、LAYOUT、HOLD_FRAME、AT_EDGE、GRADE、VOICE_EQ、VIDEO_DENOISE

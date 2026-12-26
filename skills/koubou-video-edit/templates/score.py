# score.py  这条片子的配乐，照着他的话一段一段排。时间都是源视频的秒。
# 有哪些写法、各适合什么地方，看 skill 里的 references/music.md。
from music import *

# bars(0, 15, "Am Am F E", "sus", 0.95)        # 开头出了件事，悬着
# bars(20, 45, "Am F Dm E", "sneak", 0.95)     # 讲怪事，踮着脚逗
# bars(45, 80, "Am F C E", "inv", 0.9)         # 摆证据，一步步往下查
# chill(80.5)                                  # 心里一紧的那一句
# bars(84, 110, "Am F Dm E", "drive", 0.85)    # 事情闹大
# bars(110, 140, "Am F C G", "calm")           # 讲道理
# ending(build=140, quiet=165, last=172)       # 由轻到满，最后那句话上收住

finish(hits=[])

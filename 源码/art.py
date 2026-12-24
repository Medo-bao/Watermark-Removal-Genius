"""程序图标、工具线稿与工作区的纸质插画。所有尺寸均从同一组绘制坐标缩放。"""

from functools import lru_cache
from math import sin, pi
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageColor, ImageOps

ACCENT = "#DE502D"
INK = "#202638"
MUTED = "#636B7E"
BG = "#F6F6F5"
LINE = "#E5E5E5"
TINT = "#FFF0E9"
WHITE = "#FFFFFF"

# 主色、选中底、辅助色、左上光、右下光、工作台底色。
THEMES = {
    "日落": (ACCENT, TINT, "#535FAD", "#FFE3D1", "#DFE4FA", "#FCF9F7"),
    "雾蓝": ("#2665CF", "#EAF2FF", "#7F59BE", "#D4E9FE", "#E5DBFB", "#F7F9FE"),
    "紫藤": ("#8151C5", "#F3ECFF", "#B8446C", "#E6DBFE", "#FFDBDD", "#FCF8FE"),
}


def desk(width, height, dot, theme):
    """小尺寸光场放大后叠加点阵，不改变预览图的颜色。"""
    _, _, _, warm, cool, paper = THEMES[theme]
    y, x = np.mgrid[0:1:70j, 0:1:94j]
    base = np.array(ImageColor.getrgb(paper))
    field = np.broadcast_to(base, (*x.shape, 3)).copy().astype(float)
    for a, b, tone in ((0.25, 0.12, warm), (0.83, 0.78, cool)):
        shade = np.exp(-((x - a) ** 2 + (y - b) ** 2) * 5.1) * 0.82
        field += shade[:, :, None] * (np.array(ImageColor.getrgb(tone)) - base)
    image = Image.fromarray(field.astype(np.uint8)).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    dots = ImageDraw.Draw(image, "RGBA")
    r = max(1, dot // 14)
    for row in range(height // 2 % dot, height, dot):
        for col in range(width // 2 % dot, width, dot):
            if ((col / width - 0.5) / 0.32) ** 2 + ((row / height - 0.5) / 0.38) ** 2 > 1:
                dots.ellipse((col, row, col + r, row + r), fill=(83, 79, 117, 34))
    return image


def brand(color=ACCENT):
    im = Image.new("RGBA", (512, 512))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8, 8, 504, 504), 129, fill=color)
    d.polygon([(97, 288), (212, 173), (357, 318), (275, 400), (209, 400)], fill="#FFE9D3")
    d.polygon([(230, 155), (286, 99), (431, 244), (375, 300)], fill=WHITE)
    d.line([(215, 400), (425, 400)], fill=WHITE, width=24)
    star(d, 124, 129, 51, WHITE)
    return im


def star(d, x, y, r, color):
    d.polygon(
        [
            (x + r * a, y + r * b)
            for a, b in [
                (0, -1),
                (0.26, -0.26),
                (1, 0),
                (0.26, 0.26),
                (0, 1),
                (-0.26, 0.26),
                (-1, 0),
                (-0.26, -0.26),
            ]
        ],
        fill=color,
    )


def icon(key, color, size):
    """24 单位网格，圆头描边，避免系统字体缺少符号。"""
    s = 6
    im = Image.new("RGBA", (24 * s, 24 * s))
    d = ImageDraw.Draw(im)
    weight = 10

    def line(*a):
        pts = [(x * s, y * s) for x, y in zip(a[::2], a[1::2])]
        d.line(pts, fill=color, width=weight, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)

    def rect(x, y, u, v, r=2, fill=None):
        d.rounded_rectangle(
            (x * s, y * s, u * s, v * s), r * s, outline=color, width=weight, fill=fill
        )

    if key == "image":
        rect(2, 3, 22, 21, 4)
        d.ellipse((6 * s, 7 * s, 10 * s, 11 * s), fill=color)
        line(3, 17, 8, 13, 11.5, 16, 16.5, 10.5, 21, 15)
    elif key == "pdf":
        line(14, 2, 5, 2, 5, 22, 19, 22, 19, 7, 14, 2, 14, 8, 19, 8)
        line(8.5, 12.5, 15.5, 12.5)
        line(8.5, 16.5, 13.5, 16.5)
    elif key == "folder":
        line(2.5, 18, 2.5, 5, 3.5, 4, 9, 4, 11.5, 6.5, 19.5, 6.5, 20, 7, 20, 10)
        line(2.5, 19, 5, 10, 22, 10, 19.5, 19, 2.5, 19)
    elif key == "box":
        for x in (3, 21):
            for y in (3, 21):
                line(x + (4 if x == 3 else -4), y, x, y, x, y + (4 if y == 3 else -4))
        for y in (3, 21):
            line(11, y, 13, y)
            line(y, 11, y, 13)
    elif key == "brush":
        line(8, 13, 17.5, 3, 19.5, 2.5, 21.5, 4.5, 21, 6.5, 11, 16, 8, 13)
        line(8, 13, 5, 14, 4, 18, 2, 20, 6, 20.5, 9, 20, 11, 18, 11, 16)
    elif key in ("protect", "local"):
        line(
            12, 2, 20, 5, 20, 11, 19, 15, 16.5, 18.5, 12, 21.5, 7.5, 18.5, 5, 15, 4, 11, 4, 5, 12, 2
        )
        line(8.5, 11.5, 11, 14, 15.5, 9)
    elif key == "export":
        line(12, 2.5, 12, 15, 7.5, 10.5)
        line(12, 15, 16.5, 10.5)
        line(3.5, 14, 3.5, 19, 5, 20.5, 19, 20.5, 20.5, 19, 20.5, 14)
    elif key == "reset":
        d.arc((21, 21, 124, 124), -130, 164, fill=color, width=weight)
        line(3.5, 3.5, 3.5, 9.5, 9.5, 9.5)
    elif key == "undo":
        line(8, 5, 2.5, 10.5, 8, 16)
        line(3, 10.5, 14, 10.5, 17, 11, 19, 12.5, 20.5, 15, 20.5, 19)
    elif key == "queue":
        rect(2, 3, 22, 9, 2)
        rect(2, 14, 22, 20, 2)
        line(5.5, 6, 6.5, 6)
        line(5.5, 17, 6.5, 17)
    elif key == "fit":
        for x in (3, 21):
            for y in (3, 21):
                line(x + (5 if x == 3 else -5), y, x, y, x, y + (5 if y == 3 else -5))
        rect(7, 8, 17, 16, 1)
    elif key == "check":
        line(4, 12, 9, 17, 20, 6)
    elif key in ("plus", "minus"):
        line(4, 12, 20, 12)
        if key == "plus":
            line(12, 4, 12, 20)
    elif key in ("left", "right", "down", "up"):
        line(9, 5.5, 15.5, 12, 9, 18.5)
        im = im.rotate({"right": 0, "down": -90, "left": 180, "up": 90}[key])
    elif key == "arrow":
        line(5, 19, 18, 6, 7, 6)
        line(18, 6, 18, 17)
    elif key == "filter":
        line(3, 7, 7, 7)
        rect(7, 4, 13, 10, 3)
        line(13, 7, 21, 7)
        line(3, 17, 12, 17)
        rect(12, 14, 18, 20, 3)
        line(18, 17, 21, 17)
    elif key == "info":
        rect(2, 2, 22, 22, 10)
        line(12, 11, 12, 17)
        line(12, 7, 12, 7.3)
    elif key == "select":
        line(3, 18, 3, 5, 4, 4, 10, 4, 12, 6, 20, 6, 21, 7, 21, 11)
        line(3, 18, 4, 19, 10, 19)
        line(13, 15.5, 21, 15.5)
        line(17, 11.5, 17, 19.5)
    else:
        raise ValueError(key)
    return im.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def landscape():
    """用层叠山脊、湖光和树影绘制空白状态的封面。"""
    w, h = 700, 452
    rng = Random(712)
    sky = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(sky)

    def wash(start, end, top, bottom):
        for y in range(top, bottom):
            u = (y - top) / (bottom - top)
            d.line(
                (0, y, w, y),
                fill=tuple(
                    round(a * (1 - u) + b * u)
                    for a, b in zip(ImageColor.getrgb(start), ImageColor.getrgb(end))
                ),
            )

    wash("#FF9C68", "#FFE8C4", 0, 318)
    d.ellipse((396, 43, 592, 239), fill="#FFF3D0")
    for x, y, span in [(0, 92, 240), (435, 139, 285), (520, 116, 125), (109, 137, 132)]:
        d.polygon(
            [
                (x, y),
                (x + span * 0.43, y - 6),
                (x + span * 0.50, y - 3),
                (x + span * 0.7, y - 5),
                (x + span, y),
            ],
            fill="#FFE2B7",
        )
    for x, y, z in [(172, 58, 15), (216, 85, 10), (148, 97, 7)]:
        d.line(
            [(x - z, y - 4), (x - 4, y - 3), (x, y), (x + 5, y - 5), (x + z, y - 8)],
            fill="#6B4548",
            width=3,
        )

    def hills(anchors, color, amount):
        ridge = []
        for (x, y), (u, v) in zip(anchors, anchors[1:]):
            for a in range(x, u, 3):
                t = (a - x) / (u - x)
                ridge.append(
                    (
                        a,
                        y
                        + (v - y) * t
                        + sin(pi * t) * (sin(t * 11) * 3 + rng.uniform(-amount, amount)),
                    )
                )
        d.polygon(ridge + [(w, 342), (0, 342)], fill=color)

    hills(
        [
            (0, 175),
            (68, 147),
            (134, 180),
            (255, 132),
            (348, 184),
            (477, 227),
            (615, 163),
            (701, 187),
        ],
        "#EF9272",
        4,
    )
    hills(
        [(0, 249), (171, 173), (207, 178), (320, 85), (429, 177), (573, 245), (701, 211)],
        "#A45756",
        4,
    )
    d.polygon(
        [(145, 216), (319, 83), (367, 123), (420, 187), (314, 142), (225, 213)], fill="#D86846"
    )
    d.polygon(
        [
            (214, 168),
            (263, 131),
            (320, 83),
            (364, 119),
            (391, 151),
            (361, 137),
            (381, 162),
            (339, 135),
            (328, 140),
            (304, 124),
            (268, 160),
            (278, 136),
        ],
        fill="#FFE1BD",
    )
    hills(
        [
            (0, 160),
            (95, 207),
            (178, 228),
            (277, 244),
            (397, 215),
            (502, 252),
            (592, 224),
            (701, 205),
        ],
        "#8C4C53",
        3,
    )
    hills(
        [(0, 235), (79, 255), (202, 280), (351, 266), (496, 235), (603, 193), (701, 170)],
        "#5B424F",
        4,
    )
    hills([(0, 208), (154, 265), (253, 283), (374, 302), (538, 266), (701, 260)], "#3E3748", 3)
    wash("#F9AA75", "#CE6449", 303, h)
    for i in range(135):
        x, y = rng.randrange(w), rng.randrange(304, h)
        d.line(
            (x, y, x + rng.randint(3, 66), y),
            fill=rng.choice(["#E48861", "#F4AA7C", "#DE7855"]),
            width=rng.randrange(1, 4),
        )
    for y in range(304, 447, 5):
        span = (y - 300) * 0.53 + rng.randrange(4, 32)
        x = 481 + rng.randrange(-30, 30)
        d.line((x - span, y, x + span, y), fill="#FFD59E", width=rng.randint(1, 4))

    def pine(x, y, height, ink):
        d.line((x, y, x, y - height), fill=ink, width=max(1, height // 28))
        for i in range(7):
            offset = i * height * 0.107
            span = (i + 2) * height * 0.022
            top = y - height + offset
            d.polygon(
                [
                    (x, top),
                    (x - span, top + height * 0.24),
                    (x, top + height * 0.21),
                    (x + span, top + height * 0.25),
                ],
                fill=ink,
            )

    for right, span, ink, base in [(True, 214, "#363343", 328), (False, 362, "#262838", 378)]:
        edge = []
        for k in range(0, span, 3):
            x = w - k if right else k
            y = base - 74 * (1 - k / span) ** 1.4 + rng.randrange(-2, 3)
            edge.append((x, y))
            if rng.random() > 0.25:
                pine(x, y + 3, round(rng.uniform(12, 100) * (1 - k / span) ** 0.7), ink)
        d.polygon(edge + [(edge[-1][0], base), (edge[0][0], base)], fill=ink)
    d.polygon([(0, 320), (117, 354), (226, 417), (325, 452), (0, 452)], fill="#202434")
    for x, y, size in [(44, 360, 221), (100, 384, 156), (168, 409, 94)]:
        pine(x, y, size, "#202434")
    grain = np.random.default_rng(12).normal(0, 4.6, (h, w, 1)).astype(np.int16)
    return Image.fromarray(np.clip(np.asarray(sky) + grain, 0, 255).astype(np.uint8))


def splash(is_pdf, theme):
    art = Image.new("RGBA", (1260, 800))

    def put(obj, x, y, angle, blur=22):
        item = obj.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        left, top = x - item.width // 2, y - item.height // 2
        shadow = Image.new("RGBA", art.size)
        shadow.paste(
            "#462318",
            (left, top + 20, left + item.width, top + 20 + item.height),
            item.getchannel("A").point(lambda n: int(n * 0.20)),
        )
        art.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(blur)))
        art.alpha_composite(item, (left, top))

    def paper(size, color):
        im = Image.new("RGBA", size)
        ImageDraw.Draw(im).rounded_rectangle(
            (0, 0, size[0] - 1, size[1] - 1), 27, fill=color, outline="#412C201A", width=1
        )
        return im

    photo = paper((684, 464), WHITE)
    photo.paste(landscape().resize((638, 412), Image.Resampling.LANCZOS), (23, 22))
    sheet = paper((424, 570), WHITE)
    d = ImageDraw.Draw(sheet)
    for i, width in enumerate((172, 323, 287, 330, 263)):
        y = 310 + i * 43
        d.rounded_rectangle(
            (47, y, 47 + width, y + (22 if i == 0 else 12)),
            6,
            fill="#31303D" if i == 0 else "#D6D3D1",
        )
    sheet.paste(landscape().resize((330, 207), Image.Resampling.LANCZOS), (47, 51))
    if is_pdf:
        put(paper((424, 561), "#FFC097"), 560, 376, 13)
        put(sheet, 644, 385, -5)
        tab = paper((205, 108), ACCENT)
        d = ImageDraw.Draw(tab)
        from PIL import ImageFont

        d.text(
            (103, 52), "PDF", font=ImageFont.truetype("arialbd.ttf", 62), fill=WHITE, anchor="mm"
        )
        put(tab, 465, 242, -5, 13)
    else:
        put(paper((608, 419), "#F2C6A1"), 571, 363, 14)
        put(paper((640, 438), "#FFFAEF"), 602, 388, 7)
        put(photo, 648, 420, -5)
    block = Image.new("RGBA", (173, 289))
    d = ImageDraw.Draw(block)
    d.rounded_rectangle((4, 0, 168, 287), 26, fill="#C6C0C4")
    d.rounded_rectangle((4, 0, 168, 261), 26, fill="#FFFAF3")
    d.rounded_rectangle((4, 0, 168, 183), 21, fill="#A73A25")
    d.rounded_rectangle((4, 0, 168, 155), 20, fill="#F2643F")
    d.rectangle((5, 98, 167, 117), fill="#FFAC82")
    d.rectangle((5, 124, 167, 132), fill="#FFAC82")
    put(block, 894 if is_pdf else 947, 550, -39, 14)
    d = ImageDraw.Draw(art)
    for x, y, r, c in [
        (1004, 174, 70, ACCENT),
        (1082, 256, 28, "#F6A56A"),
        (208, 485, 41, "#EE8753"),
    ]:
        star(d, x, y, r, c)
    for x, y, r, c in [
        (213, 218, 12, "#EFB589"),
        (317, 650, 9, "#F2936B"),
        (1097, 410, 9, "#ECB381"),
    ]:
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    if theme != "日落":
        low, mid, high = (
            ("#182B4D", "#4986D3", "#FFF1CB")
            if theme == "雾蓝"
            else ("#27203F", "#9463C4", "#FFD5B5")
        )
        tinted = ImageOps.colorize(art.convert("L"), low, WHITE, mid, midpoint=122)
        warm = ImageOps.colorize(art.convert("L"), low, WHITE, high, midpoint=213)
        mix = art.convert("L").point(lambda v: max(0, min(180, (v - 172) * 4)))
        tinted = Image.composite(warm, tinted, mix)
        tinted.putalpha(art.getchannel("A"))
        art = tinted
    return art

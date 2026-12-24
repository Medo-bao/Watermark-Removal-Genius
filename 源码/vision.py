"""离线水印检测、局部修复。选区使用预览图左上角为原点的相对坐标。"""

from dataclasses import dataclass, field
from pathlib import Path
import os
import tempfile

import numpy as np
import glaze
import lettering
import social
from PIL import Image, ImageOps, ImageDraw, ImageFilter, ImageChops

from jpeg_mark import find_footer, local_footer

IMAGES = {".png", ".jpeg", ".jpg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Mark:
    kind: str
    box: tuple
    title: str
    on: bool | None = True
    data: object = None
    score: float = 1.0
    enhanced: bool = False
    manual: bool = False
    repeat: tuple = ()
    warning: str = ""
    confirmed: bool = False
    form_path: tuple = ()

    def hold(self, reason):
        self.on = None
        self.enhanced = False
        self.warning = reason


@dataclass
class Page:
    marks: list[Mark] = field(default_factory=list)
    edits: list[Mark] = field(default_factory=list)
    # 对扫描件记录主图资源名、在可见页面上的位置及旋转角。
    scan: tuple | None = None
    scan_path: tuple = ()

    def selected(self, level):
        if level == "off":
            return [m for m in self.marks if m.manual]
        return [
            m
            for m in self.marks
            if (not m.warning or m.confirmed)
            and (m.on or (level == "more" and m.on is None and m.enhanced))
        ]

    def choose(self, index, enabled, level):
        mark = self.marks[index]
        if level == "off":
            mark.manual = enabled
        else:
            mark.on = enabled
            mark.confirmed = enabled

    def active(self, level):
        return self.selected(level) + [m for m in self.edits if m.kind != "protect"]


@dataclass
class Job:
    path: Path
    pages: list[Page] = field(default_factory=list)
    error: str = ""
    result: str = ""
    output: Path | None = None
    stamp: tuple = ()
    index: int = 0
    dimensions: tuple = ()
    thumb: Image.Image | None = None

    @property
    def pdf(self):
        return self.path.suffix.lower() == ".pdf"

    def revision(self):
        s = self.path.stat()
        return s.st_mtime_ns, s.st_size

    def check(self):
        if self.stamp != self.revision():
            raise ValueError("原文件已变动，请移除后重新导入")


def rgb_copy(im):
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB") if im.mode != "RGB" else im


def read_image(path):
    with Image.open(path) as src:
        if getattr(src, "n_frames", 1) != 1:
            raise ValueError("不处理动图或多帧图片，以免丢帧")
        if src.width * src.height > 60_000_000 or min(src.size) < 8:
            raise ValueError("图片尺寸超出处理范围")
        if src.mode.startswith("I") or src.mode == "F":
            raise ValueError("请先转为 8 位图片")
        im = ImageOps.exif_transpose(src)
        alpha = "A" in im.getbands() or "transparency" in im.info
        return im.convert("RGBA" if alpha else "RGB")


def overlap(a, b):
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    common = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return area(common) / max(1e-9, min(area(a), area(b)))


def pixels(box, w, h):
    return tuple(round(v * (h if i % 2 else w)) for i, v in enumerate(box))


def flattened_logo(im):
    """匹配样本图案。先用水平投影切行，再比较该行的灰度分布。"""
    w, h = im.size
    if w >= 500 and h >= 800:
        match = find_footer(im)
        if match:
            a, b, c, d = match
            return Mark("paper", (a / w, b / h, c / w, d / h), "扫描全能王")
    rect = local_footer(im)
    if rect:
        a, b, c, d = rect
        return Mark("paper", (a / w, b / h, c / w, d / h), "扫描全能王 · 局部匹配")
    return None


def spans(mask):
    """按行把相邻的连续像素合并为字形。保留边界、面积和行程数。"""
    # 逐行异或取得区段端点，避免对一整张近空掩码做两次拷贝。
    h, w = mask.shape
    changes = np.empty((h, w + 1), bool)
    changes[:, 0] = mask[:, 0]
    changes[:, -1] = mask[:, -1]
    np.not_equal(mask[:, 1:], mask[:, :-1], out=changes[:, 1:-1])
    yy, xx = np.divmod(np.flatnonzero(changes), w + 1)
    if len(yy) > 135000:
        return []
    parent = []
    data = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev, now = [], []
    last = -2
    k = 0
    for y, x, r in zip(yy[::2].tolist(), xx[::2].tolist(), xx[1::2].tolist()):
        if y != last:
            prev, now = (now if last == y - 1 else []), []
            last, k = y, 0
        while k < len(prev) and prev[k][1] < x:
            k += 1
        n = len(data)
        data.append((x, y, r, r - x))
        parent.append(n)
        now.append((x, r, n))
        j = k
        while j < len(prev) and prev[j][0] <= r:
            other = root(prev[j][2])
            if n != other:
                parent[other] = n
            j += 1
    bounds = {}
    for i, (x, y, r, count) in enumerate(data):
        key = root(i)
        if key not in bounds:
            bounds[key] = [x, y, r, y + 1, count, 1]
        else:
            b = bounds[key]
            b[0] = min(b[0], x)
            b[2] = max(b[2], r)
            b[3] = y + 1
            b[4] += count
            b[5] += 1
    return list(bounds.values())


def separated_words(glyph, polygon, width, height):
    """投影到字行方向，识别标题、页码、图纸标注中大于正常字距的分词空白。"""
    dx = (polygon[1][0] - polygon[0][0]) * width
    dy = (polygon[1][1] - polygon[0][1]) * height
    length = max(1, np.hypot(dx, dy))
    y, x = np.nonzero(glyph)
    along = np.unique(np.rint((x * dx + y * dy) / length))
    high = np.ptp((y * dx - x * dy) / length)
    gaps = np.diff(along)
    # 边角零散细点不参与分组。
    trim = max(2, len(along) // 12)
    return len(gaps) > 2 * trim and np.max(gaps[trim:-trim]) > max(5, 0.32 * high)


def line_groups(mask, kind, runs_by_component=None):
    """由相似字高的近邻估计基线，再用投影间距、角度、笔画密度验证整行。"""
    h, w = mask.shape
    unit = min(h, w)
    glyphs = []
    for x, y, r, b, n, runs in runs_by_component if runs_by_component is not None else spans(mask):
        a, q = r - x, b - y
        if (
            max(6, (0.022 if kind == "pale" else 0.012) * unit) <= q <= 0.27 * unit
            and 2 <= a <= q * 2.6
            and n >= 10
            and 0.09 < n / (a * q) < 0.91
            and runs / q <= 6
        ):
            glyphs.append(((x + r) / 2, (y + b) / 2, a, q, n))
    if not 3 <= len(glyphs) <= 1300:
        return []
    data = np.array(glyphs)
    cx, cy, width, height, _ = data.T
    groups = {}
    for i, (x, y, a, b, n) in enumerate(data):
        dx, dy = cx - x, cy - y
        compatible = (height > b * 0.55) & (height < b * 1.66)
        near = np.flatnonzero(compatible & (dx > b * 0.15) & (dx < b * 2.5) & (abs(dy) < dx * 1.8))
        for j in near[:10]:
            length = np.hypot(dx[j], dy[j])
            cos, sin = dx[j] / length, dy[j] / length
            if abs(sin) > 0.10 and abs(sin) < 0.22:
                continue
            if abs(sin) < 0.10:
                cos, sin = 1.0, 0.0
            u, v = dx * cos + dy * sin, dy * cos - dx * sin
            ids = np.flatnonzero(compatible & (abs(v) < b * 0.30))
            if len(ids) < 3:
                continue
            ids = ids[np.argsort(u[ids])]
            gaps = np.diff(u[ids]) > 1.96 * b
            pos = int(np.where(ids == i)[0][0])
            start = next((s + 1 for s in range(pos - 1, -1, -1) if gaps[s]), 0)
            end = next((s + 1 for s in range(pos, len(gaps)) if gaps[s]), len(ids))
            ids = ids[start:end]
            if len(ids) < 3 or j not in ids:
                continue
            key = tuple(ids.tolist())
            if key in groups:
                continue
            size = np.median(height[ids])
            span = u[ids[-1]] - u[ids[0]] + size * 0.8
            if span < max(2 * size, 0.08 * unit) or (np.diff(u[ids]) < 0.19 * size).mean() > 0.25:
                continue
            if abs(sin) > 0.1 and np.ptp(cy[ids]) < size * 0.68:
                continue
            corner = bool(
                (cy[ids].mean() < h * 0.17 or cy[ids].mean() > h * 0.83)
                and (min(cx[ids]) < w * 0.18 or max(cx[ids]) > w * 0.82)
            )
            tilted = abs(sin) > 0.22
            if not tilted and not corner and size < 0.042 * unit:
                continue
            if kind == "pale" and not tilted and size < unit * 0.043:
                continue
            if height[ids].std() / size > 0.29:
                continue
            pad = max(2, size * 0.19)
            l = max(0, int((cx[ids] - width[ids] / 2).min() - pad))
            t = max(0, int((cy[ids] - height[ids] / 2).min() - pad))
            r = min(w, int((cx[ids] + width[ids] / 2).max() + pad))
            d = min(h, int((cy[ids] + height[ids] / 2).max() + pad))
            # 旋转行使用窄多边形，避免影响矩形两侧的其他内容。
            sub = ids
            halfu = (width[sub] * abs(cos) + height[sub] * abs(sin)) * 0.5
            halfv = (height[sub] * abs(cos) + width[sub] * abs(sin)) * 0.5
            left, right = (u[sub] - halfu).min() - pad, (u[sub] + halfu).max() + pad
            top, btm = (v[sub] - halfv).min() - pad, (v[sub] + halfv).max() + pad
            polygon = tuple(
                ((x + m * cos - p * sin) / w, (y + m * sin + p * cos) / h)
                for m, p in ((left, top), (right, top), (right, btm), (left, btm))
            )
            quality = (
                min(len(ids), 12) * 0.045
                + 0.22 * corner
                + 0.30 * tilted
                + 0.16 * (size > 0.045 * unit)
                + 0.12 * (height[ids].std() / size < 0.15)
                + 0.10 * (kind == "pale")
            )
            groups[key] = ((l / w, t / h, r / w, d / h), polygon, quality, tilted, corner, size)
    return sorted(
        groups.values(),
        key=lambda item: (
            item[2] + 0.6 * ((item[0][2] - item[0][0]) * (item[0][3] - item[0][1])) ** 0.4
        ),
        reverse=True,
    )


def ink_layers(rgb, paper):
    lo, hi = glaze.extrema(rgb)
    lo, hi = lo.astype(np.int16), hi.astype(np.int16)
    if paper:
        # 缩略图里的正文边缘也呈灰色，排除紧邻深色字芯的灰边。
        bits = (lo >= 135) & (hi < 247) & (hi - lo < 24)
        # 整条标尺和网格线会把相交的字母连成一个组件。仅在检测掩码中断开长线，
        # 交点两侧还有笔画的地方保留连接，原图与最终修复掩码均不在此修改。
        clean = bits.copy()
        for axis in (0, 1):
            rows = np.swapaxes(bits, 1, axis)
            dest = np.swapaxes(clean, 1, axis)
            idx = np.arange(rows.shape[1], dtype=np.int32)
            left = np.maximum.accumulate(np.where(rows, -1, idx), axis=1)
            right = np.minimum.accumulate(np.where(rows, rows.shape[1], idx)[:, ::-1], axis=1)[
                :, ::-1
            ]
            through = np.zeros_like(rows)
            through[2:-2] = rows[:-4] & rows[4:]
            dest[(right - left > max(32, min(bits.shape) * 0.09)) & ~through] = False
        yield "pale", clean
        return
    # 亮、暗两种覆盖方式分开分析。两侧均有对比的窄笔画比普通物体轮廓更可信。
    k = max(3, min(lo.shape) // 70)
    for kind, sign in (("light", 1), ("dark", -1)):
        center = lo if sign == 1 else 255 - hi
        edge = center.copy()
        avg = np.asarray(
            Image.fromarray(center.astype(np.uint8)).filter(ImageFilter.BoxBlur(k * 2)),
            dtype=np.int16,
        )
        for distance in (max(2, k // 2), k, 2 * k, 3 * k):
            for axis in (0, 1):
                # 对边没有可用样本时不跨越画面边界取色。
                src = np.swapaxes(center, 0, axis)
                if len(src) > 2 * distance:
                    pair = np.maximum(src[: -2 * distance], src[2 * distance :])
                    slot = np.swapaxes(edge, 0, axis)[distance:-distance]
                    np.minimum(slot, pair, out=slot)
        mask = (center - avg > 12) & (center - edge > 15) & (center > 85) & ((hi - lo) < 118)
        mask[[0, -1], :] = False
        mask[:, [0, -1]] = False
        yield kind, mask


def border_rows(rgb, runs):
    """找靠边的高反差字行。用基线而非大小写字符的中心对齐。"""
    h, w = rgb.shape[:2]
    unit = min(h, w)
    glyphs = []
    for x, y, r, d, n, q in runs:
        a, b = r - x, d - y
        if (
            max(5, unit * 0.009) < b < 0.135 * unit
            and a > 1
            and a < b * 1.7
            and n > 7
            and 0.065 < n / (a * b) < 0.89
            and q < 5 * b
            and (y < 0.20 * h or d > 0.68 * h or x < 0.11 * w or r > 0.89 * w)
        ):
            glyphs.append((x, y, r, d, n, q))
    if len(glyphs) > 450:
        return []
    lines = []
    for x, y, r, d, n, q in glyphs:
        height = d - y
        members = sorted(
            [
                v
                for v in glyphs
                if height * 0.53 < v[3] - v[1] < height * 1.62
                and (abs(v[3] - d) < height * 0.17 or abs(v[1] + v[3] - y - d) < height * 0.76)
            ]
        )
        i = members.index((x, y, r, d, n, q))
        if i and members[i - 1][2] > x - 0.59 * height:
            continue
        row = members[i : i + 1]
        for nxt in members[i + 1 :]:
            gap = nxt[0] - row[-1][2]
            if gap > 0.70 * height:
                break
            if gap >= -0.13 * height:
                row.append(nxt)
        if len(row) < 3:
            continue
        l, t, end, b = (
            min(v[0] for v in row),
            min(v[1] for v in row),
            max(v[2] for v in row),
            max(v[3] for v in row),
        )
        if end - l < max(0.048 * unit, 1.8 * (b - t)) or end - l > 0.53 * w:
            continue
        if min(l, w - end) > 0.09 * w and min(t, h - b) > 0.08 * h:
            continue
        if np.std([v[3] for v in row]) > 0.23 * height:
            continue
        lines.append((l, t, end, b, len(row)))
    kept = []
    for row in sorted(lines, key=lambda e: e[4], reverse=True):
        if not any(overlap(row[:4], v[:4]) > 0.50 for v in kept):
            kept.append(row)
    return kept


def find_panel(rgb, box):
    """深色字旁有头像且能测到相反的两条亮度台阶时，拟合胶囊边界。"""
    h, w = rgb.shape[:2]
    l, t, r, b, n = box
    size = b - t
    if n < 4 or l < 1.45 * size or b < h * 0.71 or l > 0.39 * w or min(t, h - b) < 4:
        return
    a = max(1, t - int(0.75 * size))
    d = min(h - 1, b + int(0.61 * size))
    values = rgb[a - 1 : d + 1, l:r].mean(2)
    diff = np.diff(values, axis=0)
    # 分别累加正负方向突变，长直边比个别字的短边权重大。
    up = np.maximum(diff - 12, 0).mean(1)
    down = np.maximum(-diff - 12, 0).mean(1)
    top = a + int(up[: t - a].argmax())
    bottom = b + int(down[b - a :].argmax())
    height = bottom - top
    if not (1.09 * size < height < 2.08 * size and up[top - a] > 5 and down[bottom - a] > 5):
        return
    start = max(0, l - int(1.86 * height))
    end = l - int(0.24 * height)
    icon = rgb[top:bottom, start:end].max(2) < 154
    iy, ix = np.where(icon)
    if len(ix) < height**2 * 0.10:
        return
    x1, x2 = np.percentile(ix, [0.2, 99.8]) + start
    if not 0.5 * height < x2 - x1 < 1.18 * height or np.ptp(iy) < 0.62 * height:
        return
    if (rgb[top:bottom, l:r].min(2) > 190).mean() < 0.76:
        return
    center = (x1 + x2) * 0.5
    return (
        max(0, (center - 0.51 * height) / w),
        top / h,
        min(1, (r + height * 0.21) / w),
        bottom / h,
    )


def translucent_panels(rgb):
    """在深色底上测量胶囊的内外两圈，必须有头像、对齐的文字和可验证的透射率。"""
    h, w = rgb.shape[:2]
    band = round(h * 0.22)
    lo, hi = glaze.extrema(rgb[-band:])
    for l, y, r, z, area, _ in spans(lo > 169):
        height, width = z - y, r - l
        if not 30 <= height <= 0.15 * min(w, h) or not 3.1 * height < width < 7.6 * height:
            continue
        if (
            min(w - r, l) > 0.12 * w
            or y < 3
            or z + 2 >= band
            or not 0.46 < area / (height * width) < 0.86
        ):
            continue
        near = hi[y:z, l:r] < 145
        if not 0.28 < near[:, :height].mean() < 0.78:
            continue
        letters = [
            v
            for v in spans(near[:, height:])
            if 0 < v[1]
            and v[3] < height
            and 0.23 * height < v[3] - v[1] < 0.70 * height
            and v[4] > 0.012 * height**2
        ]
        if len(letters) < 4 or np.std([v[3] for v in letters]) > height * 0.11:
            continue
        mask = lo[y:z, l:r] > 169
        yy, xx = np.ogrid[:height, :width]
        radius = height / 2
        round_end = (xx - np.clip(xx, radius, width - 1 - radius)) ** 2 + (
            yy - radius
        ) ** 2 <= radius**2
        if mask[~round_end].mean() > 0.30 or mask[round_end].mean() < 0.5:
            continue
        t, b = h - band + y, h - band + z
        patch = rgb[:, l + height : r - height // 2]
        outer = 255 - np.vstack([patch[t - 2 : t], patch[b : b + 2]]).astype(np.float32)
        inner = 255 - np.vstack([patch[t + 1 : t + 3], patch[b - 3 : b - 1]]).astype(np.float32)
        rate = float(np.median(inner / np.maximum(outer, 1)))
        if not 0.085 < rate < 0.48 or np.percentile(abs(inner - rate * outer).mean(2), 65) > 5:
            continue
        yield Mark(
            "panel", (l / w, t / h, r / w, b / h), "半透明底板与图文", None, rate, enhanced=True
        )


def border_marks(rgb):
    h, w = rgb.shape[:2]
    lo, hi = glaze.extrema(rgb)
    out = []
    for bright, mask in ((True, (lo > 195) & (hi - lo < 36)), (False, hi < 85)):
        runs = spans(mask)
        lines = border_rows(rgb, runs)
        if not bright:
            for row in lines:
                rect = find_panel(rgb, row)
                if rect:
                    out.append(Mark("panel", rect, "头像与半透明底板"))
            continue
        for i, (l, t, r, b, n) in enumerate(lines):
            height = b - t
            if min(l, w - r) > 0.07 * w:
                continue
            mid = (t + b) / 2
            neighbors = [
                a
                for j, a in enumerate(lines)
                if j != i
                and min(abs(a[0] - l), abs(a[2] - r)) < 0.28 * height
                and 0.62 * height < abs((a[1] + a[3]) / 2 - mid) < max(height, a[3] - a[1]) * 2.6
            ]
            part = rgb[t:b, l:r]
            back = part.min(2)[~mask[t:b, l:r]]
            if not back.size or np.median(back) > 145:
                continue
            if not neighbors:
                continue
            pad = max(3, round(height * 0.34))

            def add(a, y, c, d, tag, margin):
                rect = (
                    max(0, (a - margin) / w),
                    max(0, (y - margin) / h),
                    min(1, (c + margin) / w),
                    min(1, (d + margin) / h),
                )
                if not any(overlap(m.box, rect) > 0.64 for m in out):
                    out.append(
                        Mark("signature", rect, tag, True, data=(a / w, y / h, c / w, d / h))
                    )

            add(l, t, r, b, "边缘署名", pad)
            for a, y, c, d, area, _ in runs:
                if (
                    d - y <= max(2, height * 0.13)
                    and 0.25 * (r - l) < c - a < 1.2 * (r - l)
                    and area > 0.55 * (c - a) * (d - y)
                    and min(abs(a - l), abs(c - r)) < height * 0.15
                    and 0 < min(t - d if d <= t else 1e9, y - b if y >= b else 1e9) < 1.25 * height
                ):
                    add(a, y, c, d, "署名装饰线", max(4, round(height * 0.255)))
    # 屏幕日期、标题和普通角落标签也会两行对齐。装饰线是额外证据。
    ornaments = [m for m in out if m.title == "署名装饰线"]
    for m in out:
        if m.title == "边缘署名" and not any(
            min(abs(m.box[0] - line.box[0]), abs(m.box[2] - line.box[2])) < 0.042
            and abs(m.box[1] - line.box[1]) < 0.16
            for line in ornaments
        ):
            m.on = None
            m.title = "边缘文字 · 待确认"
    return out


def detect(im, document=False):
    im = rgb_copy(im)
    if min(im.size) < 40:
        return []
    logo = flattened_logo(im)
    marks = [logo] if logo else []
    thumb = im
    if max(im.size) > 1152:
        thumb = im.copy()
        thumb.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
    rgb = np.asarray(thumb)
    low, high = glaze.extrema(rgb)
    white = Image.fromarray((low > 226).astype(np.uint8) * 255)
    density = np.asarray(white.filter(ImageFilter.BoxBlur(max(10, round(min(thumb.size) * 0.075)))))
    paper = density >= 156
    photo = ~paper

    def photo_area(box):
        l, t, r, b = pixels(box, *thumb.size)
        patch = photo[max(t, 0) : b, max(l, 0) : r]
        return bool(patch.size and patch.mean() >= 0.45)

    if photo.any():
        for mark in border_marks(rgb):
            if photo_area(mark.box):
                marks.append(mark)
            elif mark.kind == "panel" and not document:
                # 亮色头像底板本身会遮掉大部分背景，不能只检查框内白纸占比。
                # 已通过头像、文字及上下两条边的检测，再从头像与框外取独立证据。
                x, y, r, b = pixels(mark.box, *thumb.size)
                height = b - y
                band = max(4, height // 3)
                avatar = rgb[y:b, x : min(x + height, r)]
                outside = np.concatenate((rgb[max(0, y - band) : y, x:r], rgb[b : b + band, x:r]))
                if (
                    avatar.size
                    and outside.size
                    and (np.ptp(avatar, 2) > 22).mean() > 0.12
                    and (np.ptp(outside, 2) > 18).mean() > 0.1
                ):
                    marks.append(mark)
        detail = im
        if max(im.size) > 1520:
            detail = im.copy()
            detail.thumbnail((1520, 1520), Image.Resampling.LANCZOS)
        detailed_rgb = rgb if detail is thumb else np.asarray(detail)
        if not document:
            badge = social.pale_badge(detailed_rgb, spans)
            if badge:
                box, data = badge
                # 账号左端压在深色物体上，右端和上方图标位于白底，不适用整框底色判断。
                marks = [m for m in marks if overlap(m.box, box) <= 0.35]
                marks.append(Mark("pale_badge", box, "小红书 · 浅色徽标与账号", data=data))

            def add_label(kind, box, title, data, warning=""):
                # 能核实的整组标识优先于待确认的单行署名。
                if not photo_area(box) or any(
                    overlap(m.box, box) > 0.35 and (m.on or m.kind != "signature") for m in marks
                ):
                    return
                marks[:] = [m for m in marks if overlap(m.box, box) <= 0.35]
                mark = Mark(kind, box, title, data=data)
                if warning:
                    mark.hold(warning)
                marks.append(mark)

            accounts = []
            for box, name, data in social.candidates(detailed_rgb, spans):
                if name is None:
                    add_label("social", box, "平台名称 · 待确认", data, "未找到明确的账号字符")
                else:
                    accounts.append((box, name, data))
            for box, height in lettering.dated_signatures(detailed_rgb, spans):
                add_label("dated_signature", box, "手写署名与日期", height)
            for box, alpha, follows in lettering.stacked(im, detailed_rgb, spans, grow):
                # 如果两行都能实测出白字混合强度，优先保留穿过署名的背景轮廓。
                named = next((name for area, name, _ in accounts if overlap(area, box) > 0.7), None)
                title = "双行半透明标识" if not named else "平台署名 · " + named
                if follows:
                    add_label("stacked", box, title, alpha)
                elif not named:
                    add_label("stacked", box, "双行标题 · 待确认", alpha, "字芯未随背景变化")
            account_rows, corner_rows = glaze.measured_corners(detailed_rgb)
            for box, alpha, height, score in account_rows:
                if score < 12 or any(m.on and overlap(m.box, box) > 0.35 for m in marks):
                    continue
                size = height * min(detail.size)
                l, t, r, b = pixels(box, *detail.size)
                tile = detailed_rgb[t:b, l:r]
                # 色彩起伏明显的单行账号优先反解。保留原有的成组徽标、双色字和规则织纹处理。
                other = next(
                    (data for area, _, data in accounts if overlap(area, box) > 0.35), None
                )
                if other:
                    parts, _, lead = other
                    rim = np.concatenate((tile[:4], tile[-4:]))
                    if len(parts) != 1 or lead or np.std(rim, axis=(0, 1)).max() < 14:
                        continue
                name = social.textured_prefix(tile, alpha, size)
                if name:
                    x, y, u, v = box
                    # 右端数字遇到高光时混色边缘可能中断，继续核对相邻的数字位置。
                    u = min(1.0, u + 3 * size / detail.width)
                    poly = ((x, y), (u, y), (u, v), (x, v))
                    add_label(
                        "edge_text",
                        (x, y, u, v),
                        "纹理平台角标 · " + name,
                        (poly, alpha, height, (name, box[2])),
                    )
            for box, name, data in accounts:
                if name != "独立 @昵称":
                    add_label("social", box, "平台角标 · " + name, data)
            for box in glaze.shadow_rows(im, detailed_rgb, spans, border_rows, grow):
                if photo_area(box) and not any(overlap(m.box, box) > 0.35 for m in marks):
                    marks.append(Mark("shadow", box, "文字与投影"))
            for box, name, data in accounts:
                if name == "独立 @昵称":
                    add_label("social", box, name, data)
            for panel in translucent_panels(detailed_rgb):
                if photo_area(panel.box) and not any(
                    overlap(m.box, panel.box) > 0.35 for m in marks
                ):
                    marks.append(panel)

        def available(box):
            return photo_area(box) and not any(overlap(m.box, box) > 0.35 for m in marks)

        for box, data, quiet, n, quality, trusted in glaze.candidates(
            im, detailed_rgb, spans, border_rows, bridge, grow, available
        ):
            if not available(box):
                continue
            sure = not document and (n >= 6 or quiet) and 0.31 < data[1] < 0.82
            m = Mark(
                "glaze",
                box,
                "半透明角标 · 平滑底色" if quiet else "半透明角标 · 颜色反解",
                True if sure else None,
                data,
                score=quality,
                enhanced=True,
            )
            if not trusted:
                m.hold("颜色或试修效果不可靠")
            marks.append(m)
        if not document:
            for box, compressed in glaze.color_rows(im, detailed_rgb, spans, border_rows, grow):
                # 只替换未通过试修的黑白候选，保留已有的署名和底板识别结果。
                if not photo_area(box) or any(
                    (
                        m.kind in {"stacked", "social"}
                        or not m.warning
                        and (m.on or m.kind != "glaze")
                    )
                    and overlap(m.box, box) > 0.32
                    for m in marks
                ):
                    continue
                marks = [m for m in marks if overlap(m.box, box) <= 0.32]
                marks.append(
                    Mark(
                        "tint",
                        box,
                        "压缩彩色角标" if compressed else "彩色半透明角标",
                        None,
                        compressed,
                        enhanced=True,
                    )
                )
    if paper.any():
        floor = np.asarray(Image.fromarray(low).filter(ImageFilter.MinFilter(5)))
    layers = (
        (kind, mask & zone)
        for on_paper, zone in ((True, paper), (False, photo))
        if zone.any()
        for kind, mask in ink_layers(rgb, on_paper)
    )
    for kind, mask in layers:
        candidates = []
        if kind != "pale":
            center_plane = low if kind == "light" else 255 - high
            local = center_plane.astype(np.int16) - np.asarray(
                Image.fromarray(center_plane).filter(
                    ImageFilter.BoxBlur(max(10, min(thumb.size) // 36))
                )
            )
        components = spans(mask)
        for box, polygon, quality, tilted, corner, size in line_groups(mask, kind, components):
            if any(overlap(m.box, box) > 0.32 for m in marks + candidates):
                continue
            l, t, r, d = pixels(box, *thumb.size)
            region = rgb[t:d, l:r]
            red = (region[:, :, 0].astype(int) - region[:, :, 1] > 36) & (region[:, :, 0] > 125)
            if (
                (red.mean() > 0.01 and kind != "pale")
                or quality < 0.38
                or (box[2] - box[0]) * (box[3] - box[1]) > 0.58
            ):
                continue
            if kind == "pale":
                glyph = mask[t:d, l:r]
                # 插画中的高光也能形成“白区”。笔画外围须有占主导的中性纸色，
                # 才能使用浅色文档字的修复方式。
                pad = max(5, round(size * 0.25))
                surround = rgb[max(0, t - pad) : d + pad, max(0, l - pad) : r + pad]
                paper_lo, paper_hi = glaze.extrema(surround)
                whites = (paper_lo > 222) & (paper_hi - paper_lo < 15)
                hist = np.bincount(paper_lo[whites], minlength=256)
                if np.convolve(hist, np.ones(9), "same").max() < 0.55 * whites.size:
                    continue
                if (paper_hi - paper_lo > 24).mean() > 0.10:
                    continue
                if ((floor[t:d, l:r] >= 118) & glyph).sum() < max(60, glyph.sum() * 0.36):
                    continue
                label = "斜排浅色字" if tilted else "浅色大字"
                shade = region.min(2)[glyph]
                uniform = float(np.percentile(shade, 25)) >= 165 and np.std(shade) < 23
                sure = tilted and quality >= 0.63 and uniform and size >= 0.043 * min(thumb.size)
                # 浅色横排字在页首和页脚往往是章节标题、页码。不能只凭灰度选中。
                center = (
                    abs((l + r) / thumb.width - 1) < 0.32 and abs((t + d) / thumb.height - 1) < 0.32
                )
                enhanced = (
                    uniform
                    and quality >= 0.48
                    and size >= 0.045 * min(thumb.size)
                    and (tilted or center)
                )
            else:
                # 纹理中凑成一排的斑点通常与行外一样密集。核对行内外的对比和笔画密度。
                x0, y0 = max(0, l - 8), max(0, t - 8)
                x1, y1 = min(thumb.width, r + 8), min(thumb.height, d + 8)
                poly = Image.new("L", (x1 - x0, y1 - y0))
                ImageDraw.Draw(poly).polygon(
                    [
                        (round(x * thumb.width) - x0, round(y * thumb.height) - y0)
                        for x, y in polygon
                    ],
                    fill=255,
                )
                inside = np.asarray(poly) > 0
                outside = (np.asarray(poly.filter(ImageFilter.MaxFilter(7))) > 0) & ~inside
                signal = mask[y0:y1, x0:x1]
                delta = local[y0:y1, x0:x1][signal & inside]
                if len(delta) < 30:
                    continue
                strength = float(np.median(delta))
                noise = signal[outside].mean() if outside.any() else 1.0
                fraction = len(delta) / inside.sum()
                if (
                    fraction < 0.07
                    or fraction > 0.65
                    or (strength < 26 and noise > 0.028)
                    or noise > fraction * 1.2
                ):
                    continue
                label = ("角落" if corner else "斜排" if tilted else "居中") + (
                    "亮字" if kind == "light" else "暗字"
                )
                # 不透明标题、时间戳、普通图标均留给手动确认。倾斜行还须有一致的覆盖率。
                sure = enhanced = False
                if (
                    tilted
                    and quality >= 0.55
                    and noise < 0.38 * fraction
                    and size >= 0.038 * min(thumb.size)
                ):
                    q = max(3, round(size * 0.22))
                    alpha = glaze.opacity(center_plane[y0:y1, x0:x1], (q // 2, q, 2 * q, 3 * q))
                    rate = glaze.estimate(alpha[signal & inside])
                    enhanced = rate is not None
                    sure = enhanced and quality >= 0.69 and not document and noise < 0.18 * fraction
            candidate = Mark(kind, box, label, True if sure else None, polygon, quality, enhanced)
            if kind == "pale" and separated_words(glyph, polygon, *thumb.size):
                candidate.hold("疑似多段标题或图纸标注")
            candidates.append(candidate)
            if len(candidates) >= 30:
                break
        if kind != "pale":
            # 未排成行的小角标仅作为候选，由使用者确认图案是否属于水印。
            for a, b, r, d, area, runs in components:
                if not (
                    min(r - a, d - b) > 0.024 * min(thumb.size)
                    and max(r - a, d - b) < 0.15 * min(thumb.size)
                    and 0.14 < area / ((r - a) * (d - b)) < 0.85
                    and runs > (d - b) * 1.35
                ):
                    continue
                if (
                    min(a, thumb.width - r) > 0.055 * thumb.width
                    or min(b, thumb.height - d) > 0.07 * thumb.height
                ):
                    continue
                roi = mask[b:d, a:r]
                if np.median(local[b:d, a:r][roi]) < 42:
                    continue
                box = (
                    max(0, (a - 3) / thumb.width),
                    max(0, (b - 3) / thumb.height),
                    min(1, (r + 3) / thumb.width),
                    min(1, (d + 3) / thumb.height),
                )
                if not any(overlap(m.box, box) > 0.28 for m in marks + candidates):
                    candidates.append(Mark("logo", box, "独立角标", None))
        # 近似相同的字形分布在多个位置出现时，提升平铺水印的优先级。
        signatures = []
        for m in candidates:
            if m.warning or m.kind == "logo":
                continue
            l, t, r, d = pixels(m.box, *thumb.size)
            signs = np.asarray(
                Image.fromarray(mask[t:d, l:r].astype(np.uint8) * 255).resize((40, 16)), dtype=float
            )
            signatures.append((m, signs))
        for m, signs in signatures:
            if not 0.08 < (signs > 100).mean() < 0.62:
                continue
            repeats = [other.box for other, s in signatures if np.abs(signs - s).mean() < 19]
            rows = {round((t + b) * 10) for l, t, r, b in repeats}
            columns = {round((l + r) * 10) for l, t, r, b in repeats}
            if len(repeats) >= 4 and len(rows) >= 2 and len(columns) >= 2:
                m.on = True
                m.title = "平铺" + m.title
        marks.extend(candidates[:30])
    if photo.any():
        if not document:
            for box, alpha, height, score in corner_rows:
                if not photo_area(box) or any(
                    (m.on or m.enhanced or m.warning) and overlap(m.box, box) > 0.35 for m in marks
                ):
                    continue
                l, t, r, b = box
                polygon = ((l, t), (r, t), (r, b), (l, b))
                marks.append(
                    Mark(
                        "edge_text",
                        box,
                        "纹理角标 · 混色边缘",
                        None,
                        (polygon, alpha, height),
                        score,
                        enhanced=True,
                    )
                )
        # 第二轮仅分析中央区域。排除已判定的边缘标记，不让角标主峰遮掉斜字。
        exclude = [
            m.box
            for m in marks
            if m.kind
            in {
                "glaze",
                "panel",
                "signature",
                "dated_signature",
                "tint",
                "shadow",
                "edge_text",
                "stacked",
                "social",
                "pale_badge",
            }
            and not m.warning
        ]
        row = glaze.slant(detailed_rgb, exclude)
        if row:
            poly, alpha, height = row
            xs, ys = zip(*poly)
            rect = (min(xs), min(ys), max(xs), max(ys))
            # 已有可靠的整行检测时保留原有精细笔画掩码。只替换位置重叠的弱候选。
            if photo_area(rect) and not any(
                (m.on or m.enhanced or m.kind in {"glaze", "signature", "panel", "stacked"})
                and overlap(m.box, rect) > 0.45
                for m in marks
            ):
                marks = [m for m in marks if overlap(m.box, rect) < 0.45]
                marks.append(
                    Mark(
                        "slant",
                        rect,
                        "半透明斜字 · 颜色反解",
                        None,
                        (poly, alpha, height),
                        enhanced=True,
                    )
                )
    return marks


def draw_mask(size, edits):
    w, h = size
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for m in edits:
        if m.kind in ("pale", "light", "dark"):
            draw.polygon([(int(x * w), int(y * h)) for x, y in m.data], fill=255)
        elif m.kind in ("brush", "protect"):
            points, diameter = m.data
            pts = [(round(x * w), round(y * h)) for x, y in points]
            width = max(2, round(diameter * min(w, h)))
            draw.line(pts, fill=255, width=width, joint="curve")
            radius = width // 2
            for x, y in (pts[0], pts[-1]):
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        else:
            a, b, c, d = pixels(m.box, w, h)
            if c > a and d > b:
                draw.rectangle((a, b, c - 1, d - 1), fill=255)
    return np.array(mask) > 0


def bridge(rgb, mask):
    """用四个方向的成对边界估计被挡住的颜色。跨越强边缘时降低权重。"""
    h, w = mask.shape
    y, x = np.nonzero(mask)
    color = rgb.astype(np.float32)
    acc = np.zeros((len(y), 3), np.float32)
    weight = np.zeros(len(y), np.float32)

    # 仅在缺口处采样，斜向扫描用逐行递推记录最近的已知点。
    def rays(dy, dx):
        if dx == 0 or dy == 0:
            axis = int(dy == 0)
            pos = np.arange((h, w)[axis], dtype=np.int32)
            if dx + dy < 0:
                pos = pos[::-1]
            pos = pos[None, :] if axis else pos[:, None]
            known = np.where(mask, -1, pos)
            if dx + dy < 0:
                hit = np.flip(np.maximum.accumulate(np.flip(known, axis), axis=axis), axis)
            else:
                hit = np.maximum.accumulate(known, axis=axis)
            at = hit[y, x]
            return np.where(
                at < 0,
                0,
                ((x if axis else y) if dx + dy > 0 else (w - 1 - x if axis else h - 1 - y)) - at,
            )
        dist = np.zeros_like(mask, np.int32)
        seq = range(1, h) if dy > 0 else range(h - 2, -1, -1)
        now, prev = (
            (slice(1, None), slice(None, -1)) if dx > 0 else (slice(None, -1), slice(1, None))
        )
        for row in seq:
            valid = ~mask[row - dy, prev] | (dist[row - dy, prev] > 0)
            dist[row, now] = (dist[row - dy, prev] + 1) * valid * mask[row, now]
        return dist[y, x]

    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        left = rays(dy, dx)
        right = rays(-dy, -dx)
        a = color[y - left * dy, x - left * dx]
        b = color[y + right * dy, x + right * dx]
        total = (left + right).astype(np.float32)
        mismatch = np.abs(a - b).mean(1)
        # 只有一端有背景时，保留单向外推作为后备。
        pred = (a * right[:, None] + b * left[:, None]) / np.maximum(1, total[:, None])
        one = (left == 0) | (right == 0)
        pred[one] = np.where(left[one, None] > 0, a[one], b[one])
        vote = 1 / (0.3 + total * (1.41 if dy * dx else 1)) / (1 + (mismatch / 45) ** 2)
        vote[one] = 0.07 / (total[one] + 1)
        vote[total == 0] = 0
        acc += pred * vote[:, None]
        weight += vote
    color[y, x] = acc / np.maximum(weight[:, None], 1e-6)
    # 用相邻估计值做有限步平滑，保留局部的亮度变化。
    for _ in range(7):
        mean = (
            color[np.maximum(0, y - 1), x]
            + color[np.minimum(h - 1, y + 1), x]
            + color[y, np.maximum(0, x - 1)]
            + color[y, np.minimum(w - 1, x + 1)]
        ) * 0.25
        color[y, x] = color[y, x] * 0.28 + mean * 0.72
    return np.clip(color + 0.5, 0, 255).astype(np.uint8)


def borrow_texture(rgb, mask, base):
    """在邻近的可见像素中找颜色走向相近的区块，补入高频纹理。"""
    h, w = mask.shape
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return base
    flat = Image.fromarray(rgb).filter(ImageFilter.BoxBlur(2))
    # 提取残差的 5×5 窗口也要避开水印，避免把轮廓复制回缺口。
    tainted = grow(mask, 2)
    detail = rgb.astype(np.float32) - np.asarray(flat)
    for iy in range(y.min(), y.max() + 1, 36):
        for ix in range(x.min(), x.max() + 1, 36):
            sub = mask[iy : iy + 36, ix : ix + 36]
            if not sub.any():
                continue
            sy, sx = np.nonzero(sub)
            sy += iy
            sx += ix
            best, shift = 1e9, None
            for k in (10, 24, 42, 65, 96):
                for dy, dx in (
                    (k, 0),
                    (-k, 0),
                    (0, k),
                    (0, -k),
                    (k, k),
                    (-k, k),
                    (k, -k),
                    (-k, -k),
                ):
                    ty, tx = sy + dy, sx + dx
                    if ty.min() < 2 or ty.max() >= h - 2 or tx.min() < 2 or tx.max() >= w - 2:
                        continue
                    if tainted[ty, tx].any():
                        continue
                    delta = np.abs(base[sy, sx].astype(float) - rgb[ty, tx]).mean()
                    score = delta + k * 0.026
                    if score < best:
                        best, shift = score, (ty, tx)
            if shift and best < 35:
                added = detail[shift]
                base[sy, sx] = np.clip(base[sy, sx] + added * (0.76 - best / 50) + 0.5, 0, 255)
    return base


def gradient_fill(rgb, mask, ys, xs):
    """用未遮挡的窄环拟合三个通道的平面，贴边的缺口也能延续渐变。"""
    y, x = np.nonzero(grow(mask, 9) & ~mask)
    if len(x) < 48:
        return
    colors = rgb[y, x].astype(np.float64)
    if np.ptp(colors, axis=0).max() > 110:
        return
    # 小块纯色背景直接回填。线条、纹理和不稳定的单侧外推交给多方向修复。
    if np.ptp(colors, axis=0).max() == 0:
        return colors[0]
    axis = np.column_stack((x, y, np.ones(len(x))))
    model, _, rank, _ = np.linalg.lstsq(axis, colors, rcond=None)
    if rank != 3 or np.abs(model[:2]).max() > 1.25:
        return
    error = np.abs(axis @ model - colors)
    if error.max() > 2.5 or error.mean() > 0.48:
        return
    # 缺口伸出已知样本太远时，微小的量化误差也会成为明显的色带。
    for known, query in ((x, xs), (y, ys)):
        extent = np.ptp(known)
        if max(known.min() - query.min(), query.max() - known.max()) > extent * 0.60:
            return
    result = xs[:, None] * model[0] + ys[:, None] * model[1] + model[2]
    return np.clip(np.rint(result), 0, 255)


def paint_region(rgb, mask, protect=None):
    h, w = mask.shape
    # 被保护的字芯和透明像素既不写回，也不作为补色样本。
    targets = mask if protect is None else mask & ~protect
    if not targets.any():
        return
    if mask.all():
        raise ValueError("请给修复区域留出周围背景")
    # 按有重叠的分块取样，防止高分辨率图像的辅助数组占用过多内存。
    y, x = np.flatnonzero(targets.any(1)), np.flatnonzero(targets.any(0))
    original = rgb.copy() if max(np.ptp(y), np.ptp(x)) >= 480 else rgb
    for iy in range(y.min(), y.max() + 1, 480):
        for ix in range(x.min(), x.max() + 1, 480):
            tile = targets[iy : iy + 480, ix : ix + 480]
            if not tile.any():
                continue
            yy, xx = np.where(tile)
            a, t = max(0, ix + xx.min() - 112), max(0, iy + yy.min() - 112)
            c, d = min(w, ix + xx.max() + 113), min(h, iy + yy.max() + 113)
            m = mask[t:d, a:c]
            part = original[t:d, a:c]
            if m.all():
                raise ValueError("连续选区过大，请缩小修复范围")
            gradient = gradient_fill(part, m, iy + yy - t, ix + xx - a)
            if gradient is not None:
                rgb[iy + yy, ix + xx] = gradient
                continue
            base = bridge(part, m)
            fixed = borrow_texture(part, m, base)
            rgb[iy + yy, ix + xx] = fixed[iy + yy - t, ix + xx - a]


def grow(bits, radius):
    """以两个一维窗口扩张笔画区域，包含描边及投影。"""
    if radius <= 0:
        return bits
    for direction in range(2):
        a = np.pad(bits, ((0, 0), (radius + 1, radius)))
        sums = np.cumsum(a, axis=1, dtype=np.int32)
        bits = (sums[:, 2 * radius + 1 :] > sums[:, : -2 * radius - 1]).T
    return bits


def signature_mask(rgb, mark):
    h, w = rgb.shape[:2]
    x, y, r, b = pixels(mark.box, w, h)
    a, t, c, d = pixels(mark.data, w, h)
    work = rgb[y:b, x:r]
    flag = (work.min(2) > 164) & (np.ptp(work, axis=2) < 70)
    yy, xx = np.mgrid[y:b, x:r]
    flag &= (xx >= a - 2) & (xx <= c + 2) & (yy >= t - 2) & (yy <= d + 2)
    rad = max(3, min(a - x + 2, (d - t) // 4))
    # 细横线同样带阴影，取上下留白宽度作为边缘半径。
    if (c - a) > 7 * (d - t):
        rad = max(3, t - y)
    main = grow(flag, rad)
    if d - t > 8:
        k = min(rad // 2 + 4, b - d)
        if k > 0:
            main[k:] |= main[:-k]
    return (slice(y, b), slice(x, r)), main


def motion(stripe, step, diameter):
    """在已知边界外侧量取结构横向移动的速度，用于跨越遮挡的轮廓配对。"""
    n = stripe.shape[1]
    idx = np.arange(n)
    half = max(3, diameter // 11)
    costs = []
    offsets = range(-step * 2, step * 2 + 1)
    for k in offsets:
        error = np.abs(stripe[:3] - stripe[step : step + 3, np.clip(idx + k, 0, n - 1)]).mean(
            (0, 2)
        )
        avg = np.convolve(
            np.pad(error, half, mode="edge"), np.ones(2 * half + 1) / (2 * half + 1), "valid"
        )
        costs.append(avg + 0.24 * abs(k))
    return (step * 2 - np.argmin(costs, axis=0)) / step


def match_edges(above, below, H):
    """动态规划对齐上、下边界。优先连接颜色、方向和延伸轨迹都相近的边。"""
    A = above[:3].mean(0)
    B = below[:3].mean(0)
    length = len(A)
    idx = np.arange(length)
    step = min(len(above) - 3, len(below) - 3, max(4, H // 7))
    va = motion(above, step, H)
    vb = motion(below, step, H)

    def diff(row):
        return row[np.minimum(length - 1, idx + 2)] - row[np.maximum(0, idx - 2)]

    da, db = diff(A), diff(B)
    dx = idx[None, :] - idx[:, None]
    ink = np.minimum(1, (np.abs(da).mean(1)[:, None] + np.abs(db).mean(1)[None, :]) / 34)
    pos = np.minimum(np.abs(dx - va[:, None] * H), np.abs(dx + vb[None, :] * H))
    cost = np.abs(A[:, None] - B[None, :]).mean(2) + 0.34 * np.abs(da[:, None] - db[None, :]).mean(
        2
    )
    cost += (0.14 * abs(dx) + 0.68 * pos * ink) * 85 / max(H, 1)
    # 网格上按反对角线推进，允许一侧没有对应笔画。
    dp = np.full((length + 1, length + 1), 1e12)
    via = np.zeros_like(dp, dtype=np.int8)
    dp[0, 0] = 0
    for k in range(2, 2 * length + 1):
        i = np.arange(max(1, k - length), min(length, k - 1) + 1)
        j = k - i
        v = np.stack([dp[i - 1, j - 1], dp[i, j - 1] + 7, dp[i - 1, j] + 7])
        via[i, j] = np.argmin(v, axis=0)
        dp[i, j] = v.min(0) + cost[i - 1, j - 1]
    i = j = length
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        mode = via[i, j]
        i -= int(mode != 1)
        j -= int(mode != 2)
    upper, lower = np.array(path[::-1], dtype=float).T
    return upper, lower, va, vb


def follow_contour(seam, guide, valid):
    """沿拼接处寻找两侧较亮的细线。根据可见线段拟合局部切线，只跨越窄缺口。"""
    h, w = valid.shape
    y = np.arange(h)[:, None]
    distance = max(3, round(h * 0.05))
    light = guide.mean(2)
    valley = np.minimum(np.roll(light, distance, 0), np.roll(light, -distance, 0)) - light
    evidence = valid & np.roll(valid, distance, 0) & np.roll(valid, -distance, 0)
    evidence[:distance] = evidence[-distance:] = False
    strength = np.clip((valley - 20) / 70, 0, 1) * evidence
    strength *= np.exp(-0.5 * ((y - seam) / (h * 0.09)) ** 2)
    best = strength.argmax(0)
    weight = strength.max(0)
    radius = min((w - 1) // 2, max(5, round(h * 0.24)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / (radius * 0.64)) ** 2)

    def moment(field, order):
        return np.convolve(field, (kernel * x**order)[::-1], "same")

    count = moment(weight, 0)
    sx = moment(weight, 1)
    sxx = moment(weight, 2)
    sy = moment(weight * best, 0)
    slope = (moment(weight * best, 1) * count - sx * sy) / np.maximum(1, count * sxx - sx * sx)
    line = (sy - slope * sx) / np.maximum(count, 0.01)
    score = np.clip((count / kernel.sum() - 0.065) / 0.14, 0, 1)
    score *= np.clip((abs(slope) - 0.1) / 0.22, 0, 1)
    score *= np.clip(2.0 - abs(line - seam) / (0.11 * h), 0, 1)
    score *= np.clip((0.88 - abs(slope)) / 0.2, 0, 1)
    # 遮挡导致证据间断时，平滑切线和强度，避免拼接线上出现折角。
    confidence = np.convolve(np.pad(score, radius, mode="edge"), kernel / kernel.sum(), "valid")
    trace = np.convolve(np.pad(line * score, radius, mode="edge"), kernel / kernel.sum(), "valid")
    offset = np.convolve(
        np.pad(slope * score, radius, mode="edge"), (kernel * x)[::-1] / kernel.sum(), "valid"
    )
    trace = (trace - offset) / np.maximum(0.01, confidence)
    return trace, np.clip(1.4 * confidence, 0, 1)


def transport(patch, above, below, estimate, guide, known, valid):
    """把相邻行的笔触沿可测的运动方向延长。用底板中残留的结构决定接合曲线。"""
    h, w = patch.shape[:2]
    stride = min(len(above) - 3, len(below) - 3, max(4, h // 7))
    grid = np.arange(w)

    def extend(strip):
        v = motion(strip, stride, h)
        weight = np.ones(max(5, h // 6 * 2 + 1))
        velocity = np.convolve(v, weight / weight.sum(), "same").clip(-0.65, 0.65)
        # 均匀背景允许伸缩，但不允许笔画的左右顺序翻转。
        end = grid + velocity * h
        for _ in range(28):
            delta = np.diff(end)
            extra = (delta - np.clip(delta, 0.48, 1.58)) * 0.46
            end[:-1] += extra
            end[1:] -= extra
        end = np.maximum.accumulate(end - grid * 0.37) + grid * 0.37
        out = np.empty_like(estimate)
        for j in range(h):
            f = (j + 1) / (h + 1)
            coords = grid * (1 - f) + end * f
            coords = np.maximum.accumulate(coords)
            row = strip[:2].mean(0)
            out[j] = np.stack([np.interp(grid, coords, ch) for ch in row.T], axis=1)
        return out

    top = extend(above)
    bottom = extend(below)[::-1]
    diff = np.clip(np.abs(guide - top).mean(2) - np.abs(guide - bottom).mean(2), -35, 35)
    rough = np.cumsum(diff, axis=0)
    y = np.arange(h)
    rough += 0.018 * (y[:, None] - h * 0.5) ** 2
    # 求整条横穿缺口的拼接线，压制由字形残影引起的锯齿和色块。
    path = np.zeros((h, w), np.int16)
    cost = rough[:, 0]
    shifts = np.arange(-2, 3)
    choices = np.clip(y[:, None] + shifts, 0, h - 1)
    for i in range(1, w):
        options = cost[choices] + 7 * shifts**2
        best = np.argmin(options, axis=1)
        path[:, i] = choices[y, best]
        cost = options[y, best] + rough[:, i]
    seam = np.empty(w)
    at = cost.argmin()
    for i in range(w - 1, -1, -1):
        seam[i] = at
        at = path[at, i]
    # 对底板下仍可见的斜向交界，沿着同一条曲线接续。长距离内方向一致
    # 且上下底色有区分时缩窄混合带，避免发丝和衣领一起被抹成宽色块。
    radius = min(23, max(5, h // 5))
    taps = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (taps / (radius * 0.58)) ** 2)
    kernel /= kernel.sum()
    track = np.convolve(np.pad(seam, radius, mode="edge"), kernel, "valid")
    slope = np.gradient(track)
    contrast = np.abs(top - bottom).mean(2)
    cross = np.clip(np.rint(track).astype(int), 0, h - 1)
    origin = (cross, grid)
    support = np.clip((contrast[origin] - 9) / 23, 0, 1)
    support *= np.clip((np.abs(slope) - 0.09) / 0.23, 0, 1)
    support *= np.clip((np.minimum(track, h - track) - 2) / (0.09 * h), 0, 1)
    support = np.convolve(np.pad(support, 6, mode="edge"), np.ones(13) / 13, "valid")
    seam = np.convolve(np.pad(seam, 6, mode="edge"), np.ones(13) / 13, "valid")
    seam = seam * (1 - support) + track * support
    line, reliable = follow_contour(seam, known, valid)
    seam += reliable * (line - seam)
    seam = np.convolve(np.pad(seam, 6, mode="edge"), np.ones(13) / 13, "valid")
    width = 14 - 11.7 * np.maximum(support, reliable)
    weight = np.clip(0.5 + (y[:, None] - seam) / width, 0, 1)[:, :, None]
    result = top * (1 - weight) + bottom * weight
    weight_line = reliable * np.exp(-0.5 * ((y[:, None] - seam) / 1.15) ** 2)
    result *= 1 - 0.29 * weight_line[:, :, None]
    # 两侧均为深色时优先保留匹配到的完整边界，避免把两条曲线接成一条。
    shared = np.minimum(above[:3].mean((0, 2)), below[:3].mean((0, 2)))
    dark = np.convolve((shared < 150).astype(float), np.ones(15) / 15, "same")
    dark = (
        np.asarray(
            Image.fromarray((dark[None, :] * 255).astype(np.uint8)).filter(
                ImageFilter.MaxFilter(31)
            )
        )[0]
        / 255
    )
    mix = np.maximum(dark, (1 - np.clip((grid - h * 0.77) / (h * 0.22), 0, 1)))[None, :, None]
    return estimate * mix + result * (1 - mix)


def unblend_panel(patch, reference, radius, xs, ys, l, t, r, b, circle, above, below):
    """浅色半透明板仍含部分原图信息。先避开深色图文，再估计透过底板的轮廓。"""
    source = patch.copy()
    h, w = source.shape[:2]
    H = b - t
    opaque = (source.min(2) < 186) & (circle < (radius - 1) ** 2)
    # 头像不具备可用的背景信息，交给上下结构插值。
    ignore = xs < l + H * 1.05
    hidden = grow(opaque, max(2, round(H * 0.046))) & ~ignore
    if hidden.any():
        source = bridge(source, hidden)
    trans = source.astype(np.float32)
    # 在较暗的已知延续区域估计原色的贡献，避免浅色背景的量化误差占主导。
    valid = (reference.mean(2) < 155) & (circle < (radius - 7) ** 2) & ~hidden & ~ignore
    fraction = (255 - trans.mean(2)) / np.maximum(1, 255 - reference.mean(2))
    slope = float(np.clip(np.median(fraction[valid]), 0.16, 0.32)) if valid.sum() > 100 else 0.22
    coarse = np.clip(255 - (255 - trans) / slope, 0, 255).astype(np.uint8)
    med = np.asarray(Image.fromarray(coarse).filter(ImageFilter.MedianFilter(5)), dtype=np.float32)
    # 在平滑区消除逆推放大的色斑，保留能追踪的结构边缘。
    total = np.zeros_like(med)
    weight = np.zeros((h, w), np.float32)
    extended = np.pad(med, ((4, 4), (4, 4), (0, 0)), mode="edge")
    for i in range(-4, 5):
        for j in range(-4, 5):
            other = extended[4 + i : 4 + i + h, 4 + j : 4 + j + w]
            delta = np.abs(other - med).mean(2)
            q = 1 / (1 + (delta / 22) ** 2 + (i * i + j * j) / 18)
            total += q[:, :, None] * other
            weight += q
    visible = total / weight[:, :, None]
    mix = np.clip((radius - np.sqrt(circle) - 2) / 5, 0, 1)
    mix *= np.clip((xs - l - H * 1.02) / (0.23 * H), 0, 1)
    structure = transport(
        patch,
        above,
        below,
        reference,
        visible,
        coarse.astype(np.float32),
        (circle < (radius - 2) ** 2) & ~ignore & ~hidden,
    )
    # 有可测颜色的浅色区域保留更多真实笔触。图标与文字压住的部分不放大压缩误差。
    evidence = (
        np.asarray(
            Image.fromarray((~hidden).astype(np.uint8) * 255).filter(
                ImageFilter.GaussianBlur(max(1, H / 38))
            ),
            np.float32,
        )
        / 255
    )
    agree = np.abs(visible - structure).mean(2)
    confidence = np.clip((structure.mean(2) - 120) / 80, 0, 1) * np.clip((65 - agree) / 37, 0, 1)
    # 未被字形覆盖的连续块才能用于反解。小片孤立的颜色会被低透射率放大。
    mix *= 0.035 + 0.48 * confidence * evidence**2
    return visible * mix[:, :, None] + structure * (1 - mix[:, :, None])


def dark_panel(patch, above, below, reference, circle, radius, rate):
    """从两端的斜率和色差检验跨过底板的直线，再利用未被文字压住的底色。"""
    h, w = patch.shape[:2]
    step = min(len(above) - 3, len(below) - 3, max(4, h // 7))
    grid = np.arange(w)

    # 从缺口上下两端独立估计规律线条的位移，方向一致才跨越整段延长。
    def shift(strip):
        inner = slice(step * 2, w - step * 2)
        values = []
        for i in range(-step * 2, step * 2 + 1):
            delta = abs(strip[:3, inner] - strip[step : step + 3, grid[inner] + i])
            values.append(delta.mean())
        return (2 * step - int(np.argmin(values))) / step, min(values) / max(1, values[2 * step])

    aligned = False
    va, ea = shift(above)
    vb, eb = shift(below)
    if max(ea, eb) < 0.52 and abs(va + vb) < 0.15:
        offset = round((va - vb) * 0.5 * (h + 1))
        offsets = range(offset - max(2, h // 15), offset + max(2, h // 15) + 1)
        use = grid[(grid >= abs(offset) + h // 10) & (grid < w - abs(offset) - h // 10)]
        if len(use) > 10:
            aligned = True
            offset = min(offsets, key=lambda k: abs(above[0, use] - below[0, use + k]).mean())
            for j in range(h):
                f = (j + 1) / (h + 1)
                upper = above[0, np.clip(grid - round(f * offset), 0, w - 1)]
                lower = below[0, np.clip(grid + round((1 - f) * offset), 0, w - 1)]
                reference[j] = upper * (1 - f) + lower * f
    revealed = np.clip(255 - (255 - patch.astype(np.float32)) / rate, 0, 255)
    inside = circle < (radius - 1.5) ** 2
    # 在反推的浅底内单独修补不透光的文字，不让两套底色的交界重新显出字形。
    strokes = grow((patch.min(2) < 178) & inside, 1)
    visible = inside & ~strokes
    if aligned:
        return np.where(visible[:, :, None], revealed, reference)
    combined = np.where(visible[:, :, None], revealed, patch)
    holes = (circle <= (radius + 1) ** 2) & ~visible
    if not holes.any():
        return combined
    return bridge(combined, holes)


def fix_panel(rgb, mark, guard):
    h, w = rgb.shape[:2]
    l, t, r, b = pixels(mark.box, w, h)
    H = b - t
    extra = max(3, round(H * 0.066))
    x = max(0, l - H)
    c = min(w, r + H)
    a = max(0, t - extra)
    d = min(h, b + extra)
    radius = H / 2
    Y, X = np.mgrid[a:d, x:c]
    circle = (X - np.clip(X, l + radius, r - radius)) ** 2 + (Y - (t + b - 1) / 2) ** 2
    mask = (circle <= (radius + extra) ** 2) & ~guard[a:d, x:c]
    if min(a, h - d) < 9 or H < 36 or c - x > 1600:
        allmask = np.zeros((h, w), bool)
        allmask[a:d, x:c] = mask
        paint_region(rgb, allmask)
        return
    above = rgb[max(0, a - H // 4) : a, x:c][::-1].astype(float)
    below = rgb[d : min(h, d + H // 4), x:c].astype(float)
    upper, lower, va, vb = match_edges(above, below, d - a + 1)
    first = above[:2].mean(0)
    last = below[:2].mean(0)
    grid = np.arange(c - x)
    # 用缺口两端的走向约束曲线切线，避免斜线到遮挡边缘时突然转折。
    span = d - a + 1
    direction = (lower - upper) / span

    def tangent(velocity, side):
        slope = velocity[side.astype(int)]
        change = np.clip(slope - direction, -0.54, 0.54)
        radius = max(3, span // 13)
        kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
        return np.convolve(np.pad(change, radius, mode="edge"), kernel, "valid")

    v0 = tangent(va, upper)
    v1 = tangent(-vb, lower)
    # 让边缘在行间连续移动，端点保留原色；圆角和保护区域只读。
    patch = rgb[a:d, x:c]
    reference = patch.copy().astype(float)
    for j in range(d - a):
        f = (j + 1) / (d - a + 1)
        sweep = upper * (1 - f) + lower * f
        sweep += span * f * (1 - f) * (v0 * (1 - f) - v1 * f)
        sweep = np.maximum.accumulate(sweep)
        ia = np.interp(grid, sweep, upper)
        ib = np.interp(grid, sweep, lower)
        top = np.column_stack([np.interp(ia, grid, ch) for ch in first.T])
        bottom = np.column_stack([np.interp(ib, grid, ch) for ch in last.T])
        blend = f * f * (3 - 2 * f)
        row = top * (1 - blend) + bottom * blend
        reference[j] = row
    if mark.data is not None:
        combined = dark_panel(patch, above, below, reference, circle, radius, mark.data)
        mask &= circle <= (radius + 1) ** 2
        patch[mask] = np.clip(combined[mask] + 0.5, 0, 255)
        return
    combined = unblend_panel(patch, reference, radius, X, Y, l, t, r, b, circle, above, below)
    for j in range(d - a):
        # 使用圆角外可见的颜色延续侧缘，令底板轮廓和阴影一并消失。
        inside = np.flatnonzero(mask[j])
        if not len(inside):
            continue
        end = inside[-1]
        if end + 3 >= c - x:
            continue
        rim = np.mean(patch[j, end + 1 : end + 4], axis=0)
        ramp = np.clip((grid - end + H * 0.38) / (H * 0.29), 0, 1)
        ramp *= np.clip((combined[j].mean(1) - 138) / 41, 0, 1)
        combined[j] = combined[j] * (1 - ramp[:, None]) + rim * ramp[:, None]
    # 发梢等高饱和细线若被向上拖进浅色区域，会在接缝处形成色块。
    # 底板下方仍看得见原画时，用相邻的可见行限制这种颜色外推。
    end_row = b - a
    clean = patch[end_row + 1 : end_row + 3].astype(float).mean(0)
    first_row = end_row - max(4, round(0.12 * H))
    start = combined[first_row]
    frac = np.clip((Y - a - first_row) / (end_row + 2 - first_row), 0, 1)[:, :, None]
    target = start * (1 - frac) + clean * frac
    excess = target.mean(2) - combined.mean(2)
    favor = np.clip((target.mean(2) - 153) / 45, 0, 1) * np.clip((excess - 8) / 28, 0, 1)
    favor *= np.clip((Y - a - first_row) / 3, 0, 1) * np.clip((d - Y) / 2, 0, 1)
    favor *= np.clip((X - l - H * 0.75) / (H * 0.20), 0, 1)
    favor *= np.clip((np.ptp(combined, 2) - np.ptp(target, 2) - 5) / 18, 0, 1)
    combined += (target - combined) * favor[:, :, None]
    edge = np.clip((radius + extra - np.sqrt(circle)) / max(2, extra - 1), 0, 1)[:, :, None]
    combined = edge * combined + (1 - edge) * patch
    # 补入邻近行的细粒度残差，减少沿笔画方向出现的条纹。
    smooth = np.asarray(
        Image.fromarray(rgb[a - len(above) : d + len(below), x:c]).filter(ImageFilter.BoxBlur(1))
    )
    known = np.concatenate((above[::-1], below))
    residual = known - np.concatenate((smooth[: len(above)], smooth[-len(below) :]))
    residual = np.clip(residual, -4, 4)
    low = np.asarray(
        Image.fromarray(combined.clip(0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(0.74)
        )
    )
    # 只移植两侧均存在的细纹，滤掉平涂区的单像素抖动和轮廓线的强对比残差。
    texture = np.minimum(
        np.median(np.abs(residual[: len(above)]), axis=(0, 2)),
        np.median(np.abs(residual[-len(below) :]), axis=(0, 2)),
    )
    amount = np.clip((texture - 0.8) / 1.6, 0, 1) * np.clip(4 - texture, 0, 1)
    # 已能追踪的线条少做模糊。在上下接缝平缓过渡到原画的锐度。
    edges = np.abs(combined - low).mean(2)
    row_dist = np.minimum(Y - a, d - Y - 1)
    blur = np.clip(0.62 - edges * 0.035, 0.06, 0.62) * np.clip((row_dist + 1) / 7, 0.12, 1.0)
    result = combined + (low - combined) * blur[:, :, None]
    for i in range(min(9, len(combined) // 4)):
        factor = (1 - i / 9) ** 2
        for k, strip in ((i, above), (-1 - i, below)):
            shift = strip[0] - strip[:2].mean(0)
            result[k] += np.clip(shift, -8, 8) * factor
    result += residual[np.arange(d - a) % len(known)] * (amount[None, :, None] * 0.36)
    patch[mask] = np.clip(result[mask] + 0.5, 0, 255)


def restore_pale(rgb, mark, protect):
    """只修浅色字的笔画。穿过字形的细线由两侧同色且连续的纸面样本接续。"""
    height, width = rgb.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y in mark.data]
    xs, ys = zip(*points)
    margin = max(8, round(0.012 * min(width, height)))
    l, r = max(0, min(xs) - margin), min(width, max(xs) + margin + 1)
    t, b = max(0, min(ys) - margin), min(height, max(ys) + margin + 1)
    if r <= l or b <= t:
        return
    patch = rgb[t:b, l:r]
    shape = Image.new("L", (r - l, b - t))
    ImageDraw.Draw(shape).polygon([(x - l, y - t) for x, y in points], fill=255)
    inside = np.asarray(shape) > 0
    lo, hi = glaze.extrema(patch)
    neutral = (hi - lo) < 24
    paper_samples = patch[inside & neutral]
    if not paper_samples.size:
        return
    paper = np.rint(np.percentile(paper_samples, 96, axis=0)).astype(np.int16)
    depth = int(paper.min()) - lo.astype(np.int16)
    body = np.asarray(Image.fromarray(lo).filter(ImageFilter.MinFilter(3))) < 105
    usable = neutral & ~body & (lo >= 135)
    dark = inside & usable & (depth >= 7)
    if not dark.any():
        return
    tone = np.percentile(depth[dark], 78)
    core = dark & (depth >= max(7, tone * 0.37))
    interior = np.asarray(Image.fromarray(core).convert("L").filter(ImageFilter.MinFilter(3))) > 0
    # 一像素的网格不会生成字芯。较细笔画可依附附近已有的字芯。
    support = grow(core & grow(interior, 2), 2)
    edit = support & inside & usable & (depth > 0) & ~protect[t:b, l:r]
    yy, xx = np.where(edit)
    if not len(yy):
        return
    known = ~support & usable
    restored = np.broadcast_to(paper, (len(yy), 3)).copy()
    best = np.full(len(yy), float(paper.mean()) + 1)
    for a, z, prev, nxt, span, fraction, valid in glaze.line_samples(patch, known, yy, xx):
        slope = np.maximum(abs(a - prev).max(1), abs(z - nxt).max(1))
        diff = abs(a - z).max(1)
        valid &= (slope <= 4) & (diff <= 6)
        bg = a + (z - a) * fraction
        # 有两侧实测支持的细线优先于另一方向的白纸。
        score = bg.mean(1) + diff + slope + np.minimum(0.9, span * 0.006)
        take = valid & (score < best)
        restored[take] = np.rint(bg[take])
        best[take] = score[take]
    # 断续网点有时没有成对的边界。边缘恰好是已知纸色时宁可留下极淡的抗锯齿。
    tones = np.bincount(lo[known], minlength=256)
    existing = (tones[lo[yy, xx]] >= max(4, known.sum() * 0.001)) & (depth[yy, xx] < tone * 0.30)
    # 笔画交叉处的窄网格可能只在一侧有完整样本。整行或整列露出的纸色
    # 一致时也能判定网格穿过该像素，避免把较深的线段断开。
    row_min = np.maximum(6, known.sum(1) * 0.65)
    col_min = np.maximum(6, known.sum(0) * 0.65)
    for level in np.argsort(tones)[-8:]:
        if tones[level] < 8 or level >= paper.min():
            continue
        points = known & (lo == level)
        line = (points.sum(1)[yy] >= row_min[yy]) | (points.sum(0)[xx] >= col_min[xx])
        existing |= line & (lo[yy, xx] == level)
        paper_color = np.rint(np.median(patch[points], axis=0)).astype(np.int16)
        restored[line] = np.minimum(restored[line], paper_color)
    take = ~existing & (restored.min(1) > lo[yy, xx])
    patch[yy[take], xx[take]] = restored[take]


def repair(im, marks):
    if not marks:
        return im.copy()
    rgb = np.array(im.convert("RGB"))
    protect = draw_mask(im.size, [m for m in marks if m.kind == "protect"])
    if im.mode == "RGBA":
        protect |= np.asarray(im.getchannel("A")) == 0
    for mark in marks:
        if mark.kind == "pale":
            restore_pale(rgb, mark, protect)
    white = [m for m in marks if m.kind == "paper"]
    if white:
        rgb[draw_mask(im.size, white) & ~protect] = 255
    fill = [m for m in marks if m.kind in {"logo", "box", "brush"}]
    badges = [m for m in marks if m.kind == "pale_badge"]
    automatic = bool(badges)
    boxes = [m for m in fill if m.kind == "box" and m.box[2] > 0.83 and m.box[3] > 0.87]
    # 手动框完整覆盖标记时同样沿轮廓修复。检测框四周留有少量采样余量。
    if boxes and not badges:
        sample = im.convert("RGB")
        sample.thumbnail((1520, 1520), Image.Resampling.LANCZOS)
        found = social.pale_badge(np.asarray(sample), spans)
        if found:
            area, data = found
            badges.append(Mark("pale_badge", area, "框内浅色徽标与账号", data=data))
    for badge in badges:
        x, y, r, b = badge.box
        dy = badge.data[3] * 0.28
        dx = dy * im.height / im.width
        matched = [
            m
            for m in boxes
            if m.box[0] <= x + dx
            and m.box[1] <= y + dy
            and m.box[2] >= r - dx
            and m.box[3] >= b - dy
            and (r - x) * (b - y) > 0.48 * (m.box[2] - m.box[0]) * (m.box[3] - m.box[1])
        ]
        if not matched and not automatic:
            continue
        clip = None if automatic else draw_mask(im.size, matched)
        if social.restore_badge(rgb, pixels(badge.box, *im.size), badge.data, protect, clip):
            fill = [m for m in fill if m not in matched]
        else:
            badge.manual = badge.confirmed = False
            badge.hold("无法可靠接续明暗边界，请复核选区")
    mask = draw_mask(im.size, fill)
    for m in marks:
        if m.kind == "signature":
            region, signature = signature_mask(rgb, m)
            mask[region] |= signature
        if m.kind == "panel":
            fix_panel(rgb, m, protect)
        if m.kind in {"stacked", "social", "dated_signature"}:
            l, t, r, b = pixels(m.box, *im.size)
            args = (rgb[t:b, l:r], m.data, protect[t:b, l:r], grow)
            if m.kind == "social":
                ok = social.restore(*args, gradient_fill)
            elif m.kind == "dated_signature":
                ok = lettering.restore_pen(*args, bridge)
            else:
                ok = lettering.restore(*args)
            if not ok:
                m.manual = m.confirmed = False
                m.hold("边界不完整或残边检查未通过，请用画笔补选")
        check = m.kind in {"slant", "edge_text", "glaze", "tint", "shadow"} and not (
            m.confirmed or m.manual
        )
        if check:
            x, y, r, b = pixels(m.box, *im.size)
            region_rgb = rgb[max(0, y - 1) : b + 1, max(0, x - 1) : r + 1]
            original = region_rgb.copy()
        outline_quality = None
        if m.kind in {"slant", "edge_text"}:
            poly, alpha, height, *label = m.data
            region = draw_mask(im.size, [Mark("light", m.box, m.title, data=poly)])
            angle = None
            if m.kind == "slant":
                dx = (poly[1][0] - poly[0][0]) * im.width
                dy = (poly[1][1] - poly[0][1]) * im.height
                angle = np.degrees(np.arctan2(dy, dx))
            outline_quality = glaze.recover_slant(
                rgb, region & ~protect, alpha, round(height * min(im.size)), grow, angle, *label
            )
        if m.kind == "glaze":
            glaze.restore(rgb, pixels(m.box, *im.size), m.data, protect, bridge, grow)
        if m.kind in {"tint", "shadow"}:
            l, t, u, v = pixels(m.box, *im.size)
            area = rgb[t:v, l:u]
            if m.kind == "shadow":
                strokes = glaze.shadow_mask(area, grow)
            else:
                strokes = (
                    glaze.compressed_tint(area, grow) if m.data else glaze.color_strokes(area, grow)
                )
            if strokes is not None:
                glaze.restore_quiet(area, strokes, protect[t:v, l:u], bridge, grow)
        if check:
            quality = outline_quality
            if quality is None:
                quality, _ = glaze.trial_metrics(original, region_rgb)
            minimum = 0.08 if m.kind == "slant" and abs(m.data[1]) < 0.27 else 0.015
            if quality <= minimum:
                region_rgb[:] = original
                m.hold("修复后新增断边或改善不足")
    # 自动照片选区只修复行内的笔画，保留字间真实纹理。对缺口两侧做小范围扩张。
    if any(m.kind in ("light", "dark") for m in marks):
        thumb = im.convert("RGB")
        thumb.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
        thumb_rgb = np.asarray(thumb)
        for kind, bits in ink_layers(thumb_rgb, False):
            auto = [m for m in marks if m.kind == kind]
            if not auto:
                continue
            region = draw_mask(thumb.size, auto)
            center = thumb_rgb.min(2) if kind == "light" else 255 - thumb_rgb.max(2)
            mean = np.asarray(
                Image.fromarray(center).filter(ImageFilter.BoxBlur(max(9, min(thumb.size) // 21)))
            )
            selected = (bits | (center.astype(np.int16) - mean > 16)) & region
            stroke = Image.fromarray(selected.astype(np.uint8) * 255)
            stroke = stroke.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(5))
            mask |= np.asarray(stroke.resize(im.size, Image.Resampling.BILINEAR)) > 40
    if mask.any():
        paint_region(rgb, mask, protect)
    out = Image.fromarray(rgb)
    if im.mode == "RGBA":
        out.putalpha(im.getchannel("A"))
    elif im.mode == "L":
        out = out.convert("L")
    return out


def commit(temp, folder, stem, suffix):
    n = 1
    while True:
        path = folder / (stem + ("" if n == 1 else f" ({n})") + suffix)
        try:
            os.rename(temp, path)
            return path
        except FileExistsError:
            n += 1


def export_image(job, level, folder, same):
    pg = job.pages[0]
    if not pg.active(level):
        return None
    im = read_image(job.path)
    out = repair(im, pg.selected(level) + pg.edits)
    if not pg.active(level) or not ImageChops.difference(im, out).getbbox(alpha_only=False):
        return None
    suffix = job.path.suffix.lower() if same else ".png"
    fmt = Image.registered_extensions()[suffix]
    opts = {k: im.info[k] for k in ("icc_profile", "dpi") if im.info.get(k)}
    if fmt == "JPEG":
        opts.update(quality=98, subsampling=0)
        out = out.convert("RGB")
    elif fmt == "WEBP":
        opts.update(lossless=True, exact=True)
    elif fmt == "TIFF":
        opts.update(compression="tiff_deflate")
    folder.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    os.close(fd)
    try:
        out.save(temp, format=fmt, **opts)
        with Image.open(temp) as test:
            test.load()
            if test.size != im.size:
                raise ValueError("输出图片尺寸异常")
            if fmt == "PNG" and test.tobytes() != out.tobytes():
                raise ValueError("无损图片回读不一致")
        return commit(temp, folder, job.path.stem + "_去水印", suffix)
    finally:
        Path(temp).unlink(missing_ok=True)

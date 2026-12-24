"""边缘平台账号与配套徽标。用系统字体即时生成少量前缀的几何参照，无需 OCR。"""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from glaze import extrema, opacity, trial_metrics
from lettering import runs, reconstruct, clean_edges


@lru_cache(maxsize=1)
def references():
    items = []
    for family, labels in [
        (("msyh.ttc", "msyhbd.ttc"), ("小红书号", "抖音号", "快手号", "微博")),
        (("arial.ttf", "arialbd.ttf", "segoeuib.ttf"), ("bilibili", "Pixiv", "TikTok", "@")),
    ]:
        for font_name in family:
            try:
                font = ImageFont.truetype(font_name, 36)
            except OSError:
                continue
            for label in labels:
                stamp = Image.new("L", (230, 80))
                ImageDraw.Draw(stamp).text((0, 0), label, font=font, fill=255)
                stamp = stamp.crop(stamp.getbbox())
                w, h = stamp.size
                ref = stamp.resize((round(16 * w / h), 16), Image.Resampling.LANCZOS)
                template = np.asarray(ref.filter(ImageFilter.GaussianBlur(0.6)), dtype=np.float32)
                template -= template.mean()
                template /= max(1, np.linalg.norm(template))
                items.append((label, w / h, template))
    return items


def match_prefix(line, handle=False):
    """从行首或小图标后取样，比较去均值的笔画分布，容许字宽与字重变化。"""
    h, w = line.shape
    starts = [0]
    for a, b in runs(~line.any(0)):
        if 0.6 * h < a < 2.1 * h and b - a >= 0.12 * h:
            starts.append(int(b))
    best = 0, None, 0, 0
    for start in starts[:3]:
        view = line[:, start:]
        for name, aspect, tpl in references():
            if (handle and name != "@") or (name == "@" and not handle and not start):
                continue
            # 姓名或账号需有足够空间。短品牌行另外要求下方紧跟账号。
            if view.shape[1] < h * (aspect * 0.85 + (1.8 if name.endswith("号") else 0)):
                continue
            for scale in (0.91, 0.96, 1, 1.045, 1.1):
                width = round(h * aspect * scale)
                if width > view.shape[1] + 1:
                    continue
                img = Image.fromarray(view[:, :width].astype(np.uint8) * 255)
                arr = np.asarray(
                    img.resize(tpl.shape[::-1], Image.Resampling.BILINEAR), dtype=np.float32
                )
                arr -= arr.mean()
                score = float((arr * tpl).sum() / max(1, np.linalg.norm(arr)))
                if name.endswith("号") and score > 0.55:
                    # “抖音教程”等标题与“抖音号”前两个字相同，单独核对末字。
                    width_last = round(tpl.shape[1] / len(name))
                    a = arr[:, -width_last:]
                    ref = tpl[:, -width_last:]
                    tail = float(
                        (a * ref).sum() / max(0.001, np.linalg.norm(a) * np.linalg.norm(ref))
                    )
                    if tail < 0.51:
                        continue
                if score > best[0]:
                    best = score, name, start, width
    return best


def clusters(bits, spans):
    """横向合并相邻部件，保持上下行独立。"""
    h, w = bits.shape
    rad = max(4, round(min(w, h * 5) * 0.009))
    # 先补足左右留白，再合并相邻笔画。靠边时直接在原宽度上膨胀会截去首尾字符。
    joined = bits.copy()
    joined[1:] |= bits[:-1]
    joined[:-1] |= bits[1:]
    rad += 1
    wide = np.pad(joined, ((0, 0), (2 * rad + 1, 2 * rad)))
    index = np.cumsum(wide, axis=1, dtype=np.int32)
    for l, t, r, b, n, _ in spans(index[:, 2 * rad + 1 :] > index[:, : -2 * rad - 1]):
        r -= 2 * rad
        t, b = t + 1, b - 1
        if n > 30 and b - t >= 6 and r > l:
            yield int(l), int(t), int(r), int(b)


def rows(bits, spans):
    # 全角冒号和下划线两侧可能留有一个字宽的空白，按基线重新合并。
    groups = []
    for l, t, r, b in sorted(clusters(bits, spans)):
        for i, (a, y, c, d) in enumerate(groups):
            scale = max(b - t, d - y)
            if 0 <= l - c < 1.05 * scale and abs(t + b - y - d) < 0.63 * scale:
                groups[i] = (a, min(y, t), r, max(b, d))
                break
        else:
            groups.append((l, t, r, b))
    return groups


def has_handle(bits, offset):
    """核对账号行开头或微博字样后的 @，保留平台介绍及课程标题。"""
    h = bits.shape[0]
    for a, b in runs(bits.any(0)):
        if offset - 0.16 * h <= a <= offset + 0.8 * h and 0.63 * h <= b - a <= 1.36 * h:
            if (not offset and a > 0.16 * h) or bits.shape[1] - b < 1.25 * h:
                continue
            y = np.flatnonzero(bits[:, a:b].any(1))
            sample = bits[y[0] : y[-1] + 1, a:b]
            if match_prefix(sample, True)[0] > 0.57:
                return True
    return False


def account_tail(ink, offset):
    """核对号字后的窄字符和基线，避开平台名开头的中文标题。"""
    h, w = ink.shape
    letters = []
    for a, b in runs(ink.any(0)):
        if a < offset - 0.18 * h:
            continue
        y = np.flatnonzero(ink[:, a:b].any(1))
        height = y[-1] + 1 - y[0]
        if 0.14 * h < b - a < 0.80 * h and height > 0.48 * h:
            letters.append((a, b, y[-1]))
    if len(letters) < 3:
        return False
    x, r, baseline = np.asarray(letters).T
    return (
        x[0] - offset < 1.7 * h
        and w - r[-1] < h
        and np.median(np.diff(x)) < 0.86 * h
        and np.median(abs(baseline - np.median(baseline))) < h * 0.16
    )


def badge_score(crop, letters):
    """同一字形可在暗底上表现为白笔画，也可在白底上只剩很淡的灰影。"""
    best = 0
    image = Image.fromarray(crop.astype(np.float32))
    for name, _, ref in references():
        if name != "小红书号":
            continue
        target = ref[:, : round(ref.shape[1] * letters / len(name))]
        a = np.asarray(image.resize(target.shape[::-1], Image.Resampling.BILINEAR))
        a, b = a - a.mean(), target - target.mean()
        score = (a * b).sum() / max(0.001, np.linalg.norm(a) * np.linalg.norm(b))
        best = max(best, score)
    return best


def pale_badge(rgb, spans):
    """同时核对跨界账号的首字、浅色数字行、上方徽标和徽标下缘。"""
    h, w = rgb.shape[:2]
    if min(h, w) < 240:
        return
    x0, y0 = round(0.50 * w), round(0.78 * h)
    low, high = extrema(rgb[y0:, x0:])
    if (low > 235).mean() < 0.24:
        return
    W, H = w - x0, h - y0
    # “小”的竖钩在深色部分通常是独立的连通域，右端数字则与底色融在一起。
    for x, t, u, b, count, _ in spans(low > 165):
        s = b - t
        if not (
            max(12, 0.011 * min(w, h)) <= s <= 0.053 * min(w, h)
            and 0.14 * s < u - x < 0.49 * s
            and count > 0.055 * s * s
            and 0.55 * s < H - b < 3.6 * s
            and t > 2.3 * s
        ):
            continue
        l = u - round(0.58 * s)
        if l < 0 or W - l < 7 * s:
            continue
        glyph = low[t:b, l : l + s]
        if np.median(glyph) > 128 or badge_score(glyph, 1) < 0.65:
            continue
        # 字尾用白底上的低对比度投影定位。排除正文、实线和纯白留边。
        start = l + 4 * s
        tail = high[t : b + s // 3, start:]
        cols = np.flatnonzero(((tail < 246) & (tail > 150)).sum(0) >= max(2, s * 0.06))
        if len(cols) < 2.3 * s:
            continue
        group = max(np.split(cols, np.flatnonzero(np.diff(cols) > 0.52 * s) + 1), key=len)
        r = start + int(group[-1]) + 1
        if not (
            7 * s < r - l < 20 * s
            and 0.3 * s < W - r < min(0.13 * w, 4 * s)
            and len(group) > 0.40 * (r - start)
            and np.percentile(tail[:, : r - start], 3) > 175
        ):
            continue
        # 徽标可能被重复叠加。由最上方一行确定范围，保留下面的第二层投影。
        left, top = max(l + 2 * s, r - 5 * s), max(0, t - 4 * s)
        area = low[top : t - s // 2, left:r]
        if not area.size or np.percentile(area, 2) < 200 or np.median(area) < 245:
            continue
        ys = np.flatnonzero((area < 249).sum(1) >= max(4, s * 0.18))
        if not len(ys):
            continue
        first = top + int(ys[0])
        if not 1.15 * s < t - first < 3.65 * s:
            continue
        ink = np.clip(253 - low.astype(np.int16), 0, 14)
        step = max(1, round(s / 13))
        best = 0
        for size in range(round(s * 0.80), round(s * 1.21), step):
            for y in range(max(0, first - step * 2), first + step * 2 + 1, step):
                for a in range(left, r - 3 * size + 1, step):
                    line = ink[y : y + size, a : a + 3 * size]
                    score = badge_score(line, 3)
                    if score <= max(best, 0.40):
                        continue
                    base = ink[y + size : min(t, y + 2 * size), a : a + 3 * size]
                    if base.size and (base > 5).mean(1).max() > 0.44:
                        best = score
        if best:
            # 明确标出写回范围，读取轮廓时另向框外取样。
            box = (
                max(0, x0 + l - round(0.50 * s)) / w,
                max(0, y0 + first - round(0.63 * s)) / h,
                min(w, x0 + r + round(0.5 * s)) / w,
                min(h, y0 + b + round(0.58 * s)) / h,
            )
            return box, ((x0 + l) / w, (y0 + t) / h, (x0 + left) / w, s / h)


def contour_profile(rgb, protect, rows, size, anchor):
    """沿每条扫描线求暗部与亮部的中间亮度位置，对齐后再平均边缘的软硬程度。"""
    source = rgb[rows].astype(np.float32)
    gray = source.mean(2)
    margin = max(3, size // 3)
    dark = np.median(gray[:, :margin], axis=1)
    white = np.median(gray[:, -margin:], axis=1)
    valid = (white >= 238) & (white - dark > 100) & ~protect[rows].any(1)
    level = ((dark + white) / 2)[:, None]
    cross = (gray[:, :-1] < level) & (gray[:, 1:] >= level)
    valid &= cross.sum(1) == 1
    if valid.sum() < max(4, 0.6 * len(rows)):
        return
    i = np.flatnonzero(valid)
    j = cross[i].argmax(1)
    pos = j + (level[i, 0] - gray[i, j]) / (gray[i, j + 1] - gray[i, j])
    y = rows[i] - anchor
    slope, center = np.polyfit(y, pos, 1)
    if abs(slope) > 2 or np.std(pos - slope * y) > max(1.3, 0.06 * size):
        return
    nearest = np.argsort(abs(y))[: max(3, size // 6)]
    x = np.arange(gray.shape[1])
    profile = np.mean(
        [
            np.column_stack(
                [np.interp(x + pos[k] - center, x, channel) for channel in source[i[k]].T]
            )
            for k in nearest
        ],
        axis=0,
    )
    return center, slope, profile


def restore_badge(rgb, box, data, protect, clip=None):
    """保留白底标识旁的深色弧线，仅续接账号遮住的短段。"""
    h, w = rgb.shape[:2]
    l, t, r, b = box
    first, baseline, badge, size = (round(v * n) for v, n in zip(data, (w, h, w, h)))
    top = baseline - round(size * 0.29)
    left = max(0, first - 2 * size)
    split = badge - round(size * 0.36)
    pad = max(5, size // 2)
    if not (pad <= t < top < b <= h - pad and left <= l < split < r and split - left >= 3 * size):
        return False
    # 白底上的字和投影只比底色深几级。上方和下方都应有连续干净的白底。
    bright = rgb[t:b, split:r]
    if np.percentile(bright, 0.5) < 166 or np.median(bright) < 241:
        return False
    region = rgb[:, left:split]
    guard = protect[:, left:split]
    above = contour_profile(region, guard, np.arange(top - pad, top), size, top)
    below = contour_profile(region, guard, np.arange(b, b + pad), size, b)
    if above is None or below is None:
        return False
    x0, m0, upper = above
    x1, m1, lower = below
    span = b - top
    speed = (x1 - x0) / span
    if max(abs(m0 - speed), abs(m1 - speed)) > 0.55:
        return False
    # 三次 Hermite 插值同时匹配端点和切向，采样时按到轮廓的距离对齐。
    v = np.arange(span)[:, None] / span
    edge = x0 + (x1 - x0) * v * v * (3 - 2 * v) + span * v * (1 - v) * ((1 - v) * m0 - v * m1)
    x = np.arange(split - left)
    offset = x[l - left :] - edge
    curve = np.empty((span, split - l, 3), np.float32)
    for k in range(3):
        a = np.interp(offset + x0, x, upper[:, k])
        z = np.interp(offset + x1, x, lower[:, k])
        curve[:, :, k] = a * (1 - v) + z * v
    # 图标和数字所在的白区按列补底色，保留相片边缘原有的亮度变化。
    rim = np.r_[t - pad : t, b : b + pad]
    paper = rgb[rim, split:r].astype(np.float32)
    paper[protect[rim, split:r]] = np.nan
    if not np.isfinite(paper).all(2).any(0).all():
        return False
    white = np.nanmedian(paper, axis=0)
    if white.min() < 231:
        return False

    def blend(area, values):
        y, x = np.indices(area.shape[:2])
        d = np.minimum(np.minimum(y, len(area) - 1 - y), np.minimum(x, area.shape[1] - 1 - x))
        mix = np.clip(d / max(2, size * 0.15), 0, 1)[:, :, None]
        area[:] = np.rint(area + mix * (values - area)).clip(0, 255).astype(np.uint8)

    patch = rgb[t:b, l:r].copy()
    # 两个区域在干净白底内相接，图像内容一侧不参与徽标的填补。
    blend(patch[:, split - l :], white)
    line = np.concatenate((curve, np.broadcast_to(white, (span, r - split, 3))), axis=1)
    blend(patch[top - t :], line)
    write = ~protect[t:b, l:r]
    if clip is not None:
        write &= clip[t:b, l:r]
    rgb[t:b, l:r][write] = patch[write]
    return True


def candidates(detail, spans):
    h, w = detail.shape[:2]
    band = round(h * 0.21)
    if min(w, h) < 180:
        return
    for offset in (0, h - band):
        low, high = extrema(detail[offset : offset + band])
        for bright, plane in ((True, low), (False, 255 - high)):
            near = np.asarray(
                Image.fromarray(plane).filter(ImageFilter.BoxBlur(max(6, min(w, h) // 60)))
            )
            bits = (plane > 105) & (plane.astype(np.int16) - near > 25)
            rects = rows(bits, spans)
            if len(rects) > 90:
                continue
            for l, t, r, b in rects:
                size = b - t
                if not (9 <= size < min(w, h) * 0.079 and 3.1 * size < r - l < 0.5 * w):
                    continue
                if min(l, w - r) > 0.105 * w and (not offset or abs(l + r - w) > 0.18 * w):
                    continue
                if (t if not offset else band - b) > min(0.155 * h, 4.5 * size):
                    continue
                ink = bits[t:b, l:r]
                if not 0.12 < ink.mean() < 0.70:
                    continue
                score, name, lead, length = match_prefix(ink)
                pieces = [(l, t, r, b)]
                if not name or score < (0.78 if name == "@" else 0.64):
                    # 实色 @ 账号的字缝易被反向识别为暗字。只在下角核实独立的 @ 和紧随的昵称。
                    if (
                        not offset
                        or min(l, w - r, band - b) < 2
                        or max(min(l, w - r), band - b) > 1.6 * size
                        or r - l < 4 * size
                        or (plane[t:b, l:r][ink] > 238).mean() < 0.42
                        or not has_handle(ink, 0)
                    ):
                        continue
                    score, _, lead, length = match_prefix(ink, True)
                    if lead or score < 0.81:
                        continue
                    name = "独立 @昵称"
                elif name.endswith("号"):
                    identified = account_tail(ink, lead + length)
                    # 胶囊标识或短品牌名与账号行左右对齐，限制距离和宽度。
                    logos = rects
                    if name == "小红书号" and bright:
                        # 红底白字的胶囊会被白字切成碎块，按外侧红色连通域补齐。
                        top = max(0, t - 4 * size)
                        sample = detail[offset + top : offset + t, l:r].astype(np.int16)
                        red = (sample[:, :, 0] > 160) & (
                            sample[:, :, 0] - sample[:, :, 1:].max(2) > 65
                        )
                        logos = rects + [
                            (a + l, z + top, c + l, d + top)
                            for a, z, c, d, n, _ in spans(red)
                            if n > 0.42 * (c - a) * (d - z)
                            and 1.6 * (d - z) < c - a < 3.8 * (d - z)
                        ]
                    above = [
                        v
                        for v in logos
                        if 0 <= t - v[3] < size * 1.2
                        and 0.55 * size < v[3] - v[1] < 2.45 * size
                        and 1.1 * size < v[2] - v[0] < min(6 * size, r - l)
                        and min(abs(v[0] - l), abs(v[2] - r)) < size * 0.75
                    ]
                    if above:
                        pieces.append(max(above, key=lambda v: (v[2] - v[0]) * (v[3] - v[1])))
                    if not identified:
                        name = None
                elif name == "@":
                    if not lead or r - l - lead < 3.5 * size or not offset:
                        continue
                    name = "图标与 @昵称"
                elif name == "微博":
                    if r - l - lead - length < 2.2 * size or (
                        not lead and not has_handle(ink, length)
                    ):
                        continue
                else:
                    lower = [
                        v
                        for v in rects
                        if 0 <= v[1] - b < size * 1.15
                        and 0.44 * size < v[3] - v[1] < 1.52 * size
                        and 2.4 * size < v[2] - v[0] < 0.49 * w
                        and min(abs(l - v[0]), abs(r - v[2])) < 0.6 * size
                        and has_handle(bits[v[1] : v[3], v[0] : v[2]], 0)
                    ]
                    if not lower:
                        continue
                    pieces.append(min(lower, key=lambda v: v[1]))
                pad = max(9, round(size * 0.52))
                x = min(p[0] for p in pieces) - pad
                y = min(p[1] for p in pieces) + offset - pad
                u = max(p[2] for p in pieces) + pad
                v = max(p[3] for p in pieces) + offset + pad
                x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
                parts = tuple(
                    (
                        (a - x) / (u - x),
                        (z + offset - y) / (v - y),
                        (c - x) / (u - x),
                        (d + offset - y) / (v - y),
                    )
                    for a, z, c, d in pieces
                )
                yield (x / w, y / h, u / w, v / h), name, (parts, bright, lead / size)


def textured_prefix(rgb, alpha, height):
    """亮底会淹没角标。用相对混色强度定位前缀，核实最后的“号”字和账号空间。"""
    size = round(height)
    if size < 12 or rgb.shape[1] < size * 4.6:
        return
    plane = rgb.min(2) if alpha > 0 else 255 - rgb.max(2)
    strength = opacity(plane, range(2, min(24, int(0.68 * size)) + 1))
    mask = strength > abs(alpha) * 0.60
    # 候选范围由混色边缘估计，前缀两侧存在少量定位误差。
    best = 0, ""
    step = max(1, size // 20)
    for h in range(round(size * 0.84), size + 1, step):
        for x in range(round(size * 0.27), round(size * 0.55), step):
            for y in range((len(rgb) - h) // 2 - 2, (len(rgb) - h) // 2 + 3, step):
                line = mask[y : y + h, x:]
                for name, aspect, ref in references():
                    if not name.endswith("号") or line.shape[1] < h * (aspect + 1.65):
                        continue
                    crop = Image.fromarray(line[:, : round(h * aspect)].astype(np.uint8) * 255)
                    patch = np.asarray(
                        crop.resize(ref.shape[::-1], Image.Resampling.BILINEAR), dtype=np.float32
                    )
                    patch -= patch.mean()
                    score = float((patch * ref).sum() / max(1, np.linalg.norm(patch)))
                    if score <= max(0.56, best[0]):
                        continue
                    n = round(ref.shape[1] / len(name))
                    a, b = patch[:, -n:], ref[:, -n:]
                    tail = (a * b).sum() / max(0.001, np.linalg.norm(a) * np.linalg.norm(b))
                    if tail > 0.42:
                        best = score, name
    return best[1]


def weave_fill(rgb, strokes, zone, protect, grow):
    """从笔画外检测重复底纹。用同一相位的可见颜色续线，拒绝不一致的样本。"""
    if zone.sum() > 120000:
        return
    clear = ~grow(strokes, 1) & ~protect
    color = rgb.astype(np.int16)
    periods = []
    for axis in (0, 1):
        work = np.swapaxes(color, 0, axis)
        known = np.swapaxes(clear, 0, axis)
        errors = []
        for step in range(1, min(42, len(work) // 2)):
            take = known[:-step] & known[step:]
            if take.sum() < 120:
                break
            diff = abs(work[:-step][take] - work[step:][take]).max(1)
            errors.append(np.minimum(diff, 30).mean())
        if len(errors) < 6:
            continue
        best = int(np.argmin(errors[2:])) + 2
        if errors[best] < 1.4 and errors[0] > 3 and np.median(errors) > 4:
            periods.append((axis, best + 1))
    if not periods:
        return
    y, x = np.nonzero(zone & ~protect)
    if not len(y):
        return
    observations = []
    for axis, step in periods:
        for k in (-3, -2, -1, 1, 2, 3):
            v, u = (y + k * step, x) if axis == 0 else (y, x + k * step)
            ok = (v >= 0) & (u >= 0) & (v < len(rgb)) & (u < rgb.shape[1])
            v, u = v % len(rgb), u % rgb.shape[1]
            observations.append(np.where((ok & clear[v, u])[:, None], color[v, u], 512))
    obs = np.stack(observations)
    valid = (obs[:, :, 0] < 512).sum(0)
    median = np.sort(obs, axis=0)[valid // 2, np.arange(len(y))]
    agree = (abs(obs - median).max(2) <= 2).sum(0)
    stable = (agree >= 2) & (agree >= valid * 0.65)
    body = strokes[y, x]
    if not body.any() or stable[body].mean() < 0.95:
        return
    fixed = rgb.copy()
    change = stable & (abs(color[y, x] - median).max(1) > 2)
    fixed[y[change], x[change]] = median[change]
    return fixed


def restore(rgb, data, protect, grow, gradient_fill):
    """按原尺寸重定位文字与投影，避免把整块矩形的清晰底图一起重画。"""
    parts, bright, lead = data
    h, w = rgb.shape[:2]
    if h * w > 1_400_000:
        return False
    low, high = extrema(rgb)
    plane = low if bright else 255 - high
    mask = np.zeros((h, w), bool)
    for i, part in enumerate(parts):
        l, t, r, b = (round(n * v) for n, v in zip((w, h, w, h), part))
        size = b - t
        extra = max(3, round(size * 0.15))
        l, t, r, b = max(0, l - extra), max(0, t - extra), min(w, r + extra), min(h, b + extra)
        near = np.asarray(Image.fromarray(plane).filter(ImageFilter.BoxBlur(round(0.55 * size))))
        stroke = (plane > 90) & (plane.astype(np.int16) - near > 15)
        mask[t:b, l:r] = stroke[t:b, l:r]
        if i == 0:
            radius = max(3, min(12, round(0.17 * size)))
            if lead:
                mask[t:b, l : l + round(size * lead)] = True
        elif (r - l) < size * 5 and parts[1][1] < parts[0][1]:
            # 上方胶囊中有镂空和底板，均属于图标。
            mask[t:b, l:r] = True
    zone = grow(mask, radius)
    if not mask.any():
        return False
    edge = zone[[0, -1]].any() or zone[:, [0, -1]].any()
    y, x = np.nonzero(zone)
    gradient = gradient_fill(rgb, zone | protect, y, x)
    if gradient is not None:
        fixed = rgb.copy()
        fixed[y, x] = gradient
    else:
        if edge:
            # 贴边缺口没有两侧样本，只采信有足够背景支持的渐变拟合。
            return False
        fixed = weave_fill(rgb, mask, zone, protect, grow)
        if fixed is not None and trial_metrics(rgb, fixed)[0] > 0.12:
            rgb[:] = fixed
            return True
        fixed = reconstruct(rgb, mask, zone, None, grow)
    if not clean_edges(rgb, fixed, mask):
        return False
    write = zone & ~protect
    rgb[write] = fixed[write]
    return True

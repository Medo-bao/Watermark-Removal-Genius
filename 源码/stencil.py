"""用系统字体拟合已经检出的斜排大写字行和平台账号。仅把通过混色边界复核的字形用于反解。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def upright(field, angle, size):
    """用字顶和基线两处相反的突变细化角度及大写字高。"""
    image = Image.fromarray(field)
    best = None
    for degree in range(round(angle) - 3, round(angle) + 4):
        line = image.rotate(degree, resample=Image.Resampling.BILINEAR, expand=True)
        low = max(0, round(line.height * 0.5 - size * 0.73))
        roi = np.asarray(line)[low : line.height - low]
        edge = np.diff(np.maximum(roi - 0.05, 0).sum(1))
        mid = len(edge) // 2
        if mid < 4:
            continue
        top = int(edge[:mid].argmax())
        base = mid + int(edge[mid:].argmin())
        score = edge[top] - edge[base]
        if best is None or score > best[0]:
            best = score, degree, low + top + 1, low + base + 1, line
    return best


def align(roi, family):
    """逐字滑动比较笔画内外的方向响应，用实际字宽寻找一组互不重叠的字模。"""
    height, width = roi.shape
    try:
        ref = ImageFont.truetype(family, 80)
    except OSError:
        return
    size = round((height - 6) * 80 / -ref.getbbox("H", anchor="ls")[1])
    font = ImageFont.truetype(family, size)
    power = np.r_[0, np.cumsum((roi**2).sum(0))]
    choices = [[] for _ in range(width)]
    for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        w = round(font.getlength(char))
        if not 0 < w < width:
            continue
        glyph = Image.new("L", (w, height))
        ImageDraw.Draw(glyph).text((0, height - 3), char, font=font, fill=255, anchor="ls")
        fg = np.asarray(glyph, dtype=np.float32) / 255
        smooth = np.asarray(glyph.filter(ImageFilter.BoxBlur(4)), dtype=np.float32) / 255
        symbol = fg - smooth + 0.26 * (fg - 0.46)
        windows = np.lib.stride_tricks.sliding_window_view(roi, w, axis=1)
        response = np.einsum("ijk,ik->j", windows, symbol)
        score = response / (
            np.linalg.norm(symbol) * np.sqrt(np.maximum(0.01, power[w:] - power[:-w]))
        )
        for x in np.flatnonzero(score > 0.37):
            choices[x].append((w, char, score[x]))
    reward = np.zeros(width + 1)
    prev = [None] * (width + 1)
    for x, options in enumerate(choices):
        if reward[x] > reward[x + 1]:
            reward[x + 1] = reward[x]
            prev[x + 1] = prev[x]
        for w, char, score in options:
            value = reward[x] + w * (score - 0.18)
            if value > reward[x + w]:
                reward[x + w] = value
                prev[x + w] = (x, char, w)
    found = []
    hit = prev[-1]
    while hit:
        found.append(hit)
        hit = prev[hit[0]]
    if len(found) < 3 or sum(item[2] for item in found) < width * 0.6:
        return
    return reward[-1] / width, family, size, found[::-1]


def register(field, angle, size, origin):
    fit = upright(field, angle, size)
    if not fit:
        return
    _, degree, top, base, line = fit
    if not (0.64 * size <= base - top <= 1.16 * size and 3 <= top and base + 3 <= line.height):
        return
    roi = np.asarray(line)[top - 3 : base + 3]
    fonts = ("segoeuib.ttf", "arialbd.ttf", "arial.ttf", "timesbd.ttf")
    match = max(filter(None, (align(roi, face) for face in fonts)), default=None)
    if not match or match[0] < 0.32:
        return
    _, family, px, found = match
    text = "".join(c for _, c, _ in found)
    left, right = found[0][0], found[-1][0] + found[-1][2]
    if right - left - sum(w for _, _, w in found) > 0.3 * size:
        return
    # 撤销旋转求字行起点。只计算候选图块，使用整幅图片的坐标系保留亚像素位置。
    h, w = field.shape
    cx, cy = origin
    rad = np.deg2rad(degree)
    c, s = np.cos(rad), np.sin(rad)
    du, dv = cx - c * cx - s * cy, cy + s * cx - c * cy
    mid = du + (c * w + s * h + left + right - line.width) / 2
    baseline = round(dv + (c * h - s * w - line.height) / 2 + base)
    # 在原图最可靠的亮暗过渡上比较候选模板。使用双线性采样初筛，最后再按原尺寸生成掩码。
    y, x = np.nonzero(abs(field) > 0.12)
    u = c * (x + 0.5) + s * (y + 0.5) + du - 0.5
    v = -s * (x + 0.5) + c * (y + 0.5) + dv - 0.5
    ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - ix, v - iy
    strength = field[y, x]
    best = None
    for n in range(px - 2, px + 4):
        font = ImageFont.truetype(family, n)
        span = round(font.getlength(text))
        start = round(mid - span / 2)
        stamp = Image.new("L", (span + 16, n + 16))
        ImageDraw.Draw(stamp).text((8, n + 4), text, anchor="ls", font=font, fill=255)
        bits = np.asarray(stamp)
        for dx in range(start - 2, start + 3):
            x0 = (ix - dx + 8).clip(0, stamp.width - 2)
            for dy in range(baseline - 2, baseline + 3):
                y0 = (iy - dy + n + 4).clip(0, stamp.height - 2)
                a = bits[y0, x0] * (1 - fx) + bits[y0, x0 + 1] * fx
                b = bits[y0 + 1, x0] * (1 - fx) + bits[y0 + 1, x0 + 1] * fx
                score = (strength * (a * (1 - fy) + b * fy)).sum()
                if best is None or score > best[0]:
                    best = score, font, stamp.size, du - dx + 8, dv - dy + n + 4
    _, font, shape, tx, ty = best

    def render(code):
        stamp = Image.new("L", shape)
        ImageDraw.Draw(stamp).text((8, font.size + 4), text, anchor="ls", font=font, fill=code)
        return stamp.transform(
            (w, h), Image.Transform.AFFINE, (c, s, tx, -s, c, ty), Image.Resampling.BICUBIC
        )

    return render


def account(field, name, size):
    """在已知前缀附近拟合实际字形和基线。号码仅取与原图混色边缘吻合的数字。"""
    h, w = field.shape
    best = None
    for family in ("msyh.ttc", "msyhbd.ttc"):
        for n in range(round(size * 0.83), round(size * 1.1) + 1):
            try:
                font = ImageFont.truetype(family, n)
            except OSError:
                break
            l, t, r, b = font.getbbox(name, anchor="ls")
            if r - l >= w or b - t >= h:
                continue
            mask = Image.new("L", (r - l, b - t))
            ImageDraw.Draw(mask).text((-l, -t), name, font=font, anchor="ls", fill=255)
            fg = np.asarray(mask, dtype=np.float32) / 255
            fg -= fg.mean()
            x0 = round(size * 0.22)
            y0 = max(0, (h - mask.height) // 2 - 4)
            area = field[y0 : y0 + mask.height + 8, x0 : x0 + mask.width + round(size * 0.33)]
            if area.shape[1] < mask.width or area.shape[0] < mask.height:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(area, fg.shape)
            scores = np.einsum("ijkl,kl->ij", windows, fg) / np.linalg.norm(fg)
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            if best is None or scores[i, j] > best[0]:
                best = scores[i, j], font, int(x0 + j - l), int(y0 + i - t)
    if not best:
        return
    _, font, x, y = best
    dx = x + round(font.getlength(name))
    width = round(font.getlength("0"))
    digits = []
    for digit in "0123456789":
        mask = Image.new("L", (width, h))
        ImageDraw.Draw(mask).text((0, y), digit, font=font, anchor="ls", fill=255)
        digits.append(np.asarray(mask, dtype=np.float32) / 255)
    prior = np.stack(digits)
    prior -= prior.mean((1, 2), keepdims=True)
    prior /= np.maximum(1, np.linalg.norm(prior, axis=(1, 2), keepdims=True))
    remaining = field[:, dx:]
    if remaining.shape[1] < width * 2:
        return
    windows = np.lib.stride_tricks.sliding_window_view(remaining, width, axis=1)
    weights = np.einsum("ijk,lik->jl", windows, prior)
    weights /= np.maximum(0.4, np.sqrt(np.einsum("ijk,ijk->j", windows, windows)))[:, None]
    options = []
    for gap in ("", " ", ":", ": ", "：", "： "):
        skip = round(font.getlength(gap))
        take = weights[skip::width]
        if not len(take):
            continue
        values = take.max(1)
        text = "".join(str(a) for a in take.argmax(1))
        options.append((np.maximum(values - 0.3, 0).sum(), gap, text, values))
    if not options:
        return
    _, gap, text, values = max(options, key=lambda q: q[0])
    if (values > 0.37).sum() < 2:
        return
    count = np.flatnonzero(values > 0.34)[-1] + 1

    # 高光中整位数字可能完全不可见。保留空位，禁止用猜测的字形改变原画。
    def render(code):
        stamp = Image.new("L", (w, h))
        draw = ImageDraw.Draw(stamp)
        draw.text((x, y), name + gap, font=font, anchor="ls", fill=code)
        left = dx + round(font.getlength(gap))
        for i, char in enumerate(text[:count]):
            if values[i] >= 0.32:
                draw.text((left + i * width, y), char, font=font, anchor="ls", fill=code)
        return stamp

    return render


def recover(source, field, angle, size, origin, alpha, allowed, prefix):
    """用字边评价修复。正确反解会增强穿过字芯的原画线条。"""
    render = account(field, prefix, size) if prefix else register(field, angle, size, origin)
    if not render:
        return
    original = source.astype(np.int16)
    best = None
    # 对同一组字边比较邻近的 8 位覆盖量，避免亮背景使不透明度估计整体偏低。
    center = round(alpha * 255)
    for code in range(center - 2, center + 3):
        coverage = np.asarray(render(code), dtype=np.float32)
        if coverage.max() >= 254:
            continue
        active = coverage > 0
        if active.sum() < 80 or (active & ~allowed).sum() > 0.02 * active.sum():
            return
        corrected = 255 - (255 - original) * 255.0 / (255 - coverage[:, :, None])
        if (corrected.min(2) < -4).sum() > 0.005 * active.sum():
            continue
        result = np.clip(corrected + 0.5, 0, 255).astype(np.int16)
        before, after = [], []
        for axis in (0, 1):
            edge = abs(np.diff(coverage, axis=axis)) > 0.4 * code
            before.append(abs(np.diff(original, axis=axis)[edge]).max(1))
            after.append(abs(np.diff(result, axis=axis)[edge]).max(1))
        initial = np.concatenate(before)
        residual = np.concatenate(after)
        if len(initial) < 80:
            return
        gain = 1 - residual.sum() / max(1, initial.sum())
        if gain < 0.32 or (residual > initial + 5).mean() > 0.18:
            continue
        # 真实轮廓可能恰好穿过字边，另要求多数可辨笔画在反解后几乎连续。
        clear = (initial >= 8) & (residual <= (7 if prefix else 4))
        if clear.sum() < 0.42 * max(1, (initial >= 8).sum()):
            continue
        cost = np.minimum(residual, 12).mean()
        if best is None or cost < best[0]:
            best = cost, result.astype(np.uint8), float(gain)
    if best:
        return best[1:]

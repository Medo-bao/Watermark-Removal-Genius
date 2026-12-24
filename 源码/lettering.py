"""暗色插画上的多行角标。按字行核对合成强度，分别处理字芯与压缩边缘。"""

import numpy as np
from glaze import extrema, line_samples, restore_quiet, trial_metrics


def runs(bits):
    return np.flatnonzero(np.diff(np.r_[False, bits, False])).reshape(-1, 2)


def bands(low):
    """投影检测行高差异很大的主标、副标和小字号署名。"""
    h, w = low.shape
    edges = low > 114
    groups = runs(edges.sum(1) >= max(3, round(w * 0.012)))
    if len(groups) > 38:
        return []
    lines = []
    for t, b in groups:
        size = b - t
        if size < 7 or t < 2 or b > h - 2:
            continue
        line = edges[t:b]
        xs = np.flatnonzero(line.sum(0) > size * 0.05)
        if not len(xs):
            continue
        l, r = xs[0], xs[-1] + 1
        if l < 2 or r > w - 2 or not 2.6 * size < r - l < 21 * size:
            continue
        ink = line[:, l:r]
        if (
            not 0.105 < ink.mean() < 0.63
            or min(q.mean() for q in np.array_split(ink, 4, axis=1)) < 0.045
        ):
            continue
        lines.append((l, t, r, b))
    return lines


def pairs(low):
    h, w = low.shape
    unit = min(h, w)
    if unit < 150:
        return
    for bottom in (True, False):
        for right in (True, False):
            for fraction in (0.39, 0.65):
                # 裁切截图可能使整组标记明显变大，仅在近角落的局部区域扩大搜索。
                width = round(w * fraction)
                depth = round(h * (0.23 if fraction < 0.5 else 0.57))
                if fraction > 0.5 and (not bottom or max(h, w) > 1300):
                    continue
                x = w - width if right else 0
                y = h - depth if bottom else 0
                rows = bands(low[y : y + depth, x : x + width])
                for top, sub in zip(rows, rows[1:]):
                    a, t, c, d = top
                    u, v, r, b = sub
                    height = d - t
                    short = b - v
                    wide = max(c - a, r - u)
                    if not (0.72 * short < height < 5.1 * short and 2 <= v - d < height * 0.88):
                        continue
                    if min(c - a, r - u) < wide * 0.49 or abs(a + c - u - r) > wide * 0.22:
                        continue
                    if (fraction > 0.5) != (wide > 0.34 * w):
                        continue
                    if (width - max(r, c) if right else min(a, u)) > min(0.108 * w, wide * 0.44):
                        continue
                    if (depth - b if bottom else t) > min(0.31 * h, wide * 0.75):
                        continue
                    pad = max(7, round(height * 0.13))
                    left = max(0, x + min(a, u) - pad)
                    right_edge = min(w, x + max(c, r) + pad)
                    upper = max(0, y + t - pad)
                    lower = min(h, y + b + pad)
                    yield (
                        (left / w, upper / h, right_edge / w, lower / h),
                        (y + (d + v) / 2 - upper) / (lower - upper),
                    )


def pen_ink(rgb):
    low, high = extrema(rgb)
    return (low > 154) & (high - low < 34)


def dated_signatures(detail, spans):
    """在暗底下角配对起伏不齐的手写字和居中的小日期。单独的日期不触发。"""
    h, w = detail.shape[:2]
    unit = min(w, h)
    if unit < 200:
        return
    width, depth = round(unit * 0.31), round(unit * 0.16)
    for left in (0, w - width):
        ink = pen_ink(detail[-depth:, left : left + width])
        # 排除出界和过大的高光。小图中的日期分隔点可能只剩一个亮像素。
        parts = [
            (x, t, r, b)
            for x, t, r, b, _, _ in spans(ink)
            if 0 < x < r < width and 0 < t < b < depth and max(r - x, b - t) < 0.55 * depth
        ]
        rows = np.zeros(depth, bool)
        for _, t, _, b in parts:
            rows[t:b] = True
        lines = runs(rows)
        for (t, d), (v, b) in zip(lines, lines[1:]):
            size, small = d - t, b - v
            if not (
                small >= 7
                and 1.65 * small <= size <= 4.8 * small
                and 1 <= v - d <= 0.64 * size
                and depth - b <= 1.2 * size
            ):
                continue
            main = [(x, y, r, z) for x, y, r, z in parts if t <= y < d and z - y >= 0.42 * size]
            if not 3 <= len(main) <= 10:
                continue
            x0 = min(x for x, _, _, _ in main)
            x1 = max(r for _, _, r, _ in main)
            wide = x1 - x0
            # 印刷标题、相机时间戳通常有整齐的基线和统一的字高。
            if not (
                2.3 * size < wide < 7.5 * size
                and (x0 if left == 0 else width - x1) < 1.15 * size
                and np.ptp([z for _, _, _, z in main]) >= 0.14 * size
                and np.ptp([z - y for _, y, _, z in main]) >= 0.18 * size
            ):
                continue
            date = sorted(part for part in parts if v <= part[1] < b)
            dots = [
                i
                for i, (x, y, r, z) in enumerate(date)
                if max(r - x, z - y) <= 0.4 * small and y >= v + 0.53 * small
            ]
            if len(dots) != 2:
                continue
            i, j = dots
            if not (2 <= i <= 4 and 1 <= j - i - 1 <= 2 and 1 <= len(date) - j - 1 <= 2):
                continue
            if any(z - y < 0.46 * small for k, (_, y, _, z) in enumerate(date) if k not in dots):
                continue
            a, c = date[0][0], date[-1][2]
            if not (
                0.36 * wide <= c - a <= wide
                and abs(a + c - x0 - x1) <= 0.26 * wide
                and 3.4 * small < c - a < 8.5 * small
                and 0.09 < ink[t:d, x0:x1].mean() < 0.46
                and 0.13 < ink[v:b, a:c].mean() < 0.59
            ):
                continue
            pad = max(5, round(size * 0.27))
            l = max(0, left + min(a, x0) - pad)
            r = min(w, left + max(c, x1) + pad)
            top = h - depth + t - pad
            end = min(h, h - depth + b + pad)
            yield (l / w, top / h, r / w, end / h), size / (end - top)
            break


def restore_pen(rgb, height, protect, grow, bridge):
    """仅续接手写笔画及抗锯齿边缘，保留字间的原始光带和底纹。"""
    strokes = pen_ink(rgb)
    radius = max(1, round(height * len(rgb) * 0.06))
    mask = grow(strokes, radius)
    if not 0.04 < strokes.mean() < 0.38 or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return False
    # 细笔的字芯接近白色，强行反解会放大色差。只有笔画两侧都较平滑时才补色。
    rim = grow(mask, radius + 2) & ~mask
    if np.percentile(rgb[rim].min(1), 98) > 126:
        return False
    for axis in (0, 1):
        near = np.swapaxes(rim, 0, axis)
        adjacent = near[1:] & near[:-1]
        if not adjacent.any():
            return False
        step = np.diff(np.swapaxes(rgb, 0, axis).astype(np.int16), axis=0)
        if np.percentile(abs(step[adjacent]).max(1), 99) > 13:
            return False
    fixed = rgb.copy()
    restore_quiet(fixed, mask, np.zeros_like(mask), bridge, grow)
    if not clean_edges(rgb, fixed, strokes):
        return False
    write = mask & ~protect
    rgb[write] = fixed[write]
    return True


def opacity_peak(rgb, bits, grow):
    """仅让两边背景一致的采样点参与投票，估计白字的实际覆盖率。"""
    lo, _ = extrema(rgb)
    high = np.percentile(lo[bits], 85)
    yy, xx = np.where(bits & (lo > high - 22))
    if yy.size < 45 or high > 244:
        return
    fg = rgb[yy, xx].astype(np.float32)
    known = ~grow(bits, 3)
    observations = []
    cores = ~grow(~bits, 1)
    pairs = []
    for a, b, p, q, span, t, valid in line_samples(rgb, known, yy, xx):
        bg = a + (b - a) * t
        v = 255 - bg
        alpha = np.sum(v * (fg - bg), 1) / np.maximum(1, np.sum(v * v, 1))
        delta = abs(bg + v * alpha[:, None] - fg).max(1)
        match = valid & (abs(a - b).max(1) < 26) & (delta < 11) & (alpha > 0.36) & (alpha < 0.96)
        observations.append(alpha[match])
        # 取样时不按估计透明度筛字芯，否则实色字也会因筛选偏差呈现相关性。
        body = valid & cores[yy, xx] & (abs(a - b).max(1) < 26)
        pairs.append(np.column_stack((bg[body], fg[body])))
    data = np.concatenate(observations)
    if data.size < max(28, yy.size * 0.17):
        return
    hist = np.bincount(np.rint(255 * data).astype(int), minlength=256)
    mode = np.convolve(hist, np.ones(9), "same").argmax() / 255
    core = data[abs(data - mode) < 0.029]
    if len(core) < len(data) * 0.44 or not 0.43 < mode < 0.929:
        return
    peak = float(np.median(core))
    return peak, follows_background(np.concatenate(pairs), 1 - peak)


def follows_background(pairs, transmission):
    """比较同一通道在不同底色上的字芯，抗锯齿和 JPEG 噪声用分组中位数抑制。"""
    if len(pairs) < 36:
        return False
    n = max(8, len(pairs) // 6)
    for k in range(3):
        ordered = pairs[pairs[:, k].argsort()]
        diff = np.median(ordered[-n:], axis=0) - np.median(ordered[:n], axis=0)
        expected = diff[k] * transmission
        if expected >= 1.5 and max(1.25, expected * 0.45) <= diff[k + 3] <= 1.7 * expected + 1:
            return True
    return False


def stacked(im, detail, spans, grow):
    low, _ = extrema(detail)
    for box, cut in pairs(low):
        coords = tuple(round(v * n) for v, n in zip(box, im.size * 2))
        l, t, r, b = coords
        if (r - l) * (b - t) > 1_400_000:
            continue
        patch = np.asarray(im.crop(coords))
        mid = round(len(patch) * cut)
        strengths = []
        for row in (patch[:mid], patch[mid:]):
            plane, _ = extrema(row)
            bits = plane > 114
            if not 0.055 < bits.mean() < 0.51:
                break
            peak = opacity_peak(row, bits, grow)
            if peak is None:
                break
            # 需要多个独立字形和共同的印色，避免把单独的反光物体纳入。
            parts = [
                part for part in spans(bits) if part[3] - part[1] > 0.24 * len(row) and part[4] > 8
            ]
            if len(parts) < 3:
                break
            strengths.append(peak)
        if len(strengths) != 2:
            continue
        top, sub = (value for value, _ in strengths)
        if abs(top - sub) > 0.055:
            continue
        yield box, max(top, sub), any(follows for _, follows in strengths)


def blur(color, radius):
    # 在浮点域平滑，避免整数舍入误差在反解后放大成色块。
    for _ in range(2):
        for axis in (0, 1):
            a = np.swapaxes(color, 0, axis)
            pad = np.pad(a, ((radius + 1, radius), (0, 0), (0, 0)), mode="edge")
            acc = np.cumsum(pad, axis=0, dtype=np.float64)
            n = 2 * radius + 1
            color = np.swapaxes(((acc[n:] - acc[:-n]) / n).astype(np.float32), 0, axis)
    return color


def directions(color, mask):
    """沿不同斜率寻找成对的可靠边界。让跨越同一色块的短线段优先续接。"""
    yy, xx = np.nonzero(mask)
    total = np.zeros((len(yy), 1), np.float32)
    values = np.zeros((len(yy), 3), np.float32)
    for axis in (0, 1):
        holes = np.swapaxes(mask, 1, axis)
        src = np.swapaxes(color, 1, axis)
        y, x = (xx, yy) if axis == 0 else (yy, xx)
        h, w = holes.shape
        pos = np.arange(w, dtype=np.int32)
        for step in range(-4, 4):
            shear = np.rint(pos * (step / 4)).astype(np.int32)
            # 平移每列后扫描同一行。边界回绕的点不参与计算。
            rows = (np.arange(h)[:, None] + shear) % h
            missing = holes[rows, pos]
            row = (y - shear[x]) % h
            a = np.maximum.accumulate(np.where(missing, -1, pos), 1)[row, x].clip(0, w - 1)
            b = np.minimum.accumulate(np.where(missing, w, pos)[:, ::-1], 1)[row, w - 1 - x].clip(
                0, w - 1
            )
            u = y + shear[a] - shear[x]
            v = y + shear[b] - shear[x]
            valid = (u >= 0) & (u < h) & (v >= 0) & (v < h) & (a < x) & (b > x)
            left = src[u % h, a]
            right = src[v % h, b]
            span = np.maximum(1, b - a).astype(np.float32)
            dist = span * np.sqrt(1 + (step / 4) ** 2)
            contrast = abs(left - right).max(1)
            weight = valid / ((dist + 5) ** 2 * (1 + (contrast / 18) ** 3))
            mix = ((x - a) / span).astype(np.float32)[:, None]
            values += weight[:, None] * (left + (right - left) * mix)
            total += weight[:, None]
    out = color.copy()
    out[yy, xx] = values / np.maximum(total, 1.0e-12)
    return out


def texture(color, zone, base, grow):
    """只从本图未污染的平缓区域取样高频残差。保留各通道相关性，避开强边缘。"""
    usable = ~grow(zone, 3)
    detail = color - blur(color, 1)
    energy = abs(detail).max(2)
    pool = usable & (energy < 9) & ~grow(energy > 12, 2)
    if pool.sum() < 96 or np.median(energy[pool]) < 0.65:
        return
    rng = np.random.default_rng(0)
    # 亮度接近的背景优先。通过中心化消除残差本身的微弱偏色。
    light = color.mean(2)
    target = base.mean(2)
    for low in range(0, 256, 32):
        take = zone & (target >= low) & (target < low + 32)
        if not take.any():
            continue
        samples = detail[pool & (abs(light - low - 16) < 24)]
        if len(samples) < 96:
            samples = detail[pool]
        samples -= samples.mean(0)
        base[take] += samples[rng.integers(len(samples), size=take.sum())]


def transfer_edges(color, base, zone):
    """白色混合将色差和到白点的距离按相同比例缩小。用它们的比值定位被字遮住的彩色边界。"""
    gray = color.mean(2, keepdims=True)
    # JPEG 亮度的分辨率高于色度，先把采样尺度对齐。
    signal = blur(color - gray, 1) / np.maximum(18, 255 - blur(gray, 1))
    signal = blur(signal, 1)
    signal = np.clip(signal, -1, 1)
    # 仅在邻域有明显色差且与恢复的底色相关时引入这条线索。
    radius = 6
    avg = blur(signal, radius)
    variance = np.maximum(0, blur(signal**2, radius) - avg**2)
    peak = variance.max(2)
    y, x = np.nonzero(zone & (peak > 0.0015))
    if not len(y):
        return
    channel = variance[y, x].argmax(1)
    mean = blur(base, radius)
    cross = np.empty_like(base[y, x])
    for i in range(3):
        rows = channel == i
        if rows.any():
            moment = blur(signal[:, :, i, None] * base, radius)
            cross[rows] = moment[y[rows], x[rows]]
    center = avg[y, x, channel]
    cov = cross - mean[y, x] * center[:, None]
    diff = signal[y, x, channel] - center
    predicted = mean[y, x] + cov * (diff / (peak[y, x] + 0.001))[:, None]
    confidence = np.clip((peak[y, x] - 0.0015) * 110, 0, 0.88)
    base[y, x] += (predicted - base[y, x]) * confidence[:, None]


def reconstruct(rgb, strokes, zone, alpha, grow):
    color = rgb.astype(np.float32)
    clean = blur(color, 1)
    # 外侧采样先去掉孤立的 JPEG 噪声。模糊的支持域不能碰到原字形。
    anchors = np.where(zone[:, :, None], color, clean)
    body = ~grow(~strokes, 6) if alpha is not None else np.zeros_like(zone)
    if body.any():
        inside = 255 - (255 - blur(color, 2)) / (1 - alpha)
        inside = np.clip(inside, 0, 255)
        anchors[body] = inside[body]
    guided = directions(anchors, zone & ~body)
    if body.any():
        direct = directions(clean, zone)
        error = abs(guided - direct).max(2)
        # 低反差区不需要反解。对藏在粗笔画下的边界保留色度线索。
        local = blur(direct, 8)
        spread = np.sqrt(np.maximum(0, blur(direct**2, 8) - local**2).max(2))
        # 平坦区域的 JPEG 量化误差可能被高遮盖率放大到十几个色阶。
        # 只有边界插值也支持局部反差时才接纳反解，避免留下竖笔暗影。
        confidence = np.clip((spread - 3) / 7, 0, 1)
        reject = max(6, 2.3 / (1 - alpha))
        strength = blur((np.clip((error - reject) / 17, 0, 1) * confidence)[:, :, None], 2)
        guided = direct + (guided - direct) * strength
    filled = np.where(zone[:, :, None], guided, color)
    for k in (2, 2, 2):
        mean = blur(filled, k)
        filled[zone] = mean[zone]
    if alpha is not None:
        transfer_edges(color, filled, zone)
    # 仅对有明确颜色分界的接缝恢复反差，平坦底色不锐化。
    delta = filled - blur(filled, 4)
    gain = np.clip((abs(delta).max(2) - 2) / 8, 0, 0.65)
    filled[zone] += delta[zone] * gain[zone, None]
    texture(color, zone, filled, grow)
    return np.clip(filled + 0.5, 0, 255).astype(np.uint8)


def clean_edges(original, fixed, strokes):
    """沿原笔画检查高反差边缘，避免亮字去掉却留下可读的暗圈。"""
    if trial_metrics(original, fixed)[0] < 0.34:
        return False
    source = original.astype(np.int16)
    target = fixed.astype(np.int16)
    checked = bad = 0
    for axis in (0, 1):
        outline = np.diff(strokes, axis=axis)
        high = np.abs(np.diff(source, axis=axis)).max(2)
        now = np.abs(np.diff(target, axis=axis)).max(2)
        edge = outline & (high >= 26)
        checked += int(edge.sum())
        bad += int((edge & (now > 13) & (now > 0.19 * high)).sum())
    return checked >= 12 and bad < 0.06 * checked


def restore(rgb, alpha, protect, grow):
    """宽笔画保留可反解的底图。窄笔画和 JPEG 溢色带由边界过渡接续。"""
    lo, _ = extrema(rgb)
    strokes = lo > round(alpha * 168)
    if not 0.035 < strokes.mean() < 0.52:
        return False
    zone = grow(strokes, 5)
    if zone[[0, -1]].any() or zone[:, [0, -1]].any():
        return False
    fixed = reconstruct(rgb, strokes, zone, alpha, grow)
    if not clean_edges(rgb, fixed, strokes):
        return False
    write = zone & ~protect
    rgb[write] = fixed[write]
    return True

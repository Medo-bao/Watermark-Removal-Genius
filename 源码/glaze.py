"""半透明字的双侧采样、透明度一致性检查和颜色反解。只依赖数组运算。"""

import numpy as np
import stencil


def extrema(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    return np.minimum(np.minimum(r, g), b), np.maximum(np.maximum(r, g), b)


def opacity(plane, distances):
    """在白色叠加模型中求不透明度下界。黑色叠加使用反相输入。
    一条窄笔画的两岸都应比中心暗，避免复制自然光照的单向台阶。
    """
    # 端点中较亮的值越小，覆盖率下界越大。先在原位深上选最优端点，最后只除一次。
    best = plane.copy()
    for d in sorted(set(distances)):
        for axis in (0, 1):
            if d < 1 or plane.shape[axis] <= 2 * d:
                continue
            a, b = (plane.T, best.T) if axis else (plane, best)
            s = np.maximum(a[: -2 * d], a[2 * d :])
            slot = b[d:-d]
            np.minimum(slot, s, out=slot)
    return (plane - best).astype(np.float32) / np.maximum(48, 255 - best)


def estimate(values):
    """同一行的实心笔画应出现稳定的透明度峰，背景高光通常不满足这一点。"""
    if values.size < 32:
        return
    hist = np.bincount(np.clip(np.rint(values * 100).astype(int), 0, 100), minlength=101)
    peak = int(np.convolve(hist, np.ones(5), "same")[15:].argmax()) + 15
    if peak < 17 or peak > 89:
        return
    core = abs(values - peak * 0.01) < 0.066
    if core.mean() < 0.32 or (values > peak * 0.01 + 0.105).mean() > 0.20:
        return
    return float(np.median(values[core]))


def compact_rows(bits, offset, width, size):
    """两个方形字可能拆成数个部件。只在角落寻找两团等高、笔画分布均匀的墨迹。"""
    for right in (False, True):
        limit = min(width // 4, round(size * 0.24))
        x = width - limit if right else 0
        part = bits[:, x : x + limit]
        y, u = np.nonzero(part)
        if len(u) < 60:
            continue
        t, b = int(y.min()), int(y.max() + 1)
        l, r = int(u.min()), int(u.max() + 1)
        h = b - t
        if not 0.022 * size < h < 0.074 * size or not 1.65 * h < r - l < 2.3 * h:
            continue
        if (limit - r if right else l) > 1.4 * h:
            continue
        chunks = np.array_split(part[t:b, l:r], 2, axis=1)
        if any(not 0.16 < v.mean() < 0.55 or np.ptp(np.nonzero(v)[0]) < 0.72 * h for v in chunks):
            continue
        yield x + l, t + offset, x + r, b + offset, 2


def background(rgb):
    color = rgb.astype(np.float32)
    y = np.linspace(0, 1, len(rgb), dtype=np.float32)[:, None, None]
    return color, (1 - y) * color[:3].mean(0) + y * color[-3:].mean(0)


def transmission(color, bg):
    """在分段亮度分位数上拟合透射率，减少 JPEG 色度扩散和抗锯齿的影响。"""
    weight = np.array([0.299, 0.587, 0.114], np.float32)
    ink = color @ weight
    base = bg @ weight
    delta = ink - base
    peak = np.percentile(delta, 98)
    if peak < 24:
        return
    bits = delta > peak * 0.63
    if not 0.045 < bits.mean() < 0.44:
        return
    steps = []
    for a, b, m in zip(*(np.array_split(v, 8, axis=1) for v in (ink, base, bits))):
        if m.sum() >= 8:
            steps.append((np.median(b[m]), np.percentile(a[m], 70)))
    if len(steps) < 6:
        return
    x, y = np.array(steps).T
    if np.ptp(x) < 4:
        return
    x -= x.mean()
    slope = float(x @ (y - y.mean()) / (x @ x))
    return slope, np.ptp(y)


def shadow_rows(im, detail, spans, border_rows, grow):
    """仅将同字形、统一偏移的黑白双层角标视为投影，保留孤立白字。"""
    h, w = detail.shape[:2]
    height = round(h * 0.16)
    mask = np.zeros((h, w), bool)
    for i in (0, h - height):
        mask[i : i + height] = detail[i : i + height].min(2) > 245
    for l, t, r, b, n in border_rows(detail, spans(mask)):
        size = b - t
        if n < 5 or min(l, w - r) > size * 1.6 or min(h - b, t) > size * 1.6:
            continue
        pad = max(6, round(size * 0.42))
        box = (max(0, l - pad) / w, max(0, t - pad) / h, min(w, r + pad) / w, min(h, b + pad) / h)
        coords = tuple(round(p * d) for p, d in zip(box, im.size * 2))
        if (coords[2] - coords[0]) * (coords[3] - coords[1]) > 300000:
            continue
        if shadow_mask(np.asarray(im.crop(coords)), grow) is not None:
            yield box


def shadow_mask(rgb, grow):
    color, bg = background(rgb)
    if np.ptp(bg, axis=(0, 1)).max() > 38:
        return
    dist = abs(color - bg).max(2)
    white = color.min(2) > 245
    dark = color.max(2) < 12
    if not 0.05 < white.mean() < 0.36 or not 0.1 * white.sum() < dark.sum() < white.sum():
        return
    if np.median(dist) > 2.5:
        return
    reach = max(2, min(7, len(rgb) // 10))
    y, x = np.where(dark)
    # 投影像素应集中在同一个位移上，不能仅是相邻的黑色图形。
    best = 0
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if dx == dy == 0:
                continue
            best = max(best, white[(y - dy) % len(rgb), (x - dx) % rgb.shape[1]].mean())
    if best < 0.76 or (dark & ~grow(white, reach)).any():
        return
    strokes = grow(dist > 3, 1)
    if (
        strokes[[0, -1]].any()
        or strokes[:, [0, -1]].any()
        or (strokes & ~grow(white, reach + 2)).any()
    ):
        return
    return strokes


def layered_strokes(rgb, sign, size, grow):
    """渐变底上的投影、描边及浅光晕。只接受紧跟原笔画且外围重新回到底色的第二层。"""
    if min(rgb.shape[:2]) < 16 or size < 12:
        return
    color, bg = background(rgb if sign > 0 else 255 - rgb)
    if np.ptp(bg, axis=(0, 1)).max() > 42:
        return
    delta = color - bg
    dist = abs(delta).max(2)
    if np.median(dist) > 3:
        return
    bright = 255 - bg
    a = (delta * bright).sum(2) / np.maximum(1, (bright**2).sum(2))
    residual = abs(delta - bright * a[:, :, None]).max(2)
    white = (a > 0.28) & (residual < 10)
    if not 0.055 < white.mean() < 0.38 or np.percentile(a[white], 94) > 0.91:
        return
    # 字芯必须符合白色叠加公式。正常彩色排版不可凭一条深色边被自动选中。
    pure = white & (residual < 2.8)
    if (
        pure.sum() < 0.28 * white.sum()
        or min(v.mean() for v in np.array_split(pure, 4, axis=1)) < 0.015
    ):
        return
    shadow = delta.max(2) < -5
    halo = (a > 0.025) & (a < 0.24) & (residual < 3)
    rim = grow(white, max(3, min(10, round(size * 0.23))))
    second = shadow | halo
    if (
        (second & rim).sum() < 0.12 * white.sum()
        or (shadow & rim).sum() < 0.05 * white.sum()
        and (halo & rim).sum() < 0.55 * white.sum()
    ):
        return
    if (dist[~rim] > 6).sum() > 0 or (dist > 4).mean() > 0.55:
        return
    mask = grow((dist > 3) & rim, 1)
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return
    return mask


def compressed_tint(rgb, grow):
    """压缩导致色度泄漏时，在平缓背景上核对字行的颜色方向和周围噪声。"""
    if min(rgb.shape[:2]) < 22 or rgb.shape[0] * rgb.shape[1] > 300000:
        return
    color, bg = background(rgb)
    if np.ptp(bg, axis=(0, 1)).max() > 40:
        return
    diff = color - bg
    dist = abs(diff).max(2)
    peak = np.percentile(dist, 98)
    # 仅用于存在明显压缩噪点的区域，无损实色字不走这个分支。
    if peak < 47 or not 1.4 < np.median(dist) < 10:
        return
    core = dist > 0.78 * peak
    if (
        not 0.05 < core.mean() < 0.30
        or min(p.mean() for p in np.array_split(core, 4, axis=1)) < 0.015
    ):
        return
    fg = np.median(color[core], axis=0)
    if np.ptp(fg) < 60 or fg.max() > 233 or fg.min() < 18:
        return
    fit = transmission(color, bg)
    if fit is None or not 0.12 < fit[0] < 0.78:
        return
    v = np.median(diff[core], axis=0)
    if not (v.max() > 28 and v.min() < -16):
        return
    scale = (diff * v).sum(2) / max(1, np.dot(v, v))
    error = abs(diff - scale[:, :, None] * v).max(2)
    if np.percentile(error[core], 90) > 0.25 * peak:
        return
    mark = (scale > 0.125) & (dist > 12)
    if (mark & ~grow(core, 5)).sum() > 0.035 * mark.sum():
        return
    mask = grow(mark, 3)
    if mask[[0, -1]].any() or mask[:, [0, -1]].any() or np.percentile(dist[~mask], 99) > 16:
        return
    return mask


def rows(rgb, spans, border_rows):
    """在多个不透明度切面寻找横排角标，至少三个字形、稳定基线和一致的覆盖颜色。"""
    h, w = rgb.shape[:2]
    step = max(2, min(h, w) // 160)
    # 角标只取上下边缘，额外保留采样半径。两条带之间用空行分开。
    top, bottom = int(0.19 * h), int(0.81 * h)
    margin = 4 * step
    if min(top, h - bottom) < margin:
        return
    strips = np.concatenate((rgb[: top + margin], rgb[bottom - margin :]))
    low, high = extrema(strips)
    for sign, plane in ((1, low), (-1, 255 - high)):
        probe = opacity(plane, [2, step, step * 2, step * 3, step * 4])
        probe[top : top + 2 * margin] = 0
        # 缩小预览时，较低阈值会把相邻汉字粘连，补一个中间切面再参与试修。
        for level in (0.49, 0.33, 0.29, 0.155, 0.115):
            bits = (probe >= level) & (plane > 64) & (plane < 249)
            runs = spans(bits)
            shift = bottom - top - 2 * margin
            for run in runs:
                if run[1] >= top:
                    run[1] += shift
                    run[3] += shift
            lines = border_rows(rgb, runs)
            if level == 0.33:
                lines.extend(compact_rows(bits[:top], 0, w, min(h, w)))
                lines.extend(compact_rows(bits[top + 2 * margin :], bottom, w, min(h, w)))
            for l, t, r, b, n in lines:
                height = b - t
                if height < 9 or height > 0.115 * min(w, h) or (n > 2 and r - l < 2.1 * height):
                    continue
                if min(t, h - b) > 0.15 * h or min(l, w - r) > 0.18 * w:
                    continue
                offset = shift if t >= bottom else 0
                block = probe[t - offset : b - offset, l:r]
                mask = bits[t - offset : b - offset, l:r]
                if not 0.12 < mask.mean() < 0.57:
                    continue
                alpha = estimate(block[mask])
                if alpha is None or alpha - level < 0.025 or (level < 0.15 and alpha > 0.28):
                    continue
                # 峰值不能只来自一处高光，检查各段笔画和前后留白。
                core = (np.abs(block - alpha) < 0.085) & mask
                if min(s.mean() for s in np.array_split(core, 4, axis=1)) < 0.035:
                    continue
                # 首尾可能有未对齐的 @、下行字母或标点。沿同一行续找，遇到空隙停止。
                y0, y1 = max(0, t - height // 4), min(h, b + round(height * 0.46))
                near = (np.abs(probe[max(0, y0 - offset) : y1 - offset] - alpha) < 0.105).sum(
                    0
                ) >= max(2, height // 9)
                for edge in (l, r):
                    dx = -1 if edge == l else 1
                    for j in range(0, round(2.55 * height)):
                        x = edge + j * dx
                        if x < 0 or x >= w or max(l - x, x - r) > 0.35 * height:
                            break
                        if near[x]:
                            l, r = min(l, x), max(r, x + 1)
                pad = max(3, round(height * (0.26 if n == 2 else 0.16)))
                rect = (max(0, l - pad) / w, max(0, y0) / h, min(w, r + pad) / w, min(h, y1) / h)
                yield rect, sign, alpha, height / min(w, h), n


def trial_metrics(before, after):
    """只比较被改动的像素及相邻边界。颜色突变减少且没有制造大量新边才可自动采用。"""
    changed = np.any(before != after, axis=2)
    if changed.sum() < 16:
        return -1.0, 0.0
    a = before.astype(np.int16)
    b = after.astype(np.int16)
    initial = final = added = 0.0
    for axis in (0, 1):
        mask = np.swapaxes(changed, 0, axis)
        edge = mask[:-1] | mask[1:]
        src = np.swapaxes(a, 0, axis)
        dst = np.swapaxes(b, 0, axis)
        original = np.abs(src[1:][edge] - src[:-1][edge]).max(1).astype(float)
        now = np.abs(dst[1:][edge] - dst[:-1][edge]).max(1).astype(float)
        initial += np.maximum(original - 3, 0).sum()
        final += np.maximum(now - 3, 0).sum()
        added += np.maximum(now - original - 12, 0).sum()
    gain = initial - final - 0.5 * added
    return float(gain / max(1, initial)), float(gain)


def incompatible_color(rgb, sign, alpha):
    """在近似纯色底上验证叠加公式的三个通道，避免误删双色排版中的页码和栏目名。"""
    work = rgb if sign > 0 else 255 - rgb
    bg = np.median(np.concatenate((work[:2], work[-2:])).reshape(-1, 3), axis=0)
    delta = work.astype(float) - bg
    flat = (np.max(np.abs(delta), axis=2) < 3).mean()
    if flat < 0.51:
        # 渐变底上实色正文的字芯不跟随底色变化。用上下无字边缘检验这一点，
        # 只在同一色块里判断，避免把复杂插画中偶然重复的像素当作排版文字。
        rim = np.concatenate((work[:2], work[-2:])).astype(np.float32)
        if np.ptp(rim, axis=(0, 1)).max() > 48:
            return False
        base = (rim[:2].mean(0) + rim[-2:].mean(0)) * 0.5
        core = work.min(2) > base.min(1) + 0.73 * alpha * (255 - base.min(1))
        if core.sum() < 32:
            # 字缝与字边也可能产生一个看似可信的反向峰。背景稳定且强反差
            # 几乎都在相反方向时，不能按这一极性填补字缝。
            delta = (work - base).mean(2)
            return (delta < -36).mean() > 0.08 and (delta > 24).mean() < 0.015
        ink = work[core]
        reference = np.broadcast_to(base, work.shape)[core]
        fixed = np.max(abs(ink - np.median(ink, axis=0)), axis=1) < 0.75
        change = np.ptp(np.percentile(reference, [5, 95], axis=0), axis=0).max()
        # 彩色 JPEG 的实色正文可能带有数级色差，直接统计相同 RGB 会失效。
        slope = transmission(*background(work))
        if slope is not None and slope[0] < 0.11 and slope[1] < 1.8:
            return True
        if fixed.mean() > 0.72 and change * (1 - alpha) > 2.4:
            return True
        return False
    ref = (255 - bg) * alpha
    bright = (delta * ref).sum(2) / max(1, np.dot(ref, ref))
    if (bright > 0.72).sum() < 20:
        return True
    observed = np.median(delta[bright > 0.72], axis=0)
    return np.max(abs(observed - ref)) > 6


def candidates(im, detail, spans, border_rows, bridge, grow, available):
    """重叠行按修复后的局部质量竞争。先按位置合并相近阈值，保留两种极性。"""
    h, w = detail.shape[:2]
    groups = []
    for box, sign, alpha, ratio, n in rows(detail, spans, border_rows):
        if not available(box):
            continue
        l, t, r, b = box
        for origin, choices in groups:
            x, y, u, v = origin
            inter = max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y))
            if inter > 0.4 * min((r - l) * (b - t), (u - x) * (v - y)):
                break
        else:
            choices = {}
            groups.append((box, choices))
        key = sign, round(alpha * 12)
        rank = (n, (b - t) * (r - l))
        if key not in choices or rank > choices[key][0]:
            choices[key] = (rank, box, sign, alpha, ratio)
    for _, choices in groups[:16]:
        trials = []
        for (n, _), box, sign, alpha, ratio in choices.values():
            l, t, r, b = (round(p * d) for p, d in zip(box, (w, h, w, h)))
            if min(b - t, r - l) < 6:
                continue
            size = max(6, round(ratio * min(w, h)))
            area = detail[t:b, l:r]
            quiet_mask = quiet_strokes(area, sign, alpha, size, grow)
            # 有损压缩会把字边扩散到整块像素。只在扩大的外圈确实回到底色时增加余量。
            if quiet_mask is None and min(b - t, r - l) >= 16 and size >= 12:
                pad = min(9, max(3, round(size * 0.19)))
                xl, yt, xr, yb = max(0, l - pad), max(0, t - pad), min(w, r + pad), min(h, b + pad)
                wider = detail[yt:yb, xl:xr]
                quiet_mask = quiet_strokes(wider, sign, alpha, size, grow)
                if quiet_mask is not None:
                    area = wider
                    l, t, r, b = xl, yt, xr, yb
                    box = l / w, t / h, r / w, b / h
            x, y = max(0, l - size), max(0, t - size)
            source = detail[y : b + size, x : r + size]
            quiet = quiet_mask is not None
            if incompatible_color(area, sign, alpha):
                quality, gain = -1.0, 0.0
            else:
                repaired = source.copy()
                if quiet:
                    patch = repaired[t - y : b - y, l - x : r - x]
                    restore_quiet(patch, quiet_mask, np.zeros_like(quiet_mask), bridge, grow)
                else:
                    restore(
                        repaired,
                        (l - x, t - y, r - x, b - y),
                        (sign, alpha, size / min(source.shape[:2])),
                        np.zeros(source.shape[:2], bool),
                        bridge,
                        grow,
                    )
                # 同一位置的候选比较净消除量，不能让只抹掉一小片的框靠比例胜出。
                quality, gain = trial_metrics(source, repaired)
            near = max(min(l, w - r), min(t, h - b)) < 1.25 * size
            trusted = quality > 0.035 and (n >= 4 or (quiet and near)) and (alpha > 0.25 or quiet)
            if n == 2:
                trusted = trusted and 0.32 < alpha < 0.8 and near and quiet
            score = quality + 0.12 * quiet + min(n, 10) * 0.008
            trials.append((trusted, score, box, sign, alpha, ratio, n, near, quiet, gain))
        if trials:
            scale = max(1.0, max(v[-1] for v in trials))
            trusted, score, box, sign, alpha, ratio, n, near, quiet, _ = max(
                trials, key=lambda v: (v[0], v[1] + 0.35 * max(0, v[-1]) / scale)
            )
            x, y, r, b = (round(p * d) for p, d in zip(box, im.size * 2))
            size = max(6, round(ratio * min(im.size)))
            if near and im.size != (w, h):
                quiet = (r - x) * (b - y) <= 900000 and quiet_strokes(
                    np.asarray(im.crop((x, y, r, b))), sign, alpha, size, grow
                ) is not None
            yield box, (sign, alpha, ratio), near and quiet, n, score, trusted


def color_strokes(rgb, grow):
    """在缓变背景上测透射率。普通实色标题不会随底图一起变，无法通过这项检查。"""
    h, w = rgb.shape[:2]
    if min(h, w) < 16 or h * w > 900000:
        return
    color = rgb.astype(np.float32)
    ends = np.vstack((color[:3], color[-3:]))
    if np.max(np.ptp(ends, axis=(0, 1))) > 62:
        return
    # 用每列上下未被遮住的底色估计笔画下的原图。要求大多数点符合平滑背景。
    y = ((np.arange(h, dtype=np.float32) - 1) / (h - 3))[:, None, None]
    bg = (1 - y) * color[:3].mean(0) + y * color[-3:].mean(0)
    delta = color - bg
    distance = abs(delta).max(2)
    ink = distance > 7
    if not 0.055 < ink.mean() < 0.40 or np.percentile(distance, 52) > 2.4:
        return
    if ink[:, :3].any() or ink[:, -3:].any():
        return
    core = distance > max(24, 0.84 * np.percentile(distance[ink], 90))
    if core.sum() < 64 or core.sum() < 0.44 * ink.sum():
        return
    # 同一覆盖颜色下 C = (1-a)B+aF。消去截距，联合三个通道拟合底色变化的保留比例。
    observed = color[core]
    base = bg[core]
    x = base - base.mean(0)
    z = observed - observed.mean(0)
    energy = (x * x).sum()
    if energy < len(x) * 7:
        return
    transmission = float((x * z).sum() / energy)
    # 剔除抗锯齿像素之后再拟合一次，抑制边缘覆盖量不同造成的偏差。
    offset = observed - transmission * base
    full = abs(offset - np.median(offset, axis=0)).max(1) < 2.4
    if full.sum() < 0.7 * len(x):
        return
    x = base[full] - base[full].mean(0)
    z = observed[full] - observed[full].mean(0)
    transmission = float((x * z).sum() / max(1, (x * x).sum()))
    if not 0.14 < transmission < 0.79:
        return
    tint = np.median(observed - transmission * base, axis=0) / (1 - transmission)
    if np.ptp(tint) < 55 or tint.min() < -16 or tint.max() > 271:
        return
    vector = tint - bg
    fraction = (delta * vector).sum(2) / np.maximum(1, (vector * vector).sum(2))
    miss = abs(delta - vector * fraction[:, :, None]).max(2)
    solid = abs(fraction - (1 - transmission)) < 0.035
    if solid[core].mean() < 0.80 or np.percentile(miss[ink], 98) > 3.5:
        return
    if min(v.mean() for v in np.array_split(solid, 4, axis=1)) < 0.025:
        return
    selected = grow(ink, 1)
    if selected[[0, -1]].any() or selected[:, [0, -1]].any():
        return
    if np.max(distance[~selected]) > 5 or np.any(fraction[ink] < 0):
        return
    return selected


def color_rows(im, detail, spans, border_rows, grow):
    """只查四角。彩色字在不同通道可能一升一降，利用最显著的分量定位整行。"""
    h, w = detail.shape[:2]
    band = round(0.20 * h)
    step = max(2, min(h, w) // 160)
    bits = np.zeros((h, w), bool)
    for top in (0, h - band):
        strip = detail[top : top + band]
        # 无彩色时不产生候选，避免把笔画间隙和字形连成一片。
        lo, hi = extrema(strip)
        chroma = hi - lo
        bits[top : top + band] = opacity(chroma, [2, step, 2 * step, 3 * step, 4 * step]) > 0.125
    for l, t, r, b, n in border_rows(detail, spans(bits)):
        size = b - t
        if (
            n < 5
            or r - l < 3 * size
            or min(t, h - b) > min(0.1 * h, 2.5 * size)
            or min(l, w - r) > min(0.12 * w, 3.5 * size)
        ):
            continue
        # 独立的点和窄竖笔可能使连通域分组在字行中途截断。沿相同基线延伸，
        # 再在整行上复核透射率，以免只去掉一半。
        columns = np.flatnonzero(bits[t:b].sum(0) >= max(2, size // 6))
        for i in columns[columns < l][::-1]:
            if l - i > 0.5 * size:
                break
            l = int(i)
        for i in columns[columns >= r]:
            if i - r > 0.5 * size:
                break
            r = int(i) + 1
        if r - l > 0.5 * w:
            continue
        pad = max(5, round(0.33 * size))
        box = (max(0, l - pad) / w, max(0, t - pad) / h, min(w, r + pad) / w, min(h, b + pad) / h)
        area = tuple(round(v * d) for v, d in zip(box, im.size * 2))
        if (area[2] - area[0]) * (area[3] - area[1]) > 900000:
            continue
        patch = np.asarray(im.crop(area))
        if color_strokes(patch, grow) is not None:
            yield box, False
        elif compressed_tint(patch, grow) is not None:
            yield box, True


def quiet_strokes(rgb, sign, alpha, size, grow):
    """用字外像素检查底色是否平滑，按原图分辨率找回整条笔画和抗锯齿边缘。"""
    h, w = rgb.shape[:2]
    if h * w > 900000 or min(h, w) < 12 or not 0.16 < alpha < 0.84:
        return
    work = rgb if sign > 0 else 255 - rgb
    plane = work.min(2)
    floor = float(np.percentile(plane, 28))
    contrast = alpha * (255 - floor)
    if contrast < 23:
        return
    ink = plane > floor + contrast * 0.50
    if not 0.075 < ink.mean() < 0.56:
        return
    y, x = np.nonzero(ink)
    height, width = int(np.ptp(y)) + 1, int(np.ptp(x)) + 1
    margin = max(2, min(6, round(size * 0.055)))
    if not 0.68 * size <= height <= 1.48 * size or width < 1.78 * height:
        return
    clearance = min(x.min(), w - 1 - x.max(), y.min(), h - 1 - y.max())
    if clearance <= margin + 1:
        return
    # 测量紧邻字边的噪声，逐圈跟踪 JPEG 振铃。强轮廓和一直延伸到外圈的纹理不扩张。
    for radius in range(margin, min(clearance, margin + 7), 2):
        mask = grow(ink, radius)
        near = grow(mask, max(3, size // 8)) & ~mask
        if near.sum() < 40:
            return
        background = work[near].astype(np.float32)
        if np.ptp(np.percentile(background, [1, 99], axis=0), axis=0).max() > 57:
            return
        noise = 0
        for axis in (0, 1):
            view = np.swapaxes(work, 0, axis)
            rim = np.swapaxes(near, 0, axis)
            adjacent = rim[1:] & rim[:-1]
            if not adjacent.any():
                return
            step = np.abs(view[1:][adjacent].astype(np.int16) - view[:-1][adjacent])
            noise = max(noise, np.percentile(step.max(1), 99))
        if noise <= 6:
            break
        if noise > 27:
            return
    else:
        return
    base = np.median(background, axis=0)
    target = base + (255 - base) * alpha
    # 分段核对整行，拒绝只碰巧匹配到一个高光或实色标题的情形。
    delta = work - target
    limit = max(13, contrast * 0.13)
    matched = ink & (np.abs(delta).max(2) < limit)
    if radius > margin:
        # JPEG 色度抽样会让细笔画带上周围的颜色。只在振铃已消退且亮度仍符合
        # 白色叠加模型时，用亮度误差与有限的色偏共同复核字芯。
        luminance = delta @ np.array([0.299, 0.587, 0.114], np.float32)
        matched |= ink & (abs(luminance) < limit) & (abs(delta).max(2) < 1.75 * limit)
    for part in np.array_split(matched[y.min() : y.max() + 1, x.min() : x.max() + 1], 4, axis=1):
        if part.mean() < 0.07:
            return
    if matched.sum() < ink.sum() * 0.61:
        return
    return mask


def restore_quiet(rgb, mask, protect, bridge, grow):
    """固定所有已知像素，在细窄缺口内接续底色梯度，避免沿字形产生亮边和暗边。"""
    filled = bridge(rgb, mask).astype(np.float32)
    y, x = np.nonzero(mask)
    # 两色交替松弛可消除不同方向插值在笔画交叉点形成的接缝。
    groups = [(y[t], x[t]) for t in ((x + y) % 2 == 0, (x + y) % 2 == 1)]
    for _ in range(48):
        peak = 0.0
        for yy, xx in groups:
            if not len(yy):
                continue
            delta = (
                filled[yy - 1, xx] + filled[yy + 1, xx] + filled[yy, xx - 1] + filled[yy, xx + 1]
            ) * 0.25 - filled[yy, xx]
            peak = max(peak, float(np.max(np.abs(delta))))
            filled[yy, xx] += delta * 1.55
        if peak < 0.025:
            break
    # 从文字外借用小幅纹理。任何来自原笔画及其邻域的像素都不得成为纹理源。
    safe = ~grow(mask, 3)
    source = rgb.astype(np.float32)
    detail = source.copy()
    for step in (1, 2):
        for axis in (0, 1):
            detail = (
                np.roll(detail, step, axis) + 2 * detail + np.roll(detail, -step, axis)
            ) * 0.25
    residual = np.clip((source - detail) * 1.12, -3.5, 3.5)
    safe[:3] = safe[-3:] = False
    safe[:, :3] = safe[:, -3:] = False
    remaining = mask.copy()
    # 优先整段平移，局部缺少干净样本时再向两侧寻找。
    for step in (4, -4, 5, -5, 3, -3, 6, -6, 2, -2, 1, -1):
        if not remaining.any():
            break
        offset = (round(step * len(mask) / 11), 0 if abs(step) >= 3 else step * mask.shape[1] // 4)
        take = remaining & np.roll(safe, offset, axis=(0, 1))
        filled[take] += np.roll(residual, offset, axis=(0, 1))[take]
        remaining[take] = False
    edit = mask & ~protect & (np.abs(filled - source).max(2) > 2)
    rgb[edit] = np.clip(filled[edit] + 0.5, 0, 255)


def restore(rgb, bounds, data, protect, bridge, grow):
    """用干净的邻域估算背景，笔画中心逆混色，抗锯齿边缘按局部颜色方向估计覆盖量。"""
    sign, alpha, ratio = data
    h, w = rgb.shape[:2]
    size = max(6, round(ratio * min(w, h)))
    l, t, r, b = bounds
    area = rgb[t:b, l:r]
    quiet = quiet_strokes(area, sign, alpha, size, grow)
    if quiet is None and area.shape[0] * area.shape[1] <= 300000:
        quiet = layered_strokes(area, sign, size, grow)
    if quiet is not None:
        restore_quiet(area, quiet, protect[t:b, l:r], bridge, grow)
        return
    pad = min(65, size)
    x, y = max(0, l - pad), max(0, t - pad)
    patch = rgb[y : b + pad, x : r + pad]
    work = patch.copy() if sign == 1 else 255 - patch
    plane = work.min(2)
    strength = opacity(plane, [2, size // 6, size // 3, size // 2, round(size * 0.72)])
    inside = np.zeros(plane.shape, bool)
    inside[t - y : b - y, l - x : r - x] = True
    core = inside & (strength > 0.48 * alpha) & (strength < alpha + 0.205)
    core &= (plane > alpha * 215) & (plane < 250)
    if not core.any():
        return
    ring = grow(core, max(2, min(5, size // 13)))
    bg = bridge(work, ring).astype(np.float32)
    color = work.astype(np.float32)
    vec = 255 - bg
    observed = ((color - bg) * vec).sum(2) / np.maximum(1500, (vec * vec).sum(2))
    valid = core & (np.abs(observed - alpha) < 0.105)
    if valid.sum() > 32:
        # 只用笔画内部求主峰，抗锯齿不能把反算透明度整体拉低。
        values = observed[valid]
        counts, edges = np.histogram(values, bins=50, range=(alpha - 0.105, alpha + 0.105))
        mode = edges[1:][np.convolve(counts, np.ones(3), "same").argmax()]
        close = values[np.abs(values - mode) < 0.014]
        if close.size:
            alpha = float(np.median(close))
    # 彩色纹理上局部插值可能跨过物体轮廓。用四个方向的路径代价联合选择覆盖率。
    backdrop = inside & ~ring
    if inside.sum() <= 150000 and (
        not backdrop.any() or np.std(color[backdrop], axis=0).max() > 15
    ):
        region = (slice(t - y, b - y), slice(l - x, r - x))
        fixed = unmix(color[region], strength[region], alpha, core[region], size=size, grow=grow)
        if sign < 0:
            fixed = 255 - fixed
        edit = ~protect[t:b, l:r]
        patch[region][edit] = fixed[edit]
        return
    # 背景的色差若与向白色靠近的方向冲突，保留原始像素。
    error = np.abs((color - bg) - vec * observed[:, :, None]).mean(2)
    selected = inside & grow(core, max(1, min(3, size // 14))) & ~protect[y : b + pad, x : r + pad]
    selected &= (observed > 0.014) & (observed < alpha + 0.23) & (error < 29)
    # 纹理越复杂，越多保留半透明笔画下能反解出来的细节。
    amount = np.clip(observed, 0, alpha)
    solid = valid & (observed > alpha - 0.065)
    amount[solid] = alpha
    result = 255 - (255 - color) / np.maximum(0.075, 1 - amount[:, :, None])
    blend = np.clip(1 - error / 45, 0.36, 1) * np.where(solid, 0.94, 0.36)
    fixed = bg + (result - bg) * blend[:, :, None]
    if sign < 0:
        fixed = 255 - fixed
    patch[selected] = np.clip(fixed[selected] + 0.5, 0, 255)


def paired_edges(color, alpha):
    # 在过渡附近辨认笔画朝外的边界。内侧缺少同色背景时，利用两边相向的边缘确认笔画。
    support = np.zeros(color.shape[:2], np.float32)
    contrast = np.clip((255 - color.min(2)) * alpha / 38, 0, 1)
    for axis in (0, 1):
        pair = []
        for direction in (1, -1):
            conf = np.zeros_like(support)
            for k in (1, 2, 3):
                shift = np.roll(color, direction * k, axis)
                base = (255 - shift) * alpha
                residual = abs(color - shift - base).mean(2)
                hit = np.exp(-residual / 3.5) * np.clip((base.max(2) - 12) / 23, 0, 1)
                conf = np.maximum(conf, hit)
            plane = np.swapaxes(conf, 0, axis)
            if direction > 0:
                plane[:3] = 0
            else:
                plane[-3:] = 0
            best = plane.copy()
            barrier = np.swapaxes(contrast, 0, axis)
            for k in range(1, min(18, len(plane))):
                if direction > 0:
                    np.maximum(best[k:], plane[:-k] * (1 - 0.025 * k) * barrier[k:], out=best[k:])
                else:
                    np.maximum(best[:-k], plane[k:] * (1 - 0.025 * k) * barrier[:-k], out=best[:-k])
            pair.append(np.swapaxes(best, 0, axis))
        support = np.maximum(support, np.sqrt(pair[0] * pair[1]))
    return np.maximum(support - 0.21, 0)


def edge_field(color, alpha):
    """把笔画内外两端的混色比转为相对覆盖量，多方向积分，避免只用亮度误认深浅相邻的装饰线。"""
    result = np.zeros(color.shape[:2], np.float32)
    for axis in (0, 1):
        plane = 255 - np.swapaxes(color, 0, axis)
        div = np.swapaxes(result, 0, axis)
        for k in (2, 3):
            a, b = plane[:-k], plane[k:]
            base = np.maximum(a, b)
            contrast = base.max(2) * alpha
            step = ((b - a) * base).sum(2) / np.maximum(1, (base * base).sum(2))
            err = abs(b - a - base * step[:, :, None]).mean(2)
            conf = np.exp(-err / 3.0) * np.clip((contrast - 7) / 15, 0, 1)
            d = step / alpha
            q = (
                np.clip(d, -1, 1)
                * conf
                * np.clip((1.24 - abs(d)) / 0.2, 0, 1)
                * np.clip((abs(d) - 0.08) * 2.5, 0, 1)
            )
            div[:-k] += q
            div[k:] -= q
    field = np.zeros_like(result)
    for _ in range(24):
        tmp = result.copy()
        for k in (2, 3):
            tmp[k:] += field[:-k]
            tmp[:-k] += field[k:]
            tmp[:, k:] += field[:, :-k]
            tmp[:, :-k] += field[:, k:]
        field = tmp / 8.12
    return field


def rgb_distance(a, b):
    diff = np.abs(a[..., 0] - b[..., 0])
    diff += np.abs(a[..., 1] - b[..., 1])
    diff += np.abs(a[..., 2] - b[..., 2])
    return diff / 3


def line_samples(color, known, yy, xx):
    """沿水平、垂直方向取缺口两边最近的已知颜色和相邻样本。按行分批控制索引内存。"""
    for axis in (0, 1):
        rows, plane = (np.swapaxes(a, 1, axis) for a in (known, color))
        y, x = (xx, yy) if axis == 0 else (yy, xx)
        n = rows.shape[1]
        step = max(1, 1_000_000 // n)
        order = np.argsort(y) if len(rows) > step else None
        sorted_y = y[order] if order is not None else None
        left = np.empty(len(y), np.int32)
        right = np.empty_like(left)
        pos = np.arange(n, dtype=np.int32)
        for start in range(0, len(rows), step):
            take = (
                slice(None)
                if order is None
                else order[
                    np.searchsorted(sorted_y, start) : np.searchsorted(sorted_y, start + step)
                ]
            )
            row, col = y[take] - start, x[take]
            if not len(row):
                continue
            block = rows[start : start + step]
            idx = np.where(block, pos, -1)
            np.maximum.accumulate(idx, axis=1, out=idx)
            left[take] = idx[row, col]
            idx = np.where(block, pos, n)[:, ::-1]
            np.minimum.accumulate(idx, axis=1, out=idx)
            right[take] = idx[row, n - 1 - col]
        valid = (left > 0) & (right < n - 1)
        left, right = left.clip(0, n - 1), right.clip(0, n - 1)
        prev, nxt = (left - 1).clip(0, n - 1), (right + 1).clip(0, n - 1)
        valid &= rows[y, prev] & rows[y, nxt]
        a, b, p, q = (plane[y, k].astype(np.float32, copy=False) for k in (left, right, prev, nxt))
        span = np.maximum(1, right - left)
        fraction = ((x - left) / span).astype(np.float32)[:, None]
        yield a, b, p, q, span, fraction, valid


def refine_coverage(color, cover, alpha, size, grow):
    """用可观测的混色边缘约束改动；能从笔画两端测到底色时连续估计抗锯齿。"""
    h, w = cover.shape
    positive = np.zeros((h, w), np.float32)
    negative = np.zeros_like(positive)
    for axis in (0, 1):
        plane = np.swapaxes(color, 0, axis)
        pos, neg = (np.swapaxes(a, 0, axis) for a in (positive, negative))
        for step in (1, 2, 3, 5, 7):
            a, b = plane[:-step], plane[step:]
            for ink, bg, inside, outside in (
                (a, b, pos[:-step], neg[step:]),
                (b, a, pos[step:], neg[:-step]),
            ):
                delta = (255 - bg) * alpha
                magnitude = delta.max(2)
                err = abs(ink - bg - delta).max(2)
                vote = np.exp(-((err / 3.0) ** 2)) * np.clip((magnitude - 7) / 12, 0, 1)
                inside += vote
                outside += vote
    anchor = (positive > 0.9) & (positive > 2 * negative)
    if anchor.sum() < 12:
        return cover
    radius = max(5, min(14, round(size * 0.11)))
    supported = grow(anchor, radius)
    # 同一次匹配同时给出字内和字外样本。仅沿原图颜色连续的方向传播，
    # 避免没有笔画证据的真实高光被当成字，也可补回宽笔画中间的同色部分。
    ink = np.clip((positive - 1.2 * negative) / 2.5, 0, 1)
    bg_conf = np.clip((negative - 1.2 * positive) / 2.5, 0, 1)
    bg_conf[~supported] = 1
    wx = 0.94 * np.exp(-abs(color[:, 1:] - color[:, :-1]).max(2) / 8)
    wy = 0.94 * np.exp(-abs(color[1:] - color[:-1]).max(2) / 8)
    for field in (ink, bg_conf):
        for _ in range(radius):
            prev = field.copy()
            np.maximum(field[:, 1:], prev[:, :-1] * wx, out=field[:, 1:])
            np.maximum(field[:, :-1], prev[:, 1:] * wx, out=field[:, :-1])
            np.maximum(field[1:], prev[:-1] * wy, out=field[1:])
            np.maximum(field[:-1], prev[1:] * wy, out=field[:-1])
    cover = np.where(supported, cover, 0)
    clear = (bg_conf > 0.47) & (bg_conf > 2.4 * ink)
    solid = (ink > 0.47) & (ink > 2.4 * bg_conf) & supported & (color.min(2) >= alpha * 255 - 1)
    cover[clear] = 0
    cover[solid] = alpha
    unknown = grow((cover > alpha * 0.04) | anchor, 2) & supported
    yy, xx = np.where(unknown)
    if not len(yy):
        return cover
    observed = color[yy, xx]
    best = np.full(len(yy), 4.2, np.float32)
    fitted = cover[yy, xx].copy()
    for a, b, prev, nxt, span, fraction, valid in line_samples(color, ~unknown, yy, xx):
        valid &= span <= 2 * radius + 11
        slope = (b - a) / span[:, None]
        bg = a + (b - a) * fraction
        bend = np.maximum(abs(a - prev - slope), abs(nxt - b - slope)).max(1)
        vec = 255 - bg
        frac = ((observed - bg) * vec).sum(1) / np.maximum(1, (vec * vec).sum(1))
        miss = abs(observed - bg - vec * frac[:, None]).max(1)
        cost = miss + 0.85 * bend + 0.08 * abs(b - a).max(1)
        valid &= (vec.max(1) * alpha > 7) & (frac > -0.05) & (frac < alpha + 0.07) & (cost < best)
        valid &= ~(clear[yy, xx] & (frac > alpha * 0.2) | solid[yy, xx] & (frac < alpha * 0.8))
        # 原色已与两端实测底色一致时直接保留，避免把邻近的原画轮廓一并抹平。
        estimate = np.clip(frac, 0, alpha)
        estimate[abs(frac - alpha) * vec.max(1) <= 1.6] = alpha
        estimate[abs(observed - bg).max(1) <= 2.2] = 0
        fitted[valid] = estimate[valid]
        best[valid] = cost[valid]
    cover[yy, xx] = fitted
    return cover


def unmix(color, strength, alpha, core, *, size, grow, diagonal=False):
    """半全局优化。每个像素在原色、半覆盖和完全覆盖中选择。
    相邻节点若反解后色差很小，支持同一背景。真实边界用截断代价允许跳变。
    """
    h, w = color.shape[:2]
    levels = np.array([0, 0.10, 0.23, 0.36, 0.49, 0.61, 0.72, 0.81, 0.89, 0.95, 1], np.float32)
    amount = levels * alpha
    variants = 255 - (255 - color[:, :, None, :]) / (1 - amount[:, None])
    underflow = np.maximum(-variants.min(3), 0)
    variants = variants.clip(0, 255)
    # 以色彩方向与透明度一致的笔画为种子。边界有其他物体时单侧也可提供证据。
    fit = np.zeros((h, w), np.float32)
    tolerance = (9 if alpha < 0.27 else 11) if diagonal else 14
    # 重叠切片直接对齐，不再为每个方向和跨距滚动并重算整张图。
    overlay = alpha * 255 + (1 - alpha) * color
    reach = min(15, max(5, h // 5))
    for axis in (0, 1):
        current, covered = (np.swapaxes(a, 0, axis) for a in (color, overlay))
        left = np.full(current.shape[:2], 255, np.float32)
        right = left.copy()
        for k in range(1, min(reach, len(current))):
            np.minimum(left[k:], rgb_distance(current[k:], covered[:-k]), out=left[k:])
            np.minimum(right[:-k], rgb_distance(current[:-k], covered[k:]), out=right[:-k])
        fit = np.maximum(fit, np.swapaxes(np.exp(-(left + right) / tolerance), 0, axis))
    prior = (8 * (levels > 0) + levels + 3 * ((levels > 0) & (levels < 1)))[None, None, :]
    prior = prior + np.minimum(underflow * 3, 90)
    contrast = 255 - color.min(2)
    if diagonal:
        # 弱叠色在接近白色的底图上信息不足。按可观测色差降低支持度。
        contrast *= alpha
        evidence = fit * np.clip(contrast / (24 if alpha < 0.27 else 31), 0, 1) * 56
        if alpha >= 0.27:
            evidence += paired_edges(color, alpha) * 54
        confidence = 29 * np.clip(contrast / 40, 0, 1)
        width = min(0.072, alpha * 0.18)
    else:
        evidence = fit * np.clip(contrast / 32, 0, 1) * 56
        confidence = 48
        width = 0.072
    prior += np.square(levels - 1) * evidence[:, :, None]
    seed = core * np.clip(1 - abs(strength - alpha) / width, 0, 1) * confidence
    prior += (1 - levels) * seed[:, :, None]
    if diagonal:
        # 边界内外的相对覆盖量参与打分，防止把实物的深色边缘选成笔画。
        field = edge_field(color, alpha)
        preference = np.clip((field - 0.058) * 100, -15, 25)
        prior += (1 - levels) * preference[:, :, None]

    # 在原本连续的颜色上切换覆盖率会凭空制造断边。把这种代价单列出来，
    # 不让背景线条的截断代价同时放过新造的断边。
    def transition(diff, original, weight):
        penalty = np.minimum(diff * weight, 18)
        if diagonal:
            excess = np.maximum(diff - original - 3, 0)
            penalty += np.minimum(excess * 0.4, 64)
        return penalty

    costs = prior.copy()
    jumps = abs(levels[:, None] - levels) * 12
    for axis in (0, 1):
        v, p, acc = (np.swapaxes(arr, 0, axis) for arr in (variants, prior, costs))
        steps = np.abs(np.diff(v[:, :, 0, :], axis=0)).mean(-1) if diagonal else None
        for sign in (-1, 1):
            at = 0 if sign > 0 else len(p) - 1
            previous = p[at].copy()
            previous[:, 1:] += 6
            for j in range(at + sign, len(p) if sign > 0 else -1, sign):
                # 不展开额外的三通道维度，分量累加后直接进入路径代价。
                prev = v[j - sign, :, :, None, :]
                curr = v[j, :, None, :, :]
                diff = rgb_distance(prev, curr)
                base = steps[min(j, j - sign), :, None, None] if diagonal else None
                step = (previous[:, :, None] + transition(diff, base, 0.55) + jumps).min(axis=1)
                step -= step.min(axis=1, keepdims=True)
                acc[j] += step * 0.62
                previous = p[j] + step
    k = costs.argmin(2)
    # 四轮交错优化，每轮只更新一个棋盘颜色。预取该组固定项和邻居下标，
    # 降低大图上反复展开整块 RGB 候选所需的时间和内存。
    parity = (np.arange(h)[:, None] + np.arange(w)) % 2
    groups = []
    for side in (0, 1):
        yy, xx = np.nonzero(parity == side)
        data = variants[yy, xx]
        adjacent = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = (yy + dy) % h, (xx + dx) % w
            change = rgb_distance(color[yy, xx], color[ny, nx])[:, None] if diagonal else None
            adjacent.append((ny, nx, change))
        groups.append((yy, xx, data, costs[yy, xx] * 0.34 + prior[yy, xx] * 0.37, adjacent))
    for iteration in range(4):
        yy, xx, data, init, adjacent = groups[iteration % 2]
        local = init.copy()
        for ny, nx, change in adjacent:
            other = k[ny, nx]
            diff = rgb_distance(data, variants[ny, nx, other][:, None, :])
            local += transition(diff, change, 0.52) + abs(levels - levels[other, None]) * 11
        proposed = local.argmin(1)
        previous = k[yy, xx]
        k[yy, xx] = np.where((previous > 0) | (proposed >= 6), proposed, previous)
    best = np.take_along_axis(variants, k[:, :, None, None], axis=2)[:, :, 0, :]
    # 抗锯齿覆盖量是连续的。只在量化级之间微调，保持两端和原有背景不变。
    padded = np.pad(best, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighbors = np.stack([padded[1:-1, :-2], padded[1:-1, 2:], padded[:-2, 1:-1], padded[2:, 1:-1]])
    weights = 1 / (1 + (np.abs(neighbors - best).mean(-1) / 22) ** 2)
    target = (neighbors * weights[:, :, :, None]).sum(0) / weights.sum(0)[:, :, None]
    v = 255 - target
    fine = ((color - target) * v).sum(2) / np.maximum((v * v).sum(2), 1)
    correction = np.clip(fine - amount[k], -0.075 * alpha, 0.075 * alpha)
    opacity_map = np.where((k > 0) & (k < len(levels) - 1), amount[k] + correction, amount[k])
    # 在已有的笔画轮廓上连续求解亚像素覆盖率，处理缩放和旋转留下的锯齿。
    mix = amount[k]
    rim = np.pad(mix, 1, mode="edge")
    close = np.stack([rim[1:-1, :-2], rim[1:-1, 2:], rim[:-2, 1:-1], rim[2:, 1:-1]])
    boundary = np.abs(close - mix).max(0) > alpha * 0.33
    residual = np.abs(color - (target + (255 - target) * fine[:, :, None])).mean(2)
    valid = boundary & (residual < 4.5) & (abs(fine - mix) < alpha * 0.37)
    opacity_map[valid] = np.clip(fine[valid], 0, alpha)
    opacity_map = refine_coverage(color, opacity_map, alpha, size, grow)
    return np.clip(255.5 - (255 - color) / (1 - opacity_map[:, :, None]), 0, 255).astype(np.uint8)


def samples(rgb, *, with_ink=False, limit=0.82):
    """仅采集颜色向同一端移动的边缘。短跨距保留细笔，长跨距跨过 JPEG 造成的模糊带。"""
    green = rgb[:, :, 1].astype(np.int16)
    stack = []
    for ax in (0, 1):
        plane = np.swapaxes(rgb, 0, ax)
        g = np.swapaxes(green, 0, ax)
        for d in (2, 3, 5):
            y, x = np.where(abs(g[:-d] - g[d:]) > 18)
            bright = g[:-d][y, x] > g[d:][y, x]
            color = plane[y + (~bright) * d, x].astype(np.float32)
            base = plane[y + bright * d, x].astype(np.float32)
            vec = 255 - base
            frac = ((color - base) * vec).sum(1) / (vec * vec).sum(1)
            err = np.abs(color - base - vec * frac[:, None]).max(1)
            ok = (err < 3) & (frac > 0.12) & (frac < limit)
            xx, yy = (y[ok] + d * 0.5, x[ok]) if ax else (x[ok], y[ok] + d * 0.5)
            columns = (xx, yy, frac[ok], color[ok]) if with_ink else (xx, yy, frac[ok])
            stack.append(np.column_stack(columns))
    return np.concatenate(stack).T


def measured_corners(rgb):
    """纹理会切碎连通字形，改用多个笔画边缘共同支持的混色比例定位横排字。"""
    h, w = rgb.shape[:2]
    unit = min(h, w)
    labels, corners = [], []
    if unit < 160:
        return labels, corners
    cw, ch = round(w * 0.43), round(h * 0.19)
    for y0 in (0, h - ch):
        for x0 in (0, w - cw):
            tile = rgb[y0 : y0 + ch, x0 : x0 + cw]
            if np.ptp(tile[:, :, 1]) < 35:
                continue
            for sign in (1, -1):
                # 两类检测只在透明度范围和证据门槛上不同，共用角落采样。
                data = samples(tile if sign == 1 else 255 - tile, with_ink=True, limit=0.93)
                if data.shape[1] < 150:
                    continue
                for accounts, result in ((True, labels), (False, corners)):
                    chosen = data if accounts else data[:, data[2] < 0.82]
                    if chosen.shape[1] < 150:
                        continue
                    match = measured_row(tile, chosen, unit, x0, y0, w, h, accounts)
                    if match:
                        box, alpha, height, score = match
                        result.append((box, sign * alpha, height, score))
    return labels, corners


def measured_row(tile, data, unit, x0, y0, w, h, accounts):
    ch, cw = tile.shape[:2]
    sx, sy, rates, *ink = data
    hist = np.bincount(np.rint(rates * 200).astype(int), minlength=201)
    counts = np.convolve(hist, np.ones(3), "same")
    base = (np.convolve(hist, np.ones(21), "same") - counts) / 6
    score = (counts - base) / np.sqrt(base + 1)
    start, stop = (105, 177) if accounts else (40, 152)
    peak = int(np.argmax(score[start:stop])) + start
    if score[peak] < 7 or counts[peak] - base[peak] < max(85, unit * 0.11):
        return
    near = abs(rates - peak / 200) <= 0.014
    alpha = float(np.median(rates[near]))
    x, y = sx[near].astype(int), sy[near].astype(int)
    profile = np.convolve(np.bincount(y, minlength=ch), np.ones(5), "same")
    dense = np.flatnonzero(profile > max(9, profile.max() * 0.16))
    if not len(dense):
        return
    bands = np.split(dense, np.flatnonzero(np.diff(dense) > 4) + 1)
    band = max(bands, key=lambda p: profile[p].sum())
    t, b = int(band[0]), int(band[-1]) + 1
    height = b - t
    in_row = (y >= t) & (y < b)
    if not 9 <= height <= unit * 0.105 or in_row.mean() < 0.54:
        return
    columns = np.bincount(x[in_row], minlength=cw)
    dense = np.flatnonzero(np.convolve(columns, np.ones(5), "same") >= max(6, 0.24 * height))
    if not len(dense):
        return
    groups = np.split(dense, np.flatnonzero(np.diff(dense) > 1.8 * height) + 1)
    group = max(groups, key=lambda p: columns[p].sum())
    l, r = int(group[0]), int(group[-1]) + 1
    use = in_row & (x >= l) & (x < r)
    if not (
        2.6 * height < r - l < 0.42 * w
        and use.sum() >= max(130, 3.8 * height)
        and use.mean() > 0.48
        and min(x0 + l, w - x0 - r) < 0.14 * w
    ):
        return
    coverage = np.histogram(x[use], bins=5, range=(l, r))[0].min() / use.sum()
    if coverage < (0.012 if accounts else 0.029):
        return
    # 实色排版的字芯不会随底图改变；窄条纹的边缘则几乎全部朝一个方向。
    colors = np.asarray(ink)[:, near][:, use]
    if np.ptp(np.percentile(colors, [10, 90], axis=1), axis=0).max() < (5 if accounts else 9):
        return
    green = tile[:, :, 1].astype(np.int16)
    ix, iy = np.clip(x[use], 2, cw - 3), np.clip(y[use], 2, ch - 3)
    gx = (green[iy, ix + 2] - green[iy, ix - 2]).astype(float)
    gy = (green[iy + 2, ix] - green[iy - 2, ix]).astype(float)
    if np.hypot((gx * gx - gy * gy).sum(), 2 * (gx * gy).sum()) > 0.76 * (gx * gx + gy * gy).sum():
        return
    pad = max(3, round(0.3 * height))
    box = (
        max(0, x0 + l - pad) / w,
        max(0, y0 + t - pad) / h,
        min(w, x0 + r + pad) / w,
        min(h, y0 + b + pad) / h,
    )
    return box, alpha, height / unit, float(score[peak])


def projected_extent(values, radius, window, max_center, fraction):
    """在投影上取连续的高密度区，忽略零散跳变，允许汉字笔画之间有空隙。"""
    pos = np.rint(values).astype(int) + radius
    hist = np.bincount(pos, minlength=radius * 2 + 1)
    smooth = np.convolve(hist, np.ones(window * 2 + 1), "same")
    dense = smooth >= max(len(values) * fraction, smooth.max() * 0.085)
    pos = np.flatnonzero(dense)
    if not len(pos):
        return
    spans = np.split(pos, np.flatnonzero(np.diff(pos) > window * 2) + 1)
    best = max(spans, key=lambda v: hist[v].sum())
    lo, hi = best[0] - radius, best[-1] - radius
    if abs(lo + hi) > max_center * 2:
        return
    use = values[(values >= lo) & (values <= hi)]
    if len(use) < 0.52 * len(values):
        return
    return np.percentile(use, [1, 99])


def read_band(rgb, unit):
    h, w = rgb.shape[:2]
    x, y, a = samples(rgb)
    hist = np.bincount(np.rint(a * 200).astype(int), minlength=201)
    counts = np.convolve(hist, np.ones(3), "same")
    # 邻近透明度区间提供噪声底线，压缩造成主峰变宽时仍需显著高于底线。
    baseline = (np.convolve(hist, np.ones(31), "same") - counts) * 3 / 28
    score = (counts - baseline) / np.sqrt(baseline + 1)
    score[:37] = 0
    score[147:] = 0
    peak = score.argmax()
    weak = score[peak] < 8
    if score[peak] < 5 or counts[peak] - baseline[peak] < max(95, unit * 0.17):
        return
    subset = np.abs(a - peak / 200) < 0.014
    alpha = float(np.median(a[subset]))
    ix, iy = x[subset].astype(int), y[subset].astype(int)
    # 栅栏、条纹也可能产生尖锐的透明度峰。笔画通常同时包含多个方向的边缘。
    if min(h, w) < 5:
        return
    p = rgb[:, :, 1].astype(np.float32)
    i, j = np.clip(ix, 2, w - 3), np.clip(iy, 2, h - 3)
    gx = p[j, i + 2] - p[j, i - 2]
    gy = p[j + 2, i] - p[j - 2, i]
    directional = np.hypot((gx * gx - gy * gy).sum(), 2 * (gx * gy).sum())
    if directional > 0.72 * max(1, (gx * gx + gy * gy).sum()):
        return
    white = rgb.min(2) > 247
    opaque = np.zeros(len(ix), bool)
    for d in range(-3, 4):
        opaque |= white[iy, np.clip(ix + d, 0, w - 1)] | white[np.clip(iy + d, 0, h - 1), ix]
    if opaque.mean() > 0.32:
        return
    samples_x, samples_y = x, y
    x, y = x[subset] - w * 0.5, y[subset] - h * 0.5
    # 压缩可能让透明度峰变宽。弱峰须通过更严格的方向、覆盖和行外检查。
    if not weak:
        found = fit_band(x, y, w + h, unit, alpha, score[peak], False)
        if found is not None:
            return found
    dx, dy = np.median(x), np.median(y)
    if not weak and max(abs(dx), abs(dy)) < unit * 0.055:
        return
    shifted = fit_band(x - dx, y - dy, w + h, unit, alpha, score[peak], True)
    if shifted is None and score[peak] >= 10 and max(abs(dx), abs(dy)) > 0.08 * unit:
        # 偏心文字经过高光时，一段笔画可能缺少采样点。保持主峰不变，
        # 仅扩展定位用的容差，重新核验方向、整行覆盖和外侧干扰。
        support = np.abs(a - alpha) < 0.028
        xx, yy = samples_x[support] - w * 0.5, samples_y[support] - h * 0.5
        dx, dy = np.median(xx), np.median(yy)
        shifted = fit_band(xx - dx, yy - dy, w + h, unit, alpha, score[peak], True)
    if shifted:
        poly, opacity_value, height, quality = shifted
        return tuple((u + dx, v + dy) for u, v in poly), opacity_value, height, quality


def fit_band(x, y, radius, unit, alpha, quality, strict):
    # 选取跨越左右两半的平行笔画。仅拟合最突出的两条直线可能落在同一个汉字内。
    k = max(2, round(unit * 0.004))
    kernel = np.ones(k * 2 + 1)
    votes = []
    for angle in range(-68, 69):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        u, v = c * x + s * y, c * y - s * x
        bins = np.rint(v).astype(int) + radius
        left = np.bincount(bins[u < 0], minlength=2 * radius + 1)
        right = np.bincount(bins[u >= 0], minlength=2 * radius + 1)
        a0 = np.convolve(left, kernel, "same")
        b0 = np.convolve(right, kernel, "same")
        # 额外奖励穿过中心的密集笔画，减少个别字形的斜边对角度的干扰。
        central = 1 + np.count_nonzero(np.abs(v) < 0.053 * unit)
        votes.append((float(np.dot(a0, b0)) * central**2, angle, c, s))
    strength, angle, c, s = max(votes)
    if abs(angle) < 15 or strength < (2.7 if strict else 1.24) * votes[68][0]:
        return
    u, v = c * x + s * y, c * y - s * x
    band = projected_extent(v, radius, max(4, round(0.015 * unit)), unit * 0.11, 0.081)
    if band is None:
        return
    t, b = band
    if not 0.046 * unit < b - t < 0.21 * unit:
        return
    inside = (v >= t - k) & (v <= b + k)
    row = projected_extent(u[inside], radius, max(8, round(0.04 * unit)), unit * 0.16, 0.03)
    if row is None:
        return
    l, r = row
    selection = inside & (u >= l - k) & (u <= r + k)
    if not 2.62 * (b - t) < r - l < unit * 1.05 or selection.mean() < 0.48:
        return
    if np.histogram(u[selection], bins=6, range=(l, r))[0].min() < 0.029 * selection.sum():
        # 同一条边在深色背景上可能多次命中，在浅色底上却只命中一次。
        # 仅对集中且方向明确的字行，再按去重后的空间覆盖判断是否存在断档。
        if selection.mean() < 0.72 or strength < 3 * votes[68][0]:
            return
        cells = np.unique(np.rint(np.column_stack((u[selection], v[selection])) / k), axis=0)
        if len(cells) < 90 or np.histogram(cells[:, 0], bins=6)[0].min() < 0.055 * len(cells):
            return
    # 检查行外是否同样密集，避免把照片里的自然色带当成文字。
    away = (u >= l) & (u <= r) & ~inside & (v >= t - (b - t) * 0.5) & (v <= b + (b - t) * 0.5)
    if away.sum() > 0.29 * selection.sum():
        return
    gap = max(4, round(unit * 0.006))
    poly = tuple(
        (c * m - s * n, s * m + c * n)
        for m, n in ((l - gap, t - gap), (r + gap, t - gap), (r + gap, b + gap), (l - gap, b + gap))
    )
    return poly, alpha, (b - t) / unit, quality


def slant(rgb, exclude=()):
    """在图像中心单独累积证据，角标和署名不得干扰中央斜字的覆盖率。"""
    h, w = rgb.shape[:2]
    unit = min(h, w)
    if unit < 180:
        return
    rx, ry = min(w // 2, round(0.48 * unit)), min(h // 2, round(0.32 * unit))
    x, y = w // 2 - rx, h // 2 - ry
    center = rgb[y : y + 2 * ry, x : x + 2 * rx].copy()
    for l, t, r, b in exclude:
        i, j = max(0, round(l * w) - x), max(0, round(t * h) - y)
        p, q = min(2 * rx, round(r * w) - x), min(2 * ry, round(b * h) - y)
        if i < p and j < q:
            center[j:q, i:p] = np.median(center[j:q, i:p], axis=(0, 1))
    choices = []
    if np.ptp(center[:, :, 1]) <= 18:
        return
    for sign in (1, -1):
        result = read_band(center if sign == 1 else 255 - center, unit)
        if result is None:
            continue
        polygon, alpha, height, quality = result
        poly = tuple(((x + rx + a) / w, (y + ry + b) / h) for a, b in polygon)
        if all(0 < m < 1 and 0 < n < 1 for m, n in poly):
            choices.append((quality, poly, alpha * sign, height))
    if choices:
        return max(choices, key=lambda item: item[0])[1:]


def recover_slant(rgb, mask, alpha, size, grow, angle=None, account=None):
    """按原始分辨率在斜排多边形中反解。大图分块只写中间，保留取样边沿。"""
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return
    l, t, r, b = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
    sign = 1 if alpha > 0 else -1
    alpha = abs(alpha)
    source = rgb[t:b, l:r].copy()
    if sign < 0:
        source = 255 - source
    h, w = source.shape[:2]
    if (angle is not None or account) and 20 <= size <= 125 and h * w <= 225000:
        inside = mask[t:b, l:r]
        origin = (rgb.shape[1] / 2 - l, rgb.shape[0] / 2 - t)
        field = edge_field(source.astype(np.float32), alpha)
        prefix = account[0] if account else None
        match = stencil.recover(source, field, angle, size, origin, alpha, inside, prefix)
        if match:
            fixed, quality = match
            rgb[t:b, l:r][inside] = fixed[inside] if sign > 0 else 255 - fixed[inside]
            return quality
    if account:
        # 探查字尾时扩大的区域仅供字形核对，常规反解仍局限于最初的检测框。
        w = min(w, round(rgb.shape[1] * account[1]) - l)
        source = source[:, :w]
    size = min(120, max(12, size))
    for row in range(0, h, 340):
        for column in range(0, w, 400):
            end = min(h, row + 340)
            stop = min(w, column + 400)
            inside = mask[t + row : t + end, l + column : l + stop]
            if not inside.any():
                continue
            x, y = max(0, column - 30), max(0, row - 30)
            block = source[y : end + 30, x : stop + 30].astype(np.float32)
            strength = opacity(
                block.min(2),
                [max(2, round(size * q)) for q in (0.045, 0.1, 0.19, 0.27, 0.36, 0.45)],
            )
            core = (strength > alpha * 0.48) & (strength < alpha + 0.205)
            recovered = unmix(block, strength, alpha, core, size=size, grow=grow, diagonal=True)
            if sign < 0:
                recovered = 255 - recovered
            target = rgb[t + row : t + end, l + column : l + stop]
            target[inside] = recovered[row - y : end - y, column - x : stop - x][inside]

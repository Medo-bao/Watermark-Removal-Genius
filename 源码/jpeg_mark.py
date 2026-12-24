"""只识别两种扫描全能王图样。整页图的修改在 JPEG 系数域完成。"""

import ctypes as ct
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageStat, ImageFilter

ASSETS = Path(__file__).resolve().parent


@lru_cache(maxsize=2)
def pattern(kind):
    with Image.open(ASSETS / "patterns" / f"{kind}.png") as image:
        return image.convert("L")


def matches(image, kind):
    template = pattern(kind)
    sample = image.convert("L").resize(template.size, Image.Resampling.LANCZOS)
    diff = ImageChops.difference(sample, template)
    # 分段核对图标、名称、标语，避免只凭长宽比或下载域名误判。
    w, h = template.size
    for x in range(0, w, w // 3):
        if ImageStat.Stat(diff.crop((x, 0, x + w // 3, h))).mean[0] > 30:
            return False
    # 水印空白处若还有其他笔画，宁可保留。
    extra = ImageChops.subtract(template.filter(ImageFilter.MinFilter(5)), sample)
    return extra.getextrema()[1] < 115


def corner_logo(data):
    with Image.open(BytesIO(data)) as image:
        return (
            image.format == "JPEG"
            and image.width <= 1600
            and 2.86 < image.width / image.height < 3.06
            and matches(image, "corner")
        )


def find_footer(image):
    w, h = image.size
    left, top = int(w * 0.10), int(h * 0.95)
    band = image.crop((left, top, w - left, h))
    r, g, b = band.split()
    low = ImageChops.darker(ImageChops.darker(r, g), b)
    box = low.point([255] * 160 + [0] * 96).getbbox()
    if not box:
        return None
    x0, y0, x1, y1 = box
    if not (
        0.020 < (y1 - y0) / h < 0.034
        and 10.7 < (x1 - x0) / (y1 - y0) < 12.0
        and abs(x0 + x1 - band.width) < w * 0.06
        and y0 > 0
        and y1 < band.height
        and matches(band.crop(box), "wide")
    ):
        return None
    # 包含 JPEG 边缘的轻微振铃。只允许在原本为白色的空白栏中操作。
    # 4:2:0 的色度块及插值边缘可能超出初始搜索带，回到原图取完整边界。
    ex, ey = left + x0 - 19, top + y0 - 19
    patch = image.crop((ex, ey, left + x1 + 19, top + y1 + 19))
    margin = patch.copy()
    margin.paste("white", (14, 14, patch.width - 14, patch.height - 14))
    if any(lo < 225 for lo, _ in margin.getextrema()):
        return None
    a, b, c, d = ImageChops.invert(patch).getbbox()
    rect = ex + a, ey + b, ex + c, ey + d
    # 保护栏内的其他内容，包括页码、公章、签字、背景色和分隔线。
    x0, y0, x1, y1 = rect
    pad = 18
    if x0 < pad or y0 < pad or x1 + pad > w or y1 + pad > h:
        return None
    for strip in (
        (x0 - pad, y0 - pad, x1 + pad, y0),
        (x0 - pad, y1, x1 + pad, y1 + pad),
        (x0 - pad, y0, x0, y1),
        (x1, y0, x1 + pad, y1),
    ):
        if any(lo != 255 for lo, hi in image.crop(strip).getextrema()):
            return None
    return rect


def bands(projection, gap):
    points = np.flatnonzero(projection)
    if len(points):
        for group in np.split(points, np.flatnonzero(np.diff(points) > gap) + 1):
            yield int(group[0]), int(group[-1]) + 1


@lru_cache(maxsize=2)
def ink_template(kind):
    ref = pattern(kind)
    box = ref.point([255] * 165 + [0] * 91).getbbox()
    return ref.crop(box)


def local_footer(image):
    """按空隙拆分页脚，再用候选字高选择模板尺度。页码不能决定图案的边框。"""
    w, h = image.size
    if min(w, h) < 140:
        return
    top = int(h * 0.88)
    gray = np.asarray(image.crop((0, top, w, h)).convert("L"))
    # 照片和印刷满版的页面无连续白底。
    if (gray > 223).mean() < 0.55:
        return
    ink = gray < 165
    for left, right, kind in (
        (int(0.075 * w), int(0.93 * w), "wide"),
        (int(0.60 * w), w, "corner"),
    ):
        ref = ink_template(kind)
        mask = ink[:, left:right]
        for y, bot in bands(mask.any(1), max(2, h // 480)):
            height = bot - y
            if height < 9 or height > h * 0.078:
                continue
            for gap in (0.55, 0.78, 1.05):
                for x, end in bands(mask[y:bot].any(0), max(2, round(gap * height))):
                    xs = slice(x + left, end + left)
                    rows = np.flatnonzero(ink[y:bot, xs].any(1))
                    a, b = int(rows[0]) + y, int(rows[-1]) + y + 1
                    H, W = b - a, end - x
                    if H < 9 or abs(W / H * ref.height / ref.width - 1) > 0.14:
                        continue
                    if kind == "wide" and not (
                        0.18 * w < W < 0.86 * w and abs(left + (x + end) / 2 - w / 2) < 0.13 * w
                    ):
                        continue
                    if kind == "corner" and W > 0.31 * w:
                        continue
                    cell = Image.fromarray(gray[a:b, xs])
                    # 在较低的两者分辨率上比较，避免放大低清 JPEG 的锯齿。
                    shape = (min(W, ref.width), min(H, ref.height))

                    def norm(im):
                        return np.asarray(
                            im.resize(shape, Image.Resampling.LANCZOS).filter(
                                ImageFilter.GaussianBlur(0.55)
                            ),
                            np.float32,
                        )

                    delta = np.abs(norm(cell) - norm(ref))
                    if (
                        delta.mean() > 27
                        or max(part.mean() for part in np.array_split(delta, 4, axis=1)) > 34
                    ):
                        continue
                    # 拒绝模板留白内明显多出的笔迹。外边距在下一个墨点之前停止。
                    clean = np.asarray(ref.resize((W, H)).filter(ImageFilter.MinFilter(5))) > 233
                    if (clean & (gray[a:b, xs] < 115)).sum() > max(1, H * W * 0.001):
                        continue
                    X, Z = x + left, end + left
                    margin = 0
                    for p in range(1, min(12, max(3, round(0.2 * H))) + 1):
                        if min(X - p, w - Z - p, a - p, len(gray) - b - p) < 0:
                            break
                        if (
                            min(
                                gray[a - p, X - p : Z + p].min(),
                                gray[b + p - 1, X - p : Z + p].min(),
                                gray[a - p : b + p, X - p].min(),
                                gray[a - p : b + p, Z + p - 1].min(),
                            )
                            < (160 if p <= 2 else 214)
                        ):
                            break
                        margin = p
                    if margin >= 2:
                        return X - margin, top + a - margin, Z + margin, top + b + margin


class Region(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("x", "y", "w", "h")]


# libjpeg-turbo 的 tjcustomfilter，区域坐标为相应分量的采样点。
Filter = ct.CFUNCTYPE(
    ct.c_int, ct.POINTER(ct.c_short), Region, Region, ct.c_int, ct.c_int, ct.c_void_p
)


class Transform(ct.Structure):
    _fields_ = [
        ("r", Region),
        ("op", ct.c_int),
        ("options", ct.c_int),
        ("data", ct.c_void_p),
        ("customFilter", Filter),
    ]


@lru_cache(maxsize=1)
def turbo():
    where = ASSETS if getattr(sys, "frozen", False) else Path(sys.prefix) / "Lib/site-packages"
    lib = ct.CDLL(str(next(where.glob("turbojpeg*.dll"))))
    ptr, size = ct.c_void_p, ct.c_ulong
    lib.tjInitTransform.restype = ptr
    lib.tjTransform.argtypes = [
        ptr,
        ct.c_char_p,
        size,
        ct.c_int,
        ct.POINTER(ptr),
        ct.POINTER(size),
        ct.POINTER(Transform),
        ct.c_int,
    ]
    lib.tjFree.argtypes = [ptr]
    lib.tjFree.restype = None
    lib.tjDestroy.argtypes = [ptr]
    lib.tjGetErrorStr2.argtypes = [ptr]
    lib.tjGetErrorStr2.restype = ct.c_char_p
    return lib


def erase_blocks(data, rect, layer, quant_dc):
    """保留量化表、采样率及未命中块的每一个量化系数，不重新压缩正文。"""
    mx, my = max(c[1] for c in layer), max(c[2] for c in layer)
    blocks = []
    for i, (_, sx, sy, _) in enumerate(layer):
        x0, y0, x1, y1 = rect
        dx, dy = 8 * mx, 8 * my
        blocks.append(
            (x0 * sx // dx, y0 * sy // dy, (x1 * sx + dx - 1) // dx, (y1 * sy + dy - 1) // dy)
        )
    white = (1016 + quant_dc - 1) // quant_dc
    touched = [0, 0, 0]

    @Filter
    def wipe(coeff, area, plane, channel, index, transform):
        try:
            x0, y0, x1, y1 = blocks[channel]
            x, y, stride = area.x // 8, area.y // 8, area.w // 8
            start, end = max(x0, x), min(x1, x + stride)
            if end <= start:
                return 0
            for row in range(max(y, y0), min(y1, y + area.h // 8)):
                offset = ((row - y) * stride + start - x) * 64
                ct.memset(ct.addressof(coeff.contents) + offset * 2, 0, (end - start) * 128)
                if channel == 0:
                    for pos in range(offset, offset + (end - start) * 64, 64):
                        coeff[pos] = white
                touched[channel] += end - start
            return 0
        except Exception:
            return -1

    lib = turbo()
    handle, out, size = lib.tjInitTransform(), ct.c_void_p(), ct.c_ulong()
    if not handle:
        raise RuntimeError("无法初始化 JPEG 模块")
    try:
        transform = Transform(customFilter=wipe)
        status = lib.tjTransform(
            handle, data, len(data), 1, ct.byref(out), ct.byref(size), ct.byref(transform), 0
        )
        if status or not out:
            raise RuntimeError(lib.tjGetErrorStr2(handle).decode("utf8", "replace"))
        if touched != [(r - l) * (b - t) for l, t, r, b in blocks]:
            raise RuntimeError("水印分块范围不一致，已停止写入")
        return ct.string_at(out, size.value)
    finally:
        if out:
            lib.tjFree(out)
        lib.tjDestroy(handle)


def original_markers(data, markers):
    """保留原始 EXIF、色彩配置、分辨率、注释等应用段，去掉转码器默认 JFIF。"""
    start = 2
    while data[start] == 255 and (224 <= data[start + 1] <= 239 or data[start + 1] == 254):
        start += 2 + int.from_bytes(data[start + 2 : start + 4], "big")
    segments = []
    for name, payload in markers:
        marker = 254 if name == "COM" else 224 + int(name[3:])
        segments.append(bytes((255, marker)) + (len(payload) + 2).to_bytes(2, "big") + payload)
    return data[:2] + b"".join(segments) + data[start:]


def clean_scan(data, width, height):
    with Image.open(BytesIO(data)) as im:
        if (
            im.format != "JPEG"
            or im.mode != "RGB"
            or im.size != (width, height)
            or [x[0] for x in im.layer] != [1, 2, 3]
            or any(c not in (1, 2) for _, hx, vy, _ in im.layer for c in (hx, vy))
        ):
            return None
        rect = find_footer(im)
        if not rect:
            return None
        clean = erase_blocks(data, rect, im.layer, im.quantization[im.layer[0][3]][0])
        clean = original_markers(clean, im.applist)
        # 回读核对每个解码像素，任何越界变化都不输出。
        with Image.open(BytesIO(clean)) as result:
            if (
                result.size != im.size
                or result.quantization != im.quantization
                or result.applist != im.applist
                or result.layer != im.layer
            ):
                raise RuntimeError("扫描图参数发生变化")
            if result.crop(rect).getextrema() != ((255, 255),) * 3:
                raise RuntimeError("水印区域仍有残留")
            im.paste((255, 255, 255), rect)
            if ImageChops.difference(im, result).getbbox() is not None:
                raise RuntimeError("水印外像素发生变化，已停止写入")
        return clean, rect

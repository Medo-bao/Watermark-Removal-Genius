"""扫描 PDF 原生对象和主扫描图。对选中的对象做局部改动，不将整页扁平化。"""

from dataclasses import replace
from collections import Counter
from io import BytesIO
import math
import re
import zlib
import pikepdf as pdf
from pikepdf import Name, Dictionary, Array, Matrix, Stream
from PIL import Image, ImageChops
from jpeg_mark import clean_scan, corner_logo
from vision import Page, Mark, detect, repair

PATH_PAINT = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*"}
TEXT_SHOW = {"Tj", "TJ", "'", '"'}
RASTER = {
    "pale",
    "paper",
    "logo",
    "light",
    "dark",
    "protect",
    "box",
    "brush",
    "signature",
    "panel",
    "glaze",
    "slant",
    "edge_text",
    "shadow",
    "tint",
}


def bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def corners(box):
    a, b, c, d = box
    return [(a, b), (a, d), (c, b), (c, d)]


def rotate(x, y, angle):
    return {0: (x, y), 90: (1 - y, x), 180: (1 - x, 1 - y), 270: (y, 1 - x)}[angle % 360]


def map_mark(m, point, factor):
    data = m.data
    if m.kind in {"pale", "light", "dark"}:
        data = tuple(point(*p) for p in m.data)
    elif m.kind in {"slant", "edge_text"}:
        poly, alpha, height = m.data
        data = (tuple(point(*p) for p in poly), alpha, height)
    elif m.kind == "signature":
        data = bounds(point(*p) for p in corners(m.data))
    if m.kind in {"brush", "protect"}:
        pts, width = m.data
        data = ([point(*p) for p in pts], width * factor)
    return replace(m, box=bounds(point(*pt) for pt in corners(m.box)), data=data)


def view(page, box, reverse=False):
    l, b, r, t = map(float, page.cropbox)

    def point(x, y):
        if reverse:
            x, y = rotate(x, y, -page.rotation)
            return l + x * (r - l), t - y * (t - b)
        return rotate((x - l) / (r - l), (t - y) / (t - b), page.rotation)

    return bounds(point(*p) for p in corners(box))


def scan_map(mark, scan, inverse=False):
    _, (l, t, r, b), angle, ratio = scan

    def point(x, y):
        if inverse:
            return rotate((x - l) / (r - l), (y - t) / (b - t), -angle)
        x, y = rotate(x, y, angle)
        return l + x * (r - l), t + y * (b - t)

    return map_mark(mark, point, ratio if inverse else 1 / ratio)


def explicit(tag):
    text = str(tag).lower().replace(" ", "")
    return bool(re.fullmatch(r"/?(?:watermark|水印)(?:[._-]?\d+)?", text))


def instructions(commands, resources, initial):
    """Form 继承调用处的图形与文字状态。q/Q 也会保存和恢复字号、渲染方式与行距。"""
    stack = []
    state = initial
    for i, ins in enumerate(commands):
        op, args = str(ins.operator), ins.operands
        ctm, alpha, gray, size, mode, leading = state
        if op == "q":
            stack.append(state)
        elif op == "Q" and stack:
            ctm, alpha, gray, size, mode, leading = stack.pop()
        elif op == "cm" and len(args) == 6:
            ctm = Matrix(*map(float, args)) @ ctm
        elif op == "gs" and args:
            gs = resources.get("/ExtGState", {}).get(str(args[0]), {})
            alpha = float(gs.get("/ca", alpha))
            if "/Font" in gs:
                size = abs(float(gs["/Font"][1]))
        elif op in {"g", "rg", "k"} and args:
            col = list(map(float, args))
            gray = min(col) if op != "k" and max(col) - min(col) < 0.12 else 0.0
        elif op == "Tf" and len(args) > 1:
            size = abs(float(args[-1]))
        elif op == "Tr" and args:
            mode = int(args[0])
        elif op == "TL" and args:
            leading = float(args[0])
        elif op == "TD" and len(args) == 2:
            leading = -float(args[1])
        state = ctm, alpha, gray, size, mode, leading
        yield i, op, args, state


def text_line(page, unit, text, line):
    """只合并沿同一基线连续绘制的片段，避免按关键词删除长句中的部分文字。"""
    ctm, alpha, gray, size, mode, _ = line[0][2]
    if mode != 0 or alpha <= 0 or any(state != line[0][2] for _, _, state in line):
        return
    m = text @ ctm
    em = size * math.hypot(m.a, m.b)
    if em < unit * 0.035:
        return
    theta = abs(math.degrees(math.atan2(m.b, m.a))) % 180
    tilted = 12 < theta < 78 or 102 < theta < 168
    faint = 0.02 < alpha <= 0.65 or 0.55 <= gray < 0.99
    if not tilted and not faint:
        return
    fragments = []
    for _, value, _ in line:
        if isinstance(value, Array):
            fragments.extend(str(v) for v in value if isinstance(v, pdf.String))
        else:
            fragments.append(str(value))
    key = "".join(fragments).replace("\x00", "").strip().lower()
    if not key:
        return
    known = "".join(key.split()) in {
        "draft",
        "sample",
        "confidential",
        "watermark",
        "preview",
        "样本",
        "样张",
        "草稿",
        "水印",
        "仅供参考",
        "内部资料",
    }
    if not (tilted and (faint or known) or known and faint):
        return
    width = size * max(1, len(key) * 0.59)
    rect = view(page, bounds(m.transform(pt) for pt in corners((0, -size * 0.23, width, size))))
    on = True if known and faint and (tilted or alpha <= 0.65) else None
    repeat = ()
    if tilted and 0.03 <= alpha <= 0.5 and em >= 0.05 * unit and len(key) >= 3:
        repeat = ("text", key[:180], round(theta / 4))
    return Mark(
        "ops",
        rect,
        "PDF 文字水印" if on else "斜字或标题 · 待确认",
        on,
        data=tuple(i for i, _, _ in line),
        enhanced=known and faint,
        repeat=repeat,
    )


def text_artifacts(page, commands, resources, initial, clip, draws):
    text = None
    line = []
    depth = 0
    start = None
    l, b, r, t = map(float, page.cropbox)
    unit = min(r - l, t - b)
    for i, op, args, state in instructions(commands, resources, initial):
        if op == "Do" and args:
            draws.append((i, str(args[0]), state))
        if op in {"BT", "ET", "Tm", "Td", "TD", "T*", "'", '"'} and line:
            mark = text_line(page, unit, text, line)
            if mark is not None:
                yield mark
            line.clear()
        if op in ("BDC", "BMC"):
            if start is None:
                props = args[-1] if len(args) > 1 else None
                if isinstance(props, Name):
                    props = resources.get("/Properties", {}).get(str(props))
                if (args and explicit(args[0])) or (
                    isinstance(props, Dictionary)
                    and (explicit(props.get("/Subtype")) or explicit(props.get("/Name")))
                ):
                    start = i, depth
            depth += 1
        elif op == "EMC":
            depth = max(0, depth - 1)
            if start is not None and depth == start[1]:
                begin = start[0]
                ops = [str(q.operator) for q in commands[begin : i + 1]]
                # 一些生成器在水印标记内设置后续正文沿用的字体、颜色或矩阵。
                # 只删除绘制指令，保留图形状态和外层的结构标签。
                if ops.count("q") == ops.count("Q") and ops.count("BT") == ops.count("ET"):
                    drawing = {"Do", "sh", "INLINE IMAGE"} | TEXT_SHOW | PATH_PAINT
                    indices = tuple(k for k, op in enumerate(ops, begin) if op in drawing)
                    if indices:
                        yield Mark("ops", clip, "PDF 水印图层", data=(begin, *indices, i))
                start = None
        elif op == "BT":
            text = Matrix()
        elif op == "ET":
            text = None
        elif text is not None:
            if op == "Tm" and len(args) == 6:
                text = Matrix(*map(float, args))
            elif op in ("Td", "TD") and len(args) == 2:
                text = Matrix(1, 0, 0, 1, *map(float, args)) @ text
            elif op in ("T*", "'", '"'):
                text = Matrix(1, 0, 0, 1, 0, -state[-1]) @ text
            if op in TEXT_SHOW and args and start is None:
                line.append((i, args[-1], state))


def image_data(obj):
    if is_jpeg(obj):
        with Image.open(BytesIO(obj.read_raw_bytes())) as im:
            return im.convert("L" if obj.ColorSpace == Name.DeviceGray else "RGB")
    return (
        pdf.PdfImage(obj)
        .as_pil_image()
        .convert("L" if obj.ColorSpace == Name.DeviceGray else "RGB")
    )


def is_jpeg(obj):
    filt = obj.get("/Filter")
    if isinstance(filt, Array) and len(filt) == 1:
        filt = filt[0]
    return filt == Name.DCTDecode


def corroborate(pages):
    """同位重复只提供版式证据。未知斜字仍可能是楼层、分区或图例。"""
    if len(pages) < 3:
        return
    groups = {}
    for i, page in enumerate(pages):
        for m in page.marks:
            if not m.repeat or m.on:
                continue
            l, t, r, b = m.box
            if (
                0.24 < (l + r) / 2 < 0.76
                and 0.2 < (b + t) / 2 < 0.8
                and r - l > 0.12
                and b - t > 0.06
            ):
                groups.setdefault(m.repeat, []).append((i, m))
    for items in groups.values():
        if len({i for i, m in items}) < 3:
            continue
        # 同一页绘制多次只算一票，避免把一页中的排列误当跨页证据。
        buckets = {}
        for i, m in items:
            key = tuple(round(c * 24) for c in m.box)
            buckets.setdefault(key, []).append((i, m))
        for group in buckets.values():
            count = len({i for i, m in group})
            if count >= max(3, len(pages) * 0.55):
                for i, m in group:
                    m.title = f"跨页半透明斜字 · {count} 页"
                    if m.repeat[1] in {
                        "proof",
                        "review copy",
                        "for review only",
                        "not for distribution",
                        "uncontrolled copy",
                        "do not copy",
                        "仅供审阅",
                        "禁止复制",
                        "非正式版本",
                    }:
                        m.enhanced = True
                    elif not m.enhanced:
                        m.hold("跨页重复的斜字可能是图纸标注，请确认")


def intersect(a, b):
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[2] > box[0] and box[3] > box[1] else None


def analyze(page, scan_cache):
    plan = Page()
    for i, annot in enumerate(page.get("/Annots", [])):
        if annot.get("/Subtype") == Name.Watermark and "/Rect" in annot:
            plan.marks.append(Mark("annot", view(page, annot.Rect), "水印批注", data=i))
    if "/Contents" not in page.obj:
        return plan
    parsed = {}
    largest = 0
    scan_image = None

    def visit(commands, resources, initial, path, ancestors, clip):
        nonlocal largest, scan_image
        used = set()
        draws = []
        for mark in text_artifacts(page, commands, resources, initial, clip, draws):
            used.update(mark.data)
            visible = intersect(mark.box, clip)
            if visible:
                plan.marks.append(replace(mark, box=visible, form_path=path))
        pictures = resources.get("/XObject", {})
        if not pictures:
            return
        uses = Counter(key for _, key, _ in draws)
        for i, key, state in draws:
            matrix = state[0]
            obj = pictures.get(key)
            if i in used or not isinstance(obj, Stream):
                continue
            form = obj.get("/Subtype") == Name.Form
            if form and "/Matrix" in obj:
                matrix = Matrix(*map(float, obj.Matrix)) @ matrix
            box = obj.get("/BBox", (0, 0, 1, 1))
            rect = view(page, bounds(matrix.transform(p) for p in corners(box)))
            visible = intersect(rect, clip)
            if not visible:
                continue
            if explicit(key) or explicit(obj.get("/Name")) or explicit(obj.get("/Subtype2")):
                plan.marks.append(Mark("ops", visible, "PDF 水印对象", data=(i,), form_path=path))
                continue
            if form:
                identity = obj.objgen
                if identity in ancestors or len(path) >= 64 or "/Ref" in obj:
                    continue
                if identity not in parsed:
                    parsed[identity] = pdf.parse_content_stream(obj)
                visit(
                    parsed[identity],
                    obj.get("/Resources", resources),
                    (matrix, *state[1:]),
                    path + (i,),
                    ancestors | {identity},
                    visible,
                )
                continue
            if (
                obj.get("/Subtype") != Name.Image
                or obj.get("/ColorSpace") not in (Name.DeviceRGB, Name.DeviceGray)
                or any(k in obj for k in ("/Mask", "/SMask", "/Decode"))
                or obj.get("/BitsPerComponent") != 8
                or abs(matrix.b) > 0.001
                or abs(matrix.c) > 0.001
                or matrix.a <= 0
                or matrix.d <= 0
            ):
                continue
            w, h = int(obj.Width), int(obj.Height)
            if min(w, h) < 22 or w * h > 65_000_000:
                continue
            area = (visible[2] - visible[0]) * (visible[3] - visible[1])
            if (
                2.86 < w / h < 3.06
                and area < 0.04
                and is_jpeg(obj)
                and corner_logo(obj.read_raw_bytes())
            ):
                plan.marks.append(Mark("corner", visible, "扫描全能王", data=(i,), form_path=path))
            elif area > max(0.52, largest) and min(w, h) >= 128 and uses[key] == 1:
                # 坐标使用完整图像矩形；PDF 裁切边界可以略超纸边，不能用截短的矩形缩放选区。
                if path and max(abs(a - b) for a, b in zip(rect, visible)) > 0.002:
                    continue
                largest, scan_image = area, obj
                l, b, r, t = map(float, page.cropbox)
                plan.scan = (key, rect, page.rotation, min(r - l, t - b) / min(matrix.a, matrix.d))
                plan.scan_path = path + (i,)

    visit(
        pdf.parse_content_stream(page),
        page.resources,
        (Matrix(), 1.0, 0.0, 0, 0, 0),
        (),
        set(),
        (0, 0, 1, 1),
    )
    if scan_image is not None and not any(m.kind == "corner" for m in plan.marks):
        # 仅在本文件内复用同一间接图像对象的检测结果。每页重新映射，勾选互不影响。
        key = scan_image.objgen
        if key not in scan_cache:
            scan_cache[key] = detect(image_data(scan_image), document=True)
        for mark in scan_cache[key]:
            plan.marks.append(scan_map(mark, plan.scan))
    return plan


def is_download(annot, areas):
    if annot.get("/Subtype") != Name.Link or "/Rect" not in annot:
        return False
    action = annot.get("/A")
    if not action or action.get("/S") != Name.URI:
        return False
    from urllib.parse import urlsplit

    try:
        url = urlsplit(str(action.get("/URI", "")))
        host = (url.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if url.scheme not in {"http", "https"}:
        return False
    scanner = host == "camscanner.com" or host.endswith(".camscanner.com")
    x, y, u, v = map(float, annot.Rect)
    for (a, b, c, d), kind in areas:
        overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
        fraction = overlap / max(0.00001, (c - a) * (d - b), (u - x) * (v - y))
        if (
            scanner
            and url.path.rstrip("/").lower() in {"/user/download", "/download", ""}
            and fraction > 0.55
        ):
            return True
        if fraction > 0.94 and any(
            explicit(annot.get(k)) for k in ("/NM", "/Contents", "/Subtype2")
        ):
            return True
    return False


def repair_scan(doc, obj, raster):
    clean = None
    if len(raster) == 1 and raster[0].kind == "paper" and is_jpeg(obj):
        clean = clean_scan(obj.read_raw_bytes(), int(obj.Width), int(obj.Height))
    if clean:
        replacement = doc.make_stream(clean[0])
    else:
        original = image_data(obj)
        fixed = repair(original, raster)
        if not ImageChops.difference(original, fixed).getbbox():
            return None
        replacement = doc.make_stream(zlib.compress(fixed.tobytes(), 5))
    for key, value in obj.items():
        if key not in ("/Length", "/DL", "/Filter", "/DecodeParms"):
            replacement[key] = value
    replacement.Filter = Name.DCTDecode if clean else Name.FlateDecode
    return replacement


def text_advances(commands, changes):
    """倒推哪些被删除的绘字指令还会影响下一段保留的正文。Td 等从行首重新定位。"""
    needed = set()
    relative = False
    for i in reversed(range(len(commands))):
        op = str(commands[i].operator)
        if op in TEXT_SHOW:
            if i not in changes:
                relative = True
            elif relative:
                needed.add(i)
        if op in {"BT", "ET", "Tm", "Td", "TD", "T*", "'", '"'}:
            relative = False
    return needed


def advance_only(font, size, char_space, word_space, value):
    """用原字体和字距在内存中测量文字推进量，写回的 TJ 数组不含任何水印字符。"""
    if font is None or not size:
        raise ValueError("无法确定行内水印的字体或字号，已停止导出以保护正文位置")
    # 保留 TJ 的字偶调整，单字节字体按原始字符串和空格分段。
    # 分开计算字形宽度及额外字距，避免缩放时整行累计值的舍入误差。
    simple = font.get("/Subtype") in (Name.Type1, Name.TrueType, Name.MMType1)
    parts = []
    slots = []
    runs = []
    for part in value if isinstance(value, Array) else [value]:
        if not isinstance(part, pdf.String):
            parts.append(part)
            continue
        raw = bytes(part)
        if not raw:
            continue
        for run in re.findall(rb"[^ ]+| +", raw) if simple and word_space else [raw]:
            slots.append(len(parts))
            parts.append(0)
            runs.append(pdf.String(run))
            if simple:
                spacing = len(run) * float(char_space) + run.count(b" ") * float(word_space)
                if spacing:
                    parts.append(round(-1000 * spacing / float(size), 6))
    if runs:
        settings = (1000, 0, 0) if simple else (size, char_space, word_space)
        for slot, advance in zip(slots, measure_runs(font, runs, *settings), strict=True):
            parts[slot] = advance
    return pdf.ContentStreamInstruction([Array(parts)], pdf.Operator("TJ"))


def measure_runs(font, runs, size, char_space, word_space):
    """在同一探测页逐段测量，复合字体保留原始编码和字距，不按字节猜测字符数。"""
    import pypdfium2 as pdfium

    # Tz 由原流在执行 TJ 时施加。探测页使用单位矩阵和默认横向缩放。
    stream = BytesIO()
    with pdf.new() as probe:
        page = probe.add_blank_page()
        marker = Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)
        copy = probe.copy_foreign(font) if font.is_indirect else font.with_same_owner_as(page.obj)
        page.Resources = Dictionary(Font=Dictionary(F=copy, M=marker))
        body = pdf.unparse_content_stream(
            [
                ([Name.F, size], pdf.Operator("Tf")),
                ([char_space], pdf.Operator("Tc")),
                ([word_space], pdf.Operator("Tw")),
            ]
        )
        page.Contents = probe.make_stream(
            b"\n".join(
                b"BT " + body + b"\n" + run.unparse() + b" Tj /M 10 Tf (X) Tj ET" for run in runs
            )
        )
        probe.save(stream)
    with pdfium.PdfDocument(stream.getvalue()) as doc:
        page = doc[0]
        try:
            objects = list(page.get_objects())
            if len(objects) != 2 * len(runs):
                raise ValueError("无法测量行内水印宽度，已停止导出以保护正文位置")
            positions = [obj.get_matrix() for obj in objects[1::2]]
        finally:
            page.close()
    # 纵排字体沿文字坐标的 y 轴推进。数值单位为字号的千分之一。
    return [round(-1000 * (pos.f or pos.e) / float(size), 3) for pos in positions]


def rewrite_draws(doc, source, resources, changes, text_state=(None, 0, 0, 0)):
    """按 Do 的此次调用复制修改路径。共享同一 Form 的其他位置、页面保留原对象。"""
    commands = pdf.parse_content_stream(source)
    resources = Dictionary(resources)
    pictures = Dictionary(resources.get("/XObject", Dictionary()))
    result = []
    old_names = set()
    scan_changed = False
    advances = text_advances(commands, changes)
    stack = []
    font, size, tc, tw = text_state
    for i, ins in enumerate(commands):
        op = str(ins.operator)
        if op == "q":
            stack.append((font, size, tc, tw))
        elif op == "Q" and stack:
            font, size, tc, tw = stack.pop()
        elif op == "Tf":
            name, size = ins.operands
            font = resources.get("/Font", {}).get(str(name))
        elif op == "gs":
            gs = resources.get("/ExtGState", {}).get(str(ins.operands[0]), {})
            if "/Font" in gs:
                font, size = gs["/Font"]
        elif op == "Tc":
            tc = ins.operands[0]
        elif op == "Tw":
            tw = ins.operands[0]
        elif op == '"':
            tw, tc, _ = ins.operands
        if i not in changes:
            result.append(ins)
            continue
        action = changes[i]
        if op == "Do":
            key = str(ins.operands[0])
        if action is None:
            if op == "Do":
                old_names.add(key)
            elif op in TEXT_SHOW:
                if op == '"':
                    result.append(pdf.ContentStreamInstruction([tw], pdf.Operator("Tw")))
                    result.append(pdf.ContentStreamInstruction([tc], pdf.Operator("Tc")))
                if op in {"'", '"'}:
                    result.append(pdf.ContentStreamInstruction([], pdf.Operator("T*")))
                if i in advances:
                    result.append(advance_only(font, size, tc, tw, ins.operands[-1]))
            elif op in PATH_PAINT:
                result.append(pdf.ContentStreamInstruction([], pdf.Operator("n")))
            continue
        obj = pictures[key]
        if isinstance(action, list):
            replacement = repair_scan(doc, obj, action)
            if replacement is None:
                result.append(ins)
                continue
            scan_changed = True
        else:
            content, child_resources, edited = rewrite_draws(
                doc, obj, obj.get("/Resources", resources), action, (font, size, tc, tw)
            )
            scan_changed |= edited
            replacement = doc.make_stream(content)
            for prop, value in obj.items():
                if prop not in ("/Length", "/DL", "/Filter", "/DecodeParms", "/Resources"):
                    replacement[prop] = value
            replacement.Resources = child_resources
        old_names.add(key)
        name = f"/EditedForm{i}"
        while name in pictures:
            name += "_"
        pictures[name] = replacement
        result.append(pdf.ContentStreamInstruction([Name(name)], ins.operator))
    retained = {str(ins.operands[0]) for ins in result if str(ins.operator) == "Do"}
    # 旧式 Form 可以继承父级资源，此时仅凭父流的 Do 列表不能证明某资源已闲置。
    inherits = any(
        isinstance(obj := pictures.get(key), Stream)
        and obj.get("/Subtype") == Name.Form
        and "/Resources" not in obj
        for key in retained
    )
    if not inherits:
        for key in old_names - retained:
            if key in pictures:
                del pictures[key]
    if pictures or "/XObject" in resources:
        resources.XObject = pictures
    return pdf.unparse_content_stream(result), resources, scan_changed


def apply_marks(doc, page, plan, level):
    chosen = plan.selected(level) + plan.edits
    active = [m for m in chosen if m.kind != "protect"]
    if not active:
        return 0, 0
    original_scan = [m for m in chosen if m.kind in RASTER]
    mapped = []
    changes = {}
    for mark in chosen:
        if mark.kind in ("ops", "corner"):
            node = changes
            for index in mark.form_path:
                node = node.setdefault(index, {})
            node.update(dict.fromkeys(mark.data))
    if plan.scan_path and any(m.kind in RASTER and m.kind != "protect" for m in chosen):
        node = changes
        for index in plan.scan_path[:-1]:
            node = node.setdefault(index, {})
        mapped = [scan_map(m, plan.scan, True) for m in original_scan]
        node[plan.scan_path[-1]] = mapped
    if changes:
        content, resources, scan_changed = rewrite_draws(doc, page, page.resources, changes)
        for mark, repaired in zip(original_scan, mapped):
            if repaired.warning and not mark.warning:
                mark.hold(repaired.warning)
        # 完全被保护、未通过质量检查或像素没有变化时，不计成功，也不移除链接。
        active = [m for m in plan.active(level) if m.kind not in RASTER or scan_changed]
        if not active:
            return 0, 0
        page.Contents = doc.make_stream(content)
        page.Resources = resources
    areas = [
        (view(page, m.box, True), m.kind)
        for m in active
        if m.kind in ("corner", "logo", "paper", "annot", "ops") and m.title != "PDF 水印图层"
    ]
    annotations = {m.data for m in chosen if m.kind == "annot"}
    annots = page.get("/Annots", [])
    kept = [a for i, a in enumerate(annots) if i not in annotations and not is_download(a, areas)]
    links = len(annots) - len(kept) - len(annotations)
    if len(kept) != len(annots):
        if kept:
            page.Annots = Array(kept)
        else:
            del page.obj["/Annots"]
    return len(active), links

"""PDF 文件处理。原文件只读，写入同目录下的独立结果，绝不覆盖。"""

from io import BytesIO
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

from PIL import ImageChops
from PIL.Image import Resampling


import pikepdf as pdf
from pikepdf import Array, Dictionary, Name

from pdf_marks import analyze, apply_marks, corroborate
from vision import Page, Job, detect, repair, export_image, read_image, commit, rgb_copy

PAPERS = {
    "a4": ("A4 纵向", 210, 297),
    "a4h": ("A4 横向", 297, 210),
    "first": ("与每份文件首页一致", 0, 0),
    "a3": ("A3 纵向", 297, 420),
    "a3h": ("A3 横向", 420, 297),
    "a5": ("A5 纵向", 148, 210),
    "letter": ("Letter 纵向", 215.9, 279.4),
}


@dataclass
class Result:
    file: Path
    pages: int = 0
    marks: int = 0
    links: int = 0
    resized: int = 0
    output: Path | None = None
    error: str = ""
    review: int = 0

    def summary(self):
        if self.error:
            return self.error
        if not self.output:
            return f"{self.review} 处已保留，请复核" if self.review else "无需处理，已跳过"
        parts = [f"{self.pages} 页"] if self.file.suffix.lower() == ".pdf" else []
        if self.marks:
            parts.append(f"去水印 {self.marks} 处")
        if self.links:
            parts.append(f"删除链接 {self.links} 个")
        if self.resized:
            parts.append(f"调整尺寸 {self.resized} 页")
        if self.review:
            parts.append(f"{self.review} 处待复核")
        return " · ".join(parts)


def visible_box(page):
    a, b, c, d = map(float, page.mediabox)
    x, y, u, v = map(float, page.cropbox)
    l, t, r, h = max(a, x), max(b, y), min(c, u), min(d, v)
    if not (l < r and t < h):
        raise ValueError("页面边界无效")
    return l, t, r, h


def size_in_points(page):
    l, b, r, t = visible_box(page)
    unit = float(page.get("/UserUnit", 1))
    size = (r - l) * unit, (t - b) * unit
    return size[::-1] if page.rotation % 180 else size


def paper_size(option, first):
    if option == "first":
        return size_in_points(first)
    if option in PAPERS:
        mm = PAPERS[option][1:]
    else:
        mm = tuple(map(float, option.lower().split("x")))
        if len(mm) != 2 or any(not 10 <= n <= 3000 for n in mm):
            raise ValueError("宽和高请填写 10 到 3000 之间的毫米数")
    return tuple(v * 72 / 25.4 for v in mm)


def numbers(values):
    return " ".join(f"{n:.10f}".rstrip("0").rstrip(".") for n in values)


@dataclass(frozen=True)
class Fit:
    s: float
    dx: float
    dy: float

    def coords(self, values):
        return Array(
            [
                round(float(v) * self.s + (self.dy if i % 2 else self.dx), 7)
                for i, v in enumerate(values)
            ]
        )

    def move_annotation(self, a):
        for key in ("/Rect", "/QuadPoints", "/Vertices", "/L", "/CL"):
            if key in a:
                a[key] = self.coords(a[key])
        if "/InkList" in a:
            a.InkList = Array([self.coords(stroke) for stroke in a.InkList])
        if "/RD" in a:
            a.RD = Array([float(v) * self.s for v in a.RD])
        if "/Border" in a and len(a.Border) >= 3:
            a.Border = Array([float(v) * self.s if i < 3 else v for i, v in enumerate(a.Border)])
        if "/BS" in a and "/W" in a.BS:
            border = Dictionary(a.BS)
            border.W = float(border.W) * self.s
            a.BS = border


def fit_page(page, size):
    """以可见框为准，保留原旋转方向及文字、图像、矢量内容。"""
    tw, th = size[::-1] if page.rotation % 180 else size
    x, y, r, t = visible_box(page)
    w, h = r - x, t - y
    target = (0, 0, tw, th)
    if float(page.get("/UserUnit", 1)) == 1 and all(
        abs(float(a) - b) < 0.00001
        for box in (page.mediabox, page.cropbox)
        for a, b in zip(box, target)
    ):
        return None
    s = min(tw / w, th / h)
    fit = Fit(s, (tw - w * s) * 0.5 - x * s, (th - h * s) * 0.5 - y * s)
    if "/Contents" in page.obj:
        matrix = numbers((s, 0, 0, s, fit.dx, fit.dy))
        clip = numbers((x, y, w, h))
        page.contents_add(f"q\n{matrix} cm\n{clip} re W n\n".encode(), prepend=True)
        page.contents_add(b"\nQ\n")
    for annot in page.get("/Annots", []):
        fit.move_annotation(annot)
    for key in ("/TrimBox", "/BleedBox", "/ArtBox"):
        if key in page.obj:
            a, b, c, d = map(float, page.obj[key])
            page.obj[key] = (
                fit.coords((max(x, a), max(y, b), min(r, c), min(t, d)))
                if max(x, a) < min(r, c) and max(y, b) < min(t, d)
                else Array(target)
            )
    page.MediaBox = Array(target)
    page.CropBox = Array(target)
    if "/UserUnit" in page.obj:
        del page.obj["/UserUnit"]
    return fit


def move_destinations(doc, fits):
    """同步文内跳转、书签、命名目标和打开位置，不触碰外部 URL。"""
    seen = set()

    def adjust(dest):
        if isinstance(dest, Dictionary):
            dest = dest.get("/D")
        if not isinstance(dest, Array) or len(dest) < 2 or not isinstance(dest[0], Dictionary):
            return
        if dest.is_indirect:
            if dest.objgen in seen:
                return
            seen.add(dest.objgen)
        fit = fits.get(dest[0].objgen)
        if not fit:
            return
        mode = str(dest[1])
        axes = {
            "/XYZ": "xy",
            "/FitR": "xyxy",
            "/FitH": "y",
            "/FitBH": "y",
            "/FitV": "x",
            "/FitBV": "x",
        }.get(mode, "")
        for i, axis in enumerate(axes, 2):
            if i < len(dest) and dest[i] is not None:
                dest[i] = float(dest[i]) * fit.s + (fit.dx if axis == "x" else fit.dy)

    def visit(item):
        if not isinstance(item, Dictionary):
            return
        adjust(item.get("/Dest"))
        if item.get("/S") == Name.GoTo:
            adjust(item.get("/D"))
        action = item.get("/A")
        if (
            isinstance(action, Dictionary)
            and not action.is_indirect
            and action.get("/S") == Name.GoTo
        ):
            adjust(action.get("/D"))

    for obj in doc.objects:
        visit(obj)
    for page in doc.pages:
        for annot in page.get("/Annots", []):
            if not annot.is_indirect:
                visit(annot)
    opening = doc.Root.get("/OpenAction")
    if isinstance(opening, Array):
        adjust(opening)
    elif isinstance(opening, Dictionary) and not opening.is_indirect:
        visit(opening)
    for dst in doc.Root.get("/Dests", {}).values():
        adjust(dst)
    node = doc.Root.get("/Names", {}).get("/Dests")
    todo, visited = ([node] if node else []), set()
    while todo:
        node = todo.pop()
        if node.is_indirect:
            if node.objgen in visited:
                continue
            visited.add(node.objgen)
        items = node.get("/Names", [])
        for i in range(1, len(items), 2):
            adjust(items[i])
        todo.extend(node.get("/Kids", []))


def write_copy(doc, report, folder, suffix, size):
    folder.mkdir(exist_ok=True, parents=True)
    fd, temp = tempfile.mkstemp(prefix=".pdf-", suffix=".tmp", dir=folder)
    os.close(fd)
    try:
        doc.save(temp, fix_metadata_version=False, stream_decode_level=pdf.StreamDecodeLevel.none)
        with pdf.open(temp, attempt_recovery=False) as check:
            if len(check.pages) != report.pages:
                raise ValueError("输出页数不符")
            for page in check.pages:
                if size and any(abs(a - b) > 0.001 for a, b in zip(size_in_points(page), size)):
                    raise ValueError("页面尺寸校验未通过")
        report.output = commit(temp, folder, f"{report.file.stem}_{suffix}", ".pdf")
    finally:
        Path(temp).unlink(missing_ok=True)


def ensure_readable(doc):
    if doc.is_encrypted:
        raise ValueError("已跳过加密 PDF")
    if any(
        isinstance(o, Dictionary) and "/ByteRange" in o and "/Contents" in o for o in doc.objects
    ):
        raise ValueError("含数字签名，已跳过以保护签名")
    if not len(doc.pages):
        raise ValueError("空文档")


def inspect_file(path, progress=None, only_size=False, *, thumbnail=False):
    job = Job(Path(path).resolve())
    try:
        job.stamp = job.revision()
        if job.pdf:
            with pdf.open(job.path, attempt_recovery=False) as doc:
                ensure_readable(doc)
                scan_cache = {}
                for i, page in enumerate(doc.pages, 1):
                    if progress:
                        progress(i, len(doc.pages))
                    job.pages.append(Page() if only_size else analyze(page, scan_cache))
                if not only_size:
                    corroborate(job.pages)
        else:
            image = read_image(job.path)
            job.dimensions = image.size
            job.pages = [Page(detect(image))]
            if thumbnail:
                image.thumbnail((128, 128))
                job.thumb = rgb_copy(image)
    except pdf.PasswordError:
        job.error = "已跳过加密 PDF"
    except Exception as e:
        job.error = str(e) or type(e).__name__
    return job


def render_pdf(source, index):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(source) as doc:
        page = doc[index]
        try:
            scale = 1900 / max(page.get_size())
            bitmap = page.render(scale=scale, draw_annots=True)
            try:
                return bitmap.to_pil().convert("RGB")
            finally:
                bitmap.close()
        finally:
            page.close()


def changed_pixels(before, after):
    # 逐通道取并集，避免 RGBA 中透明度未变时漏记颜色变化。
    delta = ImageChops.difference(before, after)
    active = delta.getchannel(0)
    for i in range(1, len(delta.getbands())):
        active = ImageChops.lighter(active, delta.getchannel(i))
    return active.point([0] + [255] * 255)


def preview(job, level, after=False, *, changes=False):
    job.check()
    index = job.index
    plan = job.pages[index]
    changed = after and plan.active(level)
    if not job.pdf:
        im = read_image(job.path)
        before = im
        if changed:
            im = repair(im, plan.selected(level) + plan.edits)
    else:
        before = im = render_pdf(job.path, index)
        if changed:
            with pdf.open(job.path, attempt_recovery=False) as doc:
                apply_marks(doc, doc.pages[index], plan, level)
                stream = BytesIO()
                doc.save(
                    stream,
                    fix_metadata_version=False,
                    stream_decode_level=pdf.StreamDecodeLevel.none,
                )
                im = render_pdf(stream.getvalue(), index)
    if changes:
        mask = changed_pixels(before, im)
        count = mask.histogram()[255]
        total = mask.width * mask.height
    im.thumbnail((2450, 2450))
    if not changes:
        return im
    if mask.size != im.size:
        mask = mask.resize(im.size, Resampling.BOX).point([0] + [255] * 255)
    return im, mask, count, total


def export(job, level="safe", paper=None, output_dir=None, same=False, progress=None):
    source = job.path
    result = Result(source, pages=len(job.pages))
    try:
        if job.error:
            raise ValueError(job.error)
        job.check()
        folder = Path(output_dir) if output_dir else source.parent / "处理结果"
        if not job.pdf:
            result.output = export_image(job, level, folder, same)
            if result.output:
                result.marks = len(job.pages[0].active(level))
            if level != "off":
                result.review = sum(bool(m.warning) and m.on is None for m in job.pages[0].marks)
            return result
        with pdf.open(source, attempt_recovery=False) as doc:
            ensure_readable(doc)
            target = paper_size(paper, doc.pages[0]) if paper else None
            fits = {}
            for i, page in enumerate(doc.pages):
                if progress:
                    progress(i + 1, len(doc.pages))
                count, links = apply_marks(doc, page, job.pages[i], level)
                if level != "off":
                    result.review += sum(
                        bool(m.warning) and m.on is None for m in job.pages[i].marks
                    )
                result.marks += count
                result.links += links
                if target:
                    fit = fit_page(page, target)
                    if fit:
                        fits[page.objgen] = fit
            result.resized = len(fits)
            if fits:
                move_destinations(doc, fits)
            actions = []
            if result.marks:
                actions.append("去水印")
            if fits:
                actions.append(
                    PAPERS[paper][0].replace(" 纵向", "").replace(" ", "")
                    if paper in PAPERS and paper != "first"
                    else "统一尺寸"
                )
            if actions:
                write_copy(doc, result, folder, "_".join(actions), target)
    except PermissionError:
        result.error = "无法读写文件，请检查文件占用和目录权限"
    except Exception as e:
        result.error = str(e) or type(e).__name__
    return result


def process(
    source, *, clean=True, paper=None, output_dir=None, progress=None, level="safe", same=False
):
    if not clean and Path(source).suffix.lower() != ".pdf":
        return Result(Path(source))
    job = inspect_file(source, progress, only_size=not clean)
    return export(job, level if clean else "off", paper, output_dir, same, progress)

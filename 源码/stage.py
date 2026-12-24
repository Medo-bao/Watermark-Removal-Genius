"""图像工作区。所有操作记录为页面相对坐标，不改原图。"""

import tkinter as tk
from PIL import Image, ImageTk, ImageDraw
from vision import Mark

BLUE = "#365FD9"
AMBER = "#B56920"


class Stage(tk.Canvas):
    def __init__(self, root, app):
        super().__init__(root, bg="#E9EAEF", highlightthickness=0)
        self.app = app
        self.before = self.after_image = None
        self.change_mask = None
        self.change_label = ""
        self.drag = None
        self.split = 0.5
        self.reset()
        self.bind("<ButtonPress-1>", self.press)
        self.bind("<B1-Motion>", self.moving)
        self.bind("<ButtonRelease-1>", self.release)
        self.bind(
            "<MouseWheel>", lambda e: self.zoom_by(1.22 if e.delta > 0 else 1 / 1.22, e.x, e.y)
        )
        for button in (2, 3):
            self.bind(f"<ButtonPress-{button}>", self.start_pan)
            self.bind(f"<B{button}-Motion>", self.pan)
            self.bind(f"<ButtonRelease-{button}>", lambda e: self.configure(cursor="crosshair"))
        self.bind("<Configure>", lambda e: self.draw())

    def reset(self):
        self.zoom = 1.0
        self.dx = self.dy = 0
        self.drag = None
        self.geom = None
        self.layers = {}
        self.last_viewport = None
        self.anchor = None

    def start_pan(self, e):
        self.anchor = (e.x - self.dx, e.y - self.dy)
        self.configure(cursor="fleur")

    def pan(self, e):
        if self.anchor is None:
            return
        self.dx = e.x - self.anchor[0]
        self.dy = e.y - self.anchor[1]
        self.draw()

    def zoom_by(self, factor, x=None, y=None):
        if self.before is None:
            return
        cx, cy = self.winfo_width() / 2, self.winfo_height() / 2
        if x is None:
            x, y = cx, cy
        old = self.zoom
        self.zoom = max(1, min(8, self.zoom * factor))
        self.dx = (self.dx + cx - x) * self.zoom / old - cx + x
        self.dy = (self.dy + cy - y) * self.zoom / old - cy + y
        self.draw()
        self.app.zoom_text()

    def coords_of(self, x, y):
        ox, oy, w, h = self.geom
        return max(0, min(1, (x - ox) / w)), max(0, min(1, (y - oy) / h))

    def focus_box(self, box):
        if not self.geom:
            return
        a, b, c, d = box
        width, height = (n / self.zoom for n in self.geom[2:])
        factor = min(
            self.winfo_width() / max(1, width * (c - a)),
            self.winfo_height() / max(1, height * (d - b)),
        )
        self.zoom = min(8, max(1, factor * 0.72))
        self.dx = (1 - a - c) * 0.5 * width * self.zoom
        self.dy = (1 - b - d) * 0.5 * height * self.zoom
        self.draw()
        self.app.zoom_text()

    def image_at(self, x, y):
        ox, oy, w, h = self.geom
        return round(x * w + ox), round(y * h + oy)

    def draw(self):
        self.delete("all")
        app = self.app
        job = app.job
        if not job or not job.pages or self.before is None or job.error:
            return
        pg = job.pages[job.index]
        self.configure(
            cursor="sb_h_double_arrow"
            if app.view == "对比"
            else "crosshair"
            if app.view == "标记"
            else "arrow"
        )
        cw, ch = self.winfo_width(), self.winfo_height()
        if min(cw, ch) < 14:
            return
        im = self.before
        scale = min((cw - 12) / im.width, (ch - 12) / im.height) * self.zoom
        w, h = max(1, round(im.width * scale)), max(1, round(im.height * scale))
        mx, my = max(0, (w - cw) / 2), max(0, (h - ch) / 2)
        self.dx, self.dy = max(-mx, min(mx, self.dx)), max(-my, min(my, self.dy))
        ox, oy = round((cw - w) / 2 + self.dx), round((ch - h) / 2 + self.dy)
        self.geom = (ox, oy, w, h)
        left, top = max(0, ox), max(0, oy)
        right, bottom = min(cw, ox + w), min(ch, oy + h)
        if left >= right or top >= bottom:
            return
        viewport = (
            (left - ox) * im.width / w,
            (top - oy) * im.height / h,
            min(im.width, (right - ox) * im.width / w),
            min(im.height, (bottom - oy) * im.height / h),
        )
        size = right - left, bottom - top

        # 只移动对比分界线时沿用左右预览，避免反复缩放同一张大图。
        if self.last_viewport != (size, viewport):
            self.layers.clear()
            self.last_viewport = (size, viewport)

        def scaled(src):
            key = "before" if src is im else "after"
            if key not in self.layers or self.layers[key][0] is not src:
                self.layers[key] = (
                    src,
                    src.resize(size, Image.Resampling.BILINEAR, box=viewport).convert("RGBA"),
                )
            return self.layers[key][1]

        pic = scaled(
            self.after_image if app.view == "效果" and self.after_image is not None else im
        )
        if app.view == "改动区域" and self.change_mask is not None:
            mask = self.change_mask.resize(size, Image.Resampling.BOX, box=viewport)
            muted = pic.convert("L").convert("RGBA")
            muted.putalpha(pic.getchannel("A"))
            pic = Image.blend(pic, muted, 0.76)
            pic.paste("#FF2260", (0, 0, *pic.size), mask.point([0] + [218] * 255))
        place = round(self.split * pic.width)
        if app.view == "对比" and self.after_image is not None:
            fixed = scaled(self.after_image)
            pic = pic.copy()
            pic.paste(fixed.crop((place, 0, pic.width, pic.height)), (place, 0))
        if app.view == "标记" and pg.edits:
            overlay = Image.new("RGBA", pic.size)
            dr = ImageDraw.Draw(overlay)
            for edit in pg.edits:
                if edit.kind == "box":
                    a, b, c, d = edit.box
                    dr.rectangle(
                        (ox + a * w - left, oy + b * h - top, ox + c * w - left, oy + d * h - top),
                        fill=(42, 95, 235, 78),
                        outline=BLUE,
                        width=2,
                    )
                else:
                    color = (246, 160, 42, 150) if edit.kind == "protect" else (53, 99, 235, 110)
                    points, diam = edit.data
                    stroke = max(2, int(diam * min(w, h)))
                    p = [(ox + x * w - left, oy + y * h - top) for x, y in points]
                    dr.line(p, fill=color, width=stroke, joint="curve")
                    for x, y in (p[0], p[-1]):
                        rad = stroke / 2
                        dr.ellipse((x - rad, y - rad, x + rad, y + rad), fill=color)
            pic = Image.alpha_composite(pic, overlay)
        if im.mode == "RGBA":
            tile = Image.new("RGB", (28, 28), "#E7EBF2")
            dr = ImageDraw.Draw(tile)
            for s in (0, 14):
                dr.rectangle((s, s, s + 13, s + 13), fill="white")
            paper = Image.new("RGB", pic.size, "white")
            for j in range(0, pic.height, 28):
                for i in range(0, pic.width, 28):
                    paper.paste(tile, (i, j))
            paper.paste(pic, mask=pic.getchannel("A"))
            pic = paper
        self.photo = ImageTk.PhotoImage(pic)
        self.create_image(left, top, image=self.photo, anchor="nw")
        if app.view == "标记":
            selected = {id(m) for m in pg.selected(app.level)}
            for i, m in enumerate(pg.marks):
                on = id(m) in selected
                a, b = self.image_at(*m.box[:2])
                c, d = self.image_at(*m.box[2:])
                color = BLUE if on else AMBER
                self.create_rectangle(
                    a, b, c, d, outline=color, width=app.px(2), dash=None if on else (5, 3)
                )
                if c < 0 or a > cw or b > ch or d < 0:
                    continue
                x = max(0, min(a, cw - app.px(39)))
                y = max(0, b - app.px(19))
                self.create_rectangle(x, y, x + app.px(35), y + app.px(19), fill=color, outline="")
                self.create_text(
                    x + app.px(17),
                    y + app.px(9),
                    text=("✓ " if on else "＋") + str(i + 1),
                    font=app.font(11, True),
                    fill="white",
                )
        if app.view == "对比" and self.after_image is not None:
            x = left + place
            y = (top + bottom) / 2
            self.create_line(x, top, x, bottom, fill="white", width=app.px(3))
            rad = app.px(15)
            self.create_oval(
                x - rad, y - rad, x + rad, y + rad, fill=app.accent, outline="white", width=2
            )
            self.create_text(x, y, text="↔", font=app.font(16, True), fill="white")
            for x, title in ((left + app.px(32), "原图"), (right - app.px(32), "效果")):
                self.create_rectangle(
                    x - app.px(24),
                    top + 9,
                    x + app.px(24),
                    top + app.px(30),
                    fill="#223757",
                    outline="",
                )
                self.create_text(x, top + app.px(18), text=title, fill="white", font=app.font(12))

    def press(self, e):
        if self.app.busy or not self.geom:
            return
        if self.app.view == "对比":
            self.moving(e)
            return
        if self.app.view != "标记":
            self.start_pan(e)
            return
        ox, oy, w, h = self.geom
        if not (ox <= e.x <= ox + w and oy <= e.y <= oy + h) and self.app.tool != "box":
            return
        self.drag = (e.x, e.y, [self.coords_of(e.x, e.y)])
        self.diameter = self.app.px(self.app.pen) / min(self.geom[2:])

    def moving(self, e):
        if not self.geom or self.app.busy:
            return
        app = self.app
        if app.view == "对比":
            left = max(0, self.geom[0])
            self.split = max(0, min(1, (e.x - left) / max(1, self.photo.width())))
            self.draw()
            return
        if app.view != "标记":
            self.pan(e)
            return
        if not self.drag:
            return
        x, y, points = self.drag
        if app.tool == "box":
            self.delete("drag")
            self.create_rectangle(x, y, e.x, e.y, dash=(5, 3), outline=BLUE, width=2, tags="drag")
        else:
            a, b = self.image_at(*points[-1])
            self.create_line(
                a,
                b,
                e.x,
                e.y,
                width=app.px(app.pen),
                capstyle="round",
                tags="drag",
                fill=AMBER if app.tool == "protect" else BLUE,
                stipple="gray50",
            )
        points.append(self.coords_of(e.x, e.y))

    def release(self, e):
        self.delete("drag")
        app = self.app
        if app.view != "标记" or not self.drag or not app.job or app.busy:
            self.drag = None
            return
        x, y, pts = self.drag
        self.drag = None
        job = app.job
        pg = job.pages[job.index]
        pts.append(self.coords_of(e.x, e.y))
        if abs(x - e.x) + abs(y - e.y) < app.px(5) and app.tool == "box":
            if pg.marks:
                for i in reversed(range(len(pg.marks))):
                    a, b, c, d = pg.marks[i].box
                    l, t = self.image_at(a, b)
                    r, u = self.image_at(c, d)
                    if l - 4 <= x <= max(l + app.px(35), r) and t - app.px(19) <= y <= u + 4:
                        app.flip(i)
                        return
            return
        if job.pdf and not pg.scan:
            app.note("当前页没有独立扫描图，可在候选列表选择 PDF 对象。")
            return
        xx, yy = zip(*pts)
        rect = (min(xx), min(yy), max(xx), max(yy))
        if app.tool == "box":
            if rect[2] - rect[0] < 0.001 or rect[3] - rect[1] < 0.001:
                return
            pg.edits.append(Mark("box", rect, "手动框选"))
        else:
            pg.edits.append(Mark(app.tool, rect, "画笔", data=(pts, self.diameter)))
        app.changed()

"""图片 / PDF 双模式桌面工具。渲染与文件处理在同一后台线程中串行执行。"""

from argparse import ArgumentParser
import ctypes
from functools import lru_cache
from tkinter import font as tkfont
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk, ImageDraw, ImageOps
from tkinterdnd2 import TkinterDnD, DND_FILES, COPY, REFUSE_DROP
from art import brand, splash, desk, icon, THEMES, WHITE, INK, MUTED as GRAY, LINE, BG
from vision import IMAGES
from pdf_tool import process, PAPERS, paper_size, inspect_file, export, preview
from stage import Stage, BLUE, AMBER

PREFERENCE = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "智能去水印" / "theme.txt"
FONT = "Microsoft YaHei UI"
HERE = Path(__file__).resolve().parent


def paths(items):
    files = {}
    for s in items:
        path = Path(s).absolute()
        for f in sorted(path.iterdir()) if path.is_dir() else [path]:
            if f.suffix.lower() in IMAGES | {".pdf"} and f.is_file():
                files[f] = None
    return list(files)


class Window:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.ratio = min(
            root.winfo_fpixels("1i") / 96,
            (root.winfo_screenheight() - 96) / 710,
            (root.winfo_screenwidth() - 45) / 1030,
        )
        self.w, self.h = 1200, 800
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.w = min(self.w, round((sw - 45) / self.ratio))
        self.h = min(self.h, round((sh - 96) / self.ratio))
        root.title("智能去水印  ·  图片与 PDF")
        root.iconbitmap(str(HERE / "app.ico"))
        root.configure(bg=BG)
        root.minsize(self.px(1000), self.px(690))
        root.geometry(
            f"{self.px(self.w)}x{self.px(self.h)}+{max(0, (sw - self.px(self.w)) // 2)}+{max(0, (sh - self.px(self.h)) // 2 - 16)}"
        )
        self.shapes = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.shapes.pack(fill="both", expand=True)
        self.stage = Stage(root, self)
        try:
            preference = PREFERENCE.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            preference = "日落"
        self.load_theme(preference)
        self.target = -1
        self.tip_timer = None
        self.hover_idx = self.pressed = -1
        self.mode = bool(args.size_only or args.size)
        self.files = {False: [], True: []}
        self.position = {False: 0, True: 0}
        level = "off" if args.size_only else "more" if args.more else "safe"
        self.levels = {False: level, True: level}
        self.busy = False
        self.tool = "box"
        self.view = "标记"
        self.pen = 22
        self.same = args.same_format
        self.paper = args.size or "a4"
        self.resize = bool(args.size_only or args.size)
        self.folder = args.out
        self.events = queue.Queue()
        self.status = ""
        self.keypos = -1
        self.actions = []
        self.shapes.bind("<Motion>", self.hover)
        self.shapes.bind("<Leave>", self.clear_hover)
        self.shapes.bind("<ButtonPress-1>", self.press)
        self.shapes.bind("<ButtonRelease-1>", self.click)
        self.shapes.bind("<Configure>", self.layout)
        root.bind("<Control-o>", lambda e: self.select())
        root.bind("<Control-z>", lambda e: self.undo())
        root.bind("<Control-Return>", lambda e: self.save())
        root.bind("<Left>", lambda e: self.page_by(-1))
        root.bind("<Right>", lambda e: self.page_by(1))
        root.bind("<Tab>", self.tab)
        root.bind("<Return>", self.enter)
        root.bind("<Escape>", lambda e: self.set_view("标记"))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.drop_target_register(DND_FILES)
        root.dnd_bind("<<DropEnter>>", lambda _: REFUSE_DROP if self.busy else COPY)
        root.dnd_bind("<<Drop>>", self.drop)
        self.redraw()
        if args.inputs:
            root.after(100, lambda: self.add(args.inputs, True))

    @property
    def level(self):
        return self.levels[self.mode]

    @property
    def job(self):
        files = self.files[self.mode]
        return files[self.position[self.mode]] if files else None

    @property
    def pg(self):
        j = self.job
        return j.pages[j.index] if j and j.pages and not j.error else None

    def layout(self, e):
        w, h = round(e.width / self.ratio), round(e.height / self.ratio)
        if w >= 990 and h >= 680 and (w, h) != (self.w, self.h):
            self.w, self.h = w, h
            self.redraw()

    def px(self, value):
        return round(value * self.ratio)

    def font(self, size, bold=False):
        return (FONT, -self.px(size), "bold" if bold else "normal")

    @lru_cache(maxsize=96)
    def plate(self, w, h, r, fill, edge):
        # 小控件采用三倍采样，尤其避免开关、圆形色板在高分屏出现折角。
        image = Image.new("RGBA", (w * 3, h * 3))
        ImageDraw.Draw(image).rounded_rectangle(
            (0, 0, w * 3 - 1, h * 3 - 1),
            r * 3,
            fill=fill or None,
            outline=edge,
            width=max(3, self.px(3)),
        )
        return ImageTk.PhotoImage(image.resize((w, h), Image.Resampling.LANCZOS))

    def box(self, x, y, w, h, fill, edge=None, radius=12, **kw):
        if radius <= 1 or h > 90 or w > 500:
            return self.shapes.create_rectangle(
                *map(self.px, (x, y, x + w, y + h)),
                fill=fill,
                outline=edge or fill,
                width=self.px(1),
                **kw,
            )
        face = self.plate(self.px(w), self.px(h), self.px(radius), fill, edge)
        return self.shapes.create_image(self.px(x), self.px(y), anchor="nw", image=face, **kw)

    def label(self, x, y, value, size=14, color=INK, bold=False, anchor="w", **kw):
        self.shapes.create_text(
            self.px(x),
            self.px(y),
            text=value,
            font=self.font(size, bold),
            anchor=anchor,
            fill=color,
            **kw,
        )

    def line(self, *coords, color=LINE, width=1):
        self.shapes.create_line(
            *map(self.px, coords),
            fill=color,
            width=self.px(width),
            capstyle="round",
            joinstyle="round",
        )

    def action_at(self, event):
        for i, (x, y, w, h, _) in enumerate(self.actions):
            if self.px(x) <= event.x <= self.px(x + w) and self.px(y) <= event.y <= self.px(y + h):
                return i
        return -1

    def load_theme(self, name):
        self.theme = name if name in THEMES else "日落"
        self.accent, self.tint, self.secondary = THEMES[self.theme][:3]
        self.logo = ImageTk.PhotoImage(
            brand(self.accent).resize((self.px(36),) * 2, Image.Resampling.LANCZOS)
        )
        self.artwork = {}
        self.desk_key = None

    def switch_theme(self, name):
        if name == self.theme:
            return
        self.load_theme(name)
        self.redraw()
        try:
            PREFERENCE.parent.mkdir(parents=True, exist_ok=True)
            PREFERENCE.write_text(name, encoding="utf-8")
        except OSError:
            self.note("本次已切换配色，无法保存外观偏好。")

    @lru_cache(maxsize=128)
    def symbol(self, key, color, size):
        return ImageTk.PhotoImage(icon(key, color, self.px(size)))

    def glyph(self, key, x, y, color=GRAY, size=18, **kw):
        self.shapes.create_image(self.px(x), self.px(y), image=self.symbol(key, color, size), **kw)

    @lru_cache(maxsize=40)
    def typeface(self, size, bold):
        return tkfont.Font(self.root, font=self.font(size, bold))

    def fit_text(self, text, space, size=13, bold=False):
        value = str(text)
        face = self.typeface(size, bold)
        available = self.px(space)
        if face.measure(value) <= available:
            return value
        tail = value[-5:] if len(value) > 8 and space > 87 else ""
        lo, hi = 0, len(value) - len(tail)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if face.measure(value[:mid] + "…" + tail) <= available:
                lo = mid
            else:
                hi = mid - 1
        return value[:lo] + "…" + tail

    def hit(self, x, y, w, h, cmd, hint=""):
        if cmd and not self.busy:
            self.hints[len(self.actions)] = hint
            self.actions.append((x, y, w, h, cmd))

    def button(self, x, y, w, h, title, cmd, style="plain", size=13, symbol=None, hint=""):
        fill, edge, fg = {
            "primary": (self.accent, self.accent, WHITE),
            "muted": ("#EBEDF1", "#EBEDF1", "#898F9E"),
            "plain": (WHITE, "#D7DAE2", INK),
            "tint": (self.tint, self.tint, self.accent),
            "flat": ("", "", GRAY if cmd else "#AAAFBC"),
        }[style]
        if fill:
            self.box(x, y, w, h, fill, edge, 10)
        strong = style in ("tint", "primary")
        mid = x + w / 2
        if symbol:
            sz = 19 if h >= 38 else 16
            length = self.typeface(size, strong).measure(title) / self.ratio
            self.glyph(symbol, mid - (length + 7) / 2 if title else mid, y + h / 2, fg, sz)
            mid += (sz + 7) / 2
        if title:
            self.label(mid, y + h / 2 - 1, title, size, fg, strong, "center")
        self.hit(x, y, w, h, cmd, hint)

    def segment(self, x, y, w, items, active, cmd, h=40):
        self.box(x, y, w, h, "#F0F1F5", radius=10)
        width = (w - 6) / len(items)
        for i, (key, label) in enumerate(items):
            left = x + 3 + i * width
            on = key == active
            if on:
                self.box(left, y + 4, width, h - 6, "#DDE0E9", radius=8)
                self.box(left, y + 3, width, h - 7, WHITE, "#E1E3EA", 8)
            self.label(
                left + width / 2,
                y + h / 2 - 1,
                label,
                13,
                self.accent if on else GRAY,
                on,
                "center",
            )
            self.hit(left, y + 2, width, h - 4, lambda k=key: cmd(k))

    def clear_hover(self, event=None):
        self.shapes.delete("hover")
        self.hover_idx = -1
        if self.tip_timer:
            self.root.after_cancel(self.tip_timer)
            self.tip_timer = None

    def hover(self, event):
        i = self.action_at(event)
        if i == self.hover_idx:
            return
        self.clear_hover()
        self.hover_idx = i
        self.shapes.configure(cursor="hand2" if i >= 0 else "")
        if i < 0:
            return
        x, y, w, h, _ = self.actions[i]
        if w < self.w / 2:
            self.box(x, y, w, h, "", self.accent, 8, tags="hover")
        if hint := self.hints.get(i):

            def tip():
                self.tip_timer = None
                label = self.fit_text(hint, min(self.w - 60, 500), 12)
                width = self.typeface(12, False).measure(label) / self.ratio + 20
                cx = min(max(x + w / 2, 14 + width / 2), self.w - width / 2 - 14)
                cy = y - 20 if y >= 60 else y + h + 20
                self.box(cx - width / 2, cy - 14, width, 28, INK, radius=7, tags="hover")
                self.label(cx, cy - 1, label, 12, WHITE, False, "center", tags="hover")

            self.tip_timer = self.root.after(450, tip)

    def press(self, event):
        self.clear_hover()
        self.pressed = self.action_at(event)
        if self.pressed >= 0:
            x, y, w, h, _ = self.actions[self.pressed]
            if w < self.w / 2:
                self.box(x + 1, y + 1, w - 2, h - 2, "", self.accent, 7, tags="hover")

    def click(self, event):
        i = self.action_at(event)
        self.clear_hover()
        active, self.pressed = self.pressed, -1
        if i >= 0 and i == active:
            self.actions[i][-1]()

    def tab(self, e):
        if self.actions:
            delta = -1 if e.state & 1 else 1
            self.keypos = (
                self.keypos + delta if self.keypos >= 0 else (0 if delta > 0 else -1)
            ) % len(self.actions)
            self.shapes.delete("focus")
            x, y, w, h, _ = self.actions[self.keypos]
            self.box(x - 2, y - 2, w + 4, h + 4, "", self.accent, 8, tags="focus")
        return "break"

    def enter(self, e):
        if 0 <= self.keypos < len(self.actions):
            self.actions[self.keypos][-1]()
        return "break"

    @property
    def split_x(self):
        return self.w - min(356, max(306, round(self.w * 0.272)))

    def header(self):
        w = self.w
        self.box(-4, -4, w + 8, 74, WHITE, LINE, 1)
        self.shapes.create_image(self.px(41), self.px(35), image=self.logo)
        self.label(70, 34, "智能去水印", 20, INK, True)
        self.line(196, 22, 196, 48)
        for mode, title, symbol, x in [
            (False, "图片模式", "image", 219),
            (True, "PDF 模式", "pdf", 365),
        ]:
            n = len(self.files[mode])
            active = self.mode == mode
            color = self.accent if active else GRAY
            self.glyph(symbol, x + 15, 35, color, 20)
            self.label(x + 32, 34, title, 15, color, active)
            if n:
                self.box(x + 101, 24, 32, 21, self.tint if active else BG, radius=8)
                self.label(x + 117, 34, str(n) if n < 100 else "99+", 11, color, True, "center")
            if active:
                self.box(x + 2, 67, 130 if n else 96, 3, self.accent, radius=1.5)
            self.hit(x, 13, 136 if n else 104, 44, lambda k=mode: self.switch(k))
        self.label(w - 296, 34, "配色", 12, GRAY)
        for i, (name, theme) in enumerate(THEMES.items()):
            x = w - 249 + i * 32
            if name == self.theme:
                self.box(x - 12, 23, 24, 24, WHITE, theme[0], 12)
            self.box(x - 9, 26, 18, 18, theme[0], radius=9)
            if name == self.theme:
                self.glyph("check", x, 35, WHITE, 12)
            self.hit(x - 14, 20, 28, 30, lambda k=name: self.switch_theme(k), name)
        self.line(w - 157, 23, w - 157, 47)
        self.button(
            w - 135,
            17,
            113,
            36,
            "输出目录",
            self.set_folder,
            "plain",
            13,
            "folder",
            str(self.folder or "默认保存到原件旁的「处理结果」文件夹"),
        )

    def redraw(self):
        c = self.shapes
        self.clear_hover()
        c.delete("all")
        self.actions = []
        self.hints = {}
        self.keypos = self.pressed = -1
        w, h = self.w, self.h
        width = self.split_x
        if self.pg:
            self.workspace(width)
        else:
            self.stage.place_forget()
            self.empty(width)
        if self.job:
            self.queue_area(width)
        self.controls()
        self.header()
        self.box(-3, h - 38, w + 6, 44, "#FCFCFD", LINE, 1)
        self.glyph("local", 28, h - 19, self.secondary, 16)
        self.label(43, h - 20, "本地处理", 12, INK, True)
        self.line(109, h - 26, 109, h - 12)
        destination = str(self.folder) if self.folder else "原文件旁的「处理结果」文件夹"
        self.status_text(self.status or "保留原件，副本保存到" + destination)
        if self.busy:
            self.label(w - 22, h - 20, "处理中…", 13, self.accent, True, "e")
        elif self.job and self.job.output:
            self.glyph("arrow", w - 26, h - 19, self.accent, 16)
            self.label(w - 41, h - 20, "打开结果文件夹", 13, self.accent, True, "e")
            self.hit(w - 164, h - 35, 150, 31, lambda: os.startfile(self.job.output.parent))
        else:
            self.label(
                w - 22,
                h - 20,
                "Ctrl + Enter   导出" if self.job else "Ctrl + O   打开文件",
                12,
                GRAY,
                False,
                "e",
            )

    def status_text(self, value):
        self.shapes.delete("status")
        self.label(
            125, self.h - 20, self.fit_text(value, self.w - 300, 12), 12, GRAY, tags="status"
        )

    def empty(self, width):
        h = self.h - 108 - (124 if self.job else 0)
        cx, cy = width / 2, 70 + h / 2
        key = (width, h, self.theme)
        if self.desk_key != key:
            self.background = ImageTk.PhotoImage(
                desk(self.px(width), self.px(h), self.px(21), self.theme)
            )
            self.desk_key = key
        self.shapes.create_image(0, self.px(70), anchor="nw", image=self.background)
        if self.job and self.job.error:
            self.glyph("info", cx, cy - 95, "#B34829", 38)
            self.label(cx, cy - 45, "未能读取文件", 21, INK, True, "center")
            self.label(
                cx,
                cy + 8,
                self.fit_text(self.job.error, width * 2 - 225, 14),
                14,
                "#A74328",
                anchor="center",
                width=self.px(width - 96),
            )
            self.button(cx - 80, cy + 70, 160, 42, "移出队列", self.remove)
            return
        if self.mode not in self.artwork:
            self.artwork[self.mode] = ImageTk.PhotoImage(
                splash(self.mode, self.theme).resize(
                    (self.px(364), self.px(231)), Image.Resampling.LANCZOS
                )
            )
        self.shapes.create_image(self.px(cx), self.px(cy - 99), image=self.artwork[self.mode])
        if self.busy:
            self.label(cx, cy + 52, "正在识别水印…", 23, INK, True, "center")
            self.label(cx, cy + 99, "正在本机分析文件，请稍候", 14, GRAY, anchor="center")
            return
        self.label(
            cx,
            cy + 42,
            "将 PDF 拖到这里" if self.mode else "将图片拖到这里",
            26,
            INK,
            True,
            "center",
        )
        self.label(
            cx,
            cy + 86,
            "支持扫描件和原生 PDF，可批量处理"
            if self.mode
            else "支持 PNG、JPG、WebP、BMP 和 TIFF，可批量处理",
            14,
            GRAY,
            anchor="center",
        )
        self.button(
            cx - 156,
            cy + 126,
            157,
            46,
            "选择 PDF" if self.mode else "选择图片",
            self.select,
            "primary",
            15,
            "plus",
        )
        self.button(cx + 15, cy + 126, 141, 46, "选择文件夹", self.folder_in, "plain", 14, "folder")
        self.hit(12, 82, width - 24, h - 24, self.select)

    def controls(self):
        x, h = self.split_x, self.h
        w = self.w - x
        pad = 24 if w > 312 else 20
        l, r = x + pad, self.w - pad
        span = r - l
        # 窗口变矮时先收起段间留白，保留完整的导出区与画笔控件。
        scale = min(1.19, (h - 196) / 496)

        def y(n):
            return round(70 + n * scale)

        self.box(x, 70, w + 3, h - 104, WHITE, LINE, 1)
        self.glyph("filter", l + 10, y(31), self.secondary, 20)
        self.label(l + 29, y(31) - 1, "处理设置", 17, INK, True)
        self.button(
            r - 62,
            y(31) - 15,
            63,
            30,
            "重置",
            self.defaults,
            "flat",
            12,
            "reset",
            "恢复当前模式的默认参数，保留手动选区",
        )
        for row in [60, 201, 368]:
            self.line(l, y(row), r, y(row))
        self.label(l, y(89), "水印识别", 14, INK, True)
        self.segment(
            l,
            y(130) - 20,
            span,
            [("safe", "标准"), ("more", "增强"), ("off", "手动")],
            self.level,
            self.set_level,
        )
        pg = self.pg
        if pg and pg.marks:
            n = len(pg.selected(self.level))
            pending = len(pg.marks) - n
            self.box(l, y(173) - 16, span, 32, self.tint, radius=8)
            self.label(
                l + 10,
                y(173) - 1,
                f"已选 {n} 处" + (f"   ·   未选 {pending} 处" if pending else ""),
                12,
                self.accent,
                True,
            )
            self.label(r - 27, y(173) - 1, "查看", 12, self.accent, True, "e")
            self.glyph("right", r - 14, y(173), self.accent, 14)
            self.hit(l, y(173) - 16, span, 32, self.candidate_menu, "逐项确认本页候选")
        else:
            msg = (
                "未发现候选，可手动补选"
                if pg and (pg.scan or not self.mode)
                else "当前页未发现独立水印"
                if pg
                else "优先选择把握较大的水印"
                if self.level == "safe"
                else "复核半透明字和跨页重复内容"
                if self.level == "more" and self.mode
                else "加强识别半透明字、斜字和彩色角标"
                if self.level == "more"
                else "只处理手绘和手动勾选的范围"
            )
            self.label(l, y(173), msg, 12, GRAY)
        self.label(l, y(229), "手动修复", 14, INK, True)
        self.button(
            r - 62,
            y(229) - 15,
            63,
            30,
            "撤销",
            self.undo if pg and pg.edits else None,
            "flat",
            12,
            "undo",
            "撤销最后一次手绘  Ctrl + Z",
        )
        tools = [
            ("box", "框选", self.accent),
            ("brush", "画笔", self.secondary),
            ("protect", "保护", "#A8681C"),
        ]
        cell = (span - 18) / 3
        editable = not pg or not self.mode or bool(pg.scan)
        for index, (key, title, color) in enumerate(tools):
            a = l + index * (cell + 9)
            on = self.tool == key
            enabled = editable or key == "box"
            if not enabled:
                color = "#A3A8B4"
            self.box(
                a,
                y(286) - 32,
                cell,
                64,
                self.tint if on else "#FAFAFC",
                self.accent if on else LINE,
                10,
            )
            self.glyph(key, a + cell / 2, y(286) - 10, color, 21)
            self.label(
                a + cell / 2,
                y(286) + 14,
                title,
                13,
                self.accent if on else INK if enabled else GRAY,
                on,
                "center",
            )
            self.hit(
                a, y(286) - 32, cell, 64, (lambda k=key: self.pick_tool(k)) if enabled else None
            )
        if not editable:
            self.label(l, y(341), "文字页请在「查看」中选择水印对象", 12, GRAY)
        elif self.tool != "box":
            self.label(l, y(341), "画笔大小", 13, GRAY)
            self.button(
                r - 139,
                y(341) - 15,
                32,
                30,
                "",
                lambda: self.pen_by(-4),
                symbol="minus",
                hint="减小画笔",
            )
            self.label(r - 70, y(341), str(self.pen) + " px", 13, INK, True, "center")
            self.button(
                r - 32,
                y(341) - 15,
                32,
                30,
                "",
                lambda: self.pen_by(4),
                symbol="plus",
                hint="增大画笔",
            )
        else:
            self.label(
                l,
                y(341),
                "扫描页可框选，文字页可选对象" if self.mode else "拖动框选，单击候选框切换选中状态",
                12,
                GRAY,
            )
        if self.mode:
            self.label(l, y(396), "统一页面尺寸", 14, INK, True)
            self.box(
                r - 40, y(396) - 11, 40, 22, self.accent if self.resize else "#B9C0CE", radius=11
            )
            self.box(r - 19 if self.resize else r - 37, y(396) - 8, 16, 16, WHITE, radius=8)
            self.hit(l, y(396) - 16, span, 32, self.toggle_size)
            title = (
                PAPERS[self.paper][0]
                if self.paper in PAPERS
                else self.paper.replace("x", " × ") + " mm"
            )
            self.box(l, y(438) - 20, span, 40, WHITE, "#DBDEE6", 9)
            self.label(
                l + 13,
                y(438) - 1,
                self.fit_text(title if self.resize else "保留原尺寸", span - 56),
                13,
            )
            self.glyph("down", r - 19, y(438), GRAY, 15)
            self.hit(l, y(438) - 20, span, 40, self.menu)
            hint = "等比居中，空白处留边" if self.resize else "保留原页面尺寸与方向"
        else:
            self.label(l, y(396), "输出格式", 14, INK, True)
            self.segment(
                l,
                y(438) - 20,
                span,
                [(False, "PNG 无损"), (True, "原格式")],
                self.same,
                self.format,
            )
            hint = "JPEG 会重新压缩" if self.same else "保留原图分辨率和透明通道"
        self.label(l, y(478), hint, 12, GRAY)
        n = len(self.files[self.mode])
        self.button(
            l,
            h - 109,
            span,
            47,
            "正在处理…" if self.busy else (f"导出全部  ·  {n} 份" if n else "导出全部"),
            self.save if n else None,
            "primary" if n and not self.busy else "muted",
            15,
            "export",
            "导出当前模式下的全部文件  Ctrl + Enter",
        )

    def workspace(self, width):
        job = self.job
        bottom = self.h - 162
        self.box(-3, 70, width + 3, 59, WHITE, LINE, 1)
        self.segment(
            18,
            81,
            360,
            [(k, k) for k in ("标记", "原图", "效果", "对比", "改动区域")],
            self.view,
            self.set_view,
            37,
        )
        if job.pdf:
            self.button(
                width - 198,
                84,
                33,
                31,
                "",
                lambda: self.page_by(-1),
                "flat",
                symbol="left",
                hint="上一页",
            )
            self.label(
                width - 109, 99, f"{job.index + 1} / {len(job.pages)}", 13, INK, True, "center"
            )
            self.button(
                width - 53,
                84,
                33,
                31,
                "",
                lambda: self.page_by(1),
                "flat",
                symbol="right",
                hint="下一页",
            )
            self.hit(width - 165, 84, 112, 31, self.pages_menu, "跳转到指定页")
        elif job.dimensions:
            self.label(
                width - 22, 99, " × ".join(map(str, job.dimensions)) + " px", 13, GRAY, anchor="e"
            )
        self.stage.place(x=0, y=self.px(129), width=self.px(width), height=self.px(bottom - 173))
        self.box(-3, bottom - 44, width + 3, 44, WHITE, LINE, 1)
        cy = bottom - 22
        if self.view == "标记":
            for pos, title, color in [(24, "已选", BLUE), (101, "待确认", AMBER)]:
                self.box(pos, cy - 4, 8, 8, color, radius=3)
                self.label(pos + 15, cy - 1, title, 12, GRAY)
        else:
            tip = {
                "原图": "原始内容",
                "效果": "去水印预览 · 尚未调整纸张" if job.pdf else "去水印预览 · 编码前效果",
                "对比": "拖动分界线查看修复效果",
                "改动区域": self.stage.change_label,
            }[self.view]
            self.label(21, cy - 1, self.fit_text(tip, width - 358, 12), 12, GRAY)
        if self.pg.marks:
            self.button(
                width - 309,
                cy - 15,
                78,
                30,
                "定位",
                self.locate,
                "flat",
                12,
                "box",
                "放大到下一处水印候选",
            )
            self.line(width - 224, cy - 9, width - 224, cy + 9)
        self.button(
            width - 212,
            cy - 15,
            31,
            30,
            "",
            lambda: self.stage.zoom_by(0.8),
            "flat",
            symbol="minus",
            hint="缩小",
        )
        self.button(
            width - 111,
            cy - 15,
            31,
            30,
            "",
            lambda: self.stage.zoom_by(1.25),
            "flat",
            symbol="plus",
            hint="放大",
        )
        self.button(
            width - 78, cy - 15, 69, 30, "适应", self.fit, "flat", 12, "fit", "适应画布大小"
        )
        self.stage.draw()
        self.zoom_text()

    def zoom_text(self):
        self.shapes.delete("zoom")
        if self.pg:
            self.label(
                self.split_x - 146,
                self.h - 185,
                f"{self.stage.zoom:.0%}",
                12,
                GRAY,
                True,
                "center",
                tags="zoom",
            )

    def locate(self):
        if not self.pg or not self.pg.marks:
            return
        self.target = (self.target + 1) % len(self.pg.marks)
        mark = self.pg.marks[self.target]
        self.stage.focus_box(mark.box)
        self.note(
            f"第 {self.target + 1} / {len(self.pg.marks)} 处    {mark.title}"
            + ("    " + mark.warning if mark.warning else "")
        )

    def queue_area(self, width):
        y = self.h - 162
        files = self.files[self.mode]
        self.box(-3, y, width + 3, 125, WHITE, LINE, 1)
        self.glyph("queue", 30, y + 25, self.secondary, 18)
        self.label(47, y + 24, f"文件队列   {len(files)}", 14, INK, True)
        self.button(width - 320, y + 10, 76, 31, "添加", self.select, "flat", 13, "plus")
        self.button(width - 242, y + 10, 95, 31, "文件夹", self.folder_in, "flat", 13, "folder")
        self.line(width - 139, y + 17, width - 139, y + 33)
        self.button(
            width - 131,
            y + 10,
            57,
            31,
            "移除",
            self.remove,
            "flat",
            13,
            hint="移出所选文件，保留原件",
        )
        self.button(
            width - 72,
            y + 10,
            57,
            31,
            "清空",
            lambda: self.remove(True),
            "flat",
            13,
            hint="清空当前队列，保留原件",
        )
        slots = max(2, int((width - 80) / 228))
        pos = self.position[self.mode]
        start = max(0, min(len(files) - slots, pos - slots // 2))
        step = min(334, (width - 80) / slots)
        self.button(
            5,
            y + 59,
            28,
            40,
            "",
            (lambda: self.select_job(pos - 1)) if pos else None,
            "flat",
            symbol="left",
            hint="上一个文件",
        )
        self.button(
            width - 34,
            y + 59,
            28,
            40,
            "",
            (lambda: self.select_job(pos + 1)) if pos + 1 < len(files) else None,
            "flat",
            symbol="right",
            hint="下一个文件",
        )
        self.thumbs = []
        for i, j in enumerate(files[start : start + slots], start):
            x = 45 + (i - start) * step
            selected = i == pos
            self.box(
                x,
                y + 48,
                step - 10,
                62,
                self.tint if selected else "#F6F7F9",
                self.accent if selected else "#EFF0F3",
                10,
            )
            if j.thumb:
                small = ImageOps.fit(
                    j.thumb, (self.px(43), self.px(43)), method=Image.Resampling.LANCZOS
                )
                mask = Image.new("L", small.size)
                ImageDraw.Draw(mask).rounded_rectangle(
                    (0, 0, small.width - 1, small.height - 1), self.px(6), fill=255
                )
                small.putalpha(mask)
                self.thumbs.append(ImageTk.PhotoImage(small))
                self.shapes.create_image(self.px(x + 32), self.px(y + 79), image=self.thumbs[-1])
            else:
                self.glyph(
                    "info" if j.error else "pdf" if j.pdf else "image",
                    x + 31,
                    y + 78,
                    self.accent if j.error or j.pdf else self.secondary,
                    24,
                )
            self.label(
                x + 63, y + 67, self.fit_text(j.path.name, step - 86, 13, True), 13, INK, True
            )
            info = (
                f"{len(j.pages)} 页    ·    " if j.pdf else ""
            ) + f"{sum(len(p.active(self.level)) for p in j.pages)} 处已选"
            msg = j.error or j.result or info
            self.label(
                x + 63,
                y + 90,
                self.fit_text(msg, step - 86, 12),
                12,
                "#B43A29" if j.error else self.accent if selected else GRAY,
            )
            self.hit(
                x,
                y + 48,
                step - 10,
                62,
                lambda i=i: self.select_job(i),
                str(j.path) + "   ·   " + msg,
            )

    def custom(self):
        win = tk.Toplevel(self.root)
        win.title("自定义尺寸")
        win.transient(self.root)
        win.resizable(False, False)
        win.config(bg=WHITE, padx=self.px(20), pady=self.px(16))
        win.geometry(
            f"+{self.root.winfo_rootx() + self.px(145)}+{self.root.winfo_rooty() + self.px(150)}"
        )
        defaults = PAPERS[self.paper][1:] if self.paper in PAPERS else self.paper.split("x")
        entries = []
        for i, name in enumerate(["宽度（毫米）", "高度（毫米）"]):
            tk.Label(win, text=name, font=self.font(14), bg=WHITE, fg=INK).grid(
                row=i, column=0, pady=8
            )
            e = tk.Entry(win, width=12, font=self.font(15), relief="solid", borderwidth=1)
            e.insert(0, str(defaults[i] or (210, 297)[i]))
            e.grid(row=i, column=1, padx=8, pady=8)
            entries.append(e)

        def apply(event=None):
            try:
                key = "x".join(f"{float(e.get()):.2f}".rstrip("0").rstrip(".") for e in entries)
                paper_size(key, None)
            except ValueError:
                messagebox.showerror(
                    "尺寸无效", "宽和高请填写 10 至 3000 之间的毫米数。", parent=win
                )
                return
            win.destroy()
            self.choose(key)

        tk.Button(
            win,
            text="使用此尺寸",
            bg=self.accent,
            fg=WHITE,
            font=self.font(14),
            relief="flat",
            command=apply,
        ).grid(row=2, columnspan=2, sticky="ew", ipady=5, pady=8)
        win.bind("<Return>", apply)
        win.bind("<Escape>", lambda _: win.destroy())
        win.grab_set()
        entries[0].focus_set()

    def menu_list(self, entries):
        menu = tk.Menu(self.root, tearoff=False, font=self.font(14), bg=WHITE, fg=INK)
        for title, cmd in entries:
            menu.add_command(label=title, command=cmd)
        try:
            menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())
        finally:
            menu.grab_release()
            menu.destroy()

    def menu(self):
        self.menu_list(
            [
                (title + (f"   {w} × {h} mm" if w else ""), lambda k=k: self.choose(k))
                for k, (title, w, h) in PAPERS.items()
            ]
            + [("自定义宽高…", self.custom)]
        )

    def choose(self, key):
        self.resize, self.paper = True, key
        self.changed(all_jobs=True)

    def toggle_size(self):
        self.resize = not self.resize
        self.changed(all_jobs=True)

    def format(self, same):
        self.same = same
        self.changed(all_jobs=True)

    def candidate_menu(self):
        pg = self.pg
        if not pg:
            return
        entries = [
            ("本页全选", lambda: self.choose_marks(True)),
            ("本页全不选", lambda: self.choose_marks(False)),
        ]
        selected = {id(m) for m in pg.selected(self.level)}
        for i, m in enumerate(pg.marks):
            label = ("✓  " if id(m) in selected else "     ") + f"{i + 1}   {m.title}"
            if m.warning:
                label += f"  ·  {m.warning}"
            entries.append((label, lambda i=i: self.flip(i)))
        self.menu_list(entries)

    def choose_marks(self, on):
        for i in range(len(self.pg.marks)):
            self.pg.choose(i, on, self.level)
        self.changed()

    def pages_menu(self):
        self.menu_list(
            [
                (
                    f"第 {i + 1} 页    ·   已选 {len(pg.active(self.level))} 处",
                    lambda i=i: self.page_by(i - self.job.index),
                )
                for i, pg in enumerate(self.job.pages)
            ]
        )

    def note(self, text):
        self.status = text
        self.status_text(text)

    def changed(self, *, all_jobs=False):
        self.stage.after_image = None
        self.stage.layers.pop("after", None)
        self.stage.change_mask = None
        self.view = "标记"
        jobs = self.files[self.mode] if all_jobs else ([self.job] if self.job else [])
        for job in jobs:
            job.result = ""
            job.output = None
        self.status = "滚轮缩放，按住右键拖动。可在「效果」或「对比」中预览。" if self.pg else ""
        self.redraw()

    def pick_tool(self, key):
        self.tool = key
        self.view = "标记"
        self.redraw()
        if key == "protect":
            self.note("在需要保留的像素上涂抹橙色保护区。保护区仅对图片和扫描图生效。")

    def flip(self, i):
        m = self.pg.marks[i]
        on = any(v is m for v in self.pg.selected(self.level))
        self.pg.choose(i, not on, self.level)
        self.changed()

    def undo(self):
        if self.pg and self.pg.edits and not self.busy:
            self.pg.edits.pop()
            self.changed()

    def pen_by(self, n):
        self.pen = max(2, min(126, self.pen + n))
        self.redraw()

    def set_level(self, level):
        self.levels[self.mode] = level
        self.changed(all_jobs=True)
        self.note(
            {
                "more": "增强模式会复核半透明笔画和跨页重复内容。橙框仍需手动确认。",
                "safe": "只自动选择较可靠的水印，橙色框可逐项开启。",
                "off": "仅处理手绘和手动勾选的区域。手动勾选只影响当前页。",
            }[level]
        )

    def defaults(self):
        self.tool, self.pen = "box", 22
        if self.mode:
            self.resize, self.paper = False, "a4"
        else:
            self.same = False
        self.set_level("safe")

    def page_by(self, n):
        if not self.busy and self.pg:
            i = self.job.index + n
            if 0 <= i < len(self.job.pages):
                self.job.index = i
                self.load()

    def fit(self):
        self.stage.reset()
        self.stage.draw()
        self.zoom_text()

    def switch(self, mode):
        if self.mode != mode and not self.busy:
            self.mode = mode
            self.tool = "box"
            self.load()

    def select_job(self, index):
        if 0 <= index < len(self.files[self.mode]):
            self.position[self.mode] = index
            self.load()

    def remove(self, all_files=False):
        if self.busy:
            return
        files = self.files[self.mode]
        if all_files:
            files.clear()
        elif files:
            files.pop(self.position[self.mode])
        self.position[self.mode] = max(0, min(self.position[self.mode], len(files) - 1))
        self.load()

    def set_folder(self):
        def choose():
            name = filedialog.askdirectory(title="选择副本保存目录", mustexist=True)
            if name:
                self.folder = Path(name)
                self.status = f"副本保存到 {name}"
                self.redraw()

        def default():
            self.folder = None
            self.status = "副本保存到各原文件旁的「处理结果」文件夹"
            self.redraw()

        self.menu_list([("选择输出目录…", choose), ("使用原文件旁的「处理结果」", default)])

    def select(self):
        if self.busy:
            return
        formats = (
            [("PDF 文档", "*.pdf")]
            if self.mode
            else [("图片", " ".join("*" + ext for ext in sorted(IMAGES)))]
        )
        files = filedialog.askopenfilenames(
            title="添加 PDF" if self.mode else "添加图片", filetypes=formats
        )
        if files:
            self.add(files)

    def folder_in(self):
        path = filedialog.askdirectory(title="添加文件夹中的图片和 PDF")
        if path:
            self.add([path])

    def drop(self, event):
        if self.busy:
            return REFUSE_DROP
        self.add(self.root.tk.splitlist(event.data))
        return COPY

    def work(self, fn, done, status):
        if self.busy:
            return
        self.busy = True
        self.status = status
        self.redraw()

        def run():
            try:
                self.events.put(("ok", fn()))
            except Exception as ex:
                self.events.put(("error", str(ex) or type(ex).__name__))

        def poll():
            while not self.events.empty():
                event, data = self.events.get_nowait()
                if event == "progress":
                    self.note(data)
                    continue
                self.busy = False
                if event == "error":
                    self.status = "未完成  ·  " + data
                    self.view = "标记"
                    self.redraw()
                else:
                    done(data)
                return
            self.root.after(32, poll)

        threading.Thread(target=run, daemon=False).start()
        self.root.after(25, poll)

    def add(self, items, quick=False):
        try:
            files = paths(items)
        except OSError as e:
            self.note(str(e))
            return
        if self.busy:
            return
        existing = {j.path for jobs in self.files.values() for j in jobs}
        files = [f for f in files if f.resolve() not in existing]
        if not files:
            self.note("未找到新的受支持文件，或文件已在队列中")
            return
        first = files[0].suffix.lower() == ".pdf"

        def task():
            jobs = []
            for i, path in enumerate(files):

                def progress(n, total):
                    self.events.put(
                        (
                            "progress",
                            f"正在识别  {i + 1} / {len(files)}     第 {n} / {total} 页    {path.name}",
                        )
                    )

                progress(1, 1)
                j = inspect_file(path, progress, thumbnail=True)
                jobs.append(j)
            return jobs

        def done(jobs):
            self.mode = first
            self.position[first] = len(self.files[first])
            for j in jobs:
                self.files[j.pdf].append(j)
            if quick:
                self.save(jobs)
            else:
                picked = sum(len(p.active(self.levels[j.pdf])) for j in jobs for p in j.pages)
                msg = f"已加入 {len(jobs)} 份文件，选中 {picked} 处。"
                msg += (
                    "图片与 PDF 已按模式分开，分别导出。"
                    if len({j.pdf for j in jobs}) > 1
                    else "可点击标记调整，或在「对比」中检查结果。"
                )
                self.load(msg)

        self.work(task, done, "正在识别水印…")

    def load(self, msg=""):
        self.view = "标记"
        self.stage.before = self.stage.after_image = None
        self.stage.change_mask = None
        self.stage.reset()
        self.target = -1
        if self.mode and self.pg and not self.pg.scan:
            self.tool = "box"
        self.status = msg
        if not self.pg:
            self.redraw()
            return
        job = self.job

        def done(im):
            self.stage.before = im
            self.status = msg or job.result or "滚轮缩放，按住右键拖动，点击候选可切换选中状态。"
            if self.level != "off" and any(m.warning and m.on is None for m in self.pg.marks):
                self.status += "    可疑区域已保留，点「查看」复核。"
            self.redraw()

        self.work(lambda: preview(job, self.level), done, "正在读取预览…")

    def set_view(self, key):
        if not self.pg or self.busy:
            return
        if key not in ("效果", "对比", "改动区域") or self.stage.after_image is not None:
            self.view = key
            self.redraw()
            return

        def done(result):
            im, mask, count, total = result
            self.stage.after_image, self.stage.change_mask = im, mask
            kind = "页面渲染" if self.job.pdf else "原图"
            self.stage.change_label = (
                f"粉色为改动区域   ·   {kind} {count:,} 像素   ({count / total:.3%})"
            )
            self.view = key
            self.status = (
                "部分候选未通过质量检查，已保留原图区域。请点「查看」复核。"
                if self.level != "off" and any(m.warning and m.on is None for m in self.pg.marks)
                else "当前未选中水印"
                if not self.pg.active(self.level)
                else "预览仅展示水印修复，页面尺寸与文件编码在导出时应用。"
            )
            self.redraw()

        self.work(
            lambda: preview(self.job, self.level, True, changes=True), done, "正在计算修复效果…"
        )

    def save(self, subset=None):
        if self.busy:
            return
        jobs = subset or self.files[self.mode]
        if not jobs:
            return

        def task():
            results = []
            for i, j in enumerate(jobs):

                def progress(n, total):
                    self.events.put(
                        (
                            "progress",
                            f"正在导出  {i + 1} / {len(jobs)}     第 {n} / {total} 页    {j.path.name}",
                        )
                    )

                progress(1, 1)
                results.append(
                    export(
                        j,
                        self.levels[j.pdf],
                        self.paper if self.resize and j.pdf else None,
                        self.folder,
                        self.same,
                        progress,
                    )
                )
            return results

        def done(results):
            ok = bad = 0
            folders = set()
            for j, r in zip(jobs, results):
                j.result = r.summary()
                j.output = r.output
                if r.output:
                    ok += 1
                    folders.add(r.output.parent)
                bad += bool(r.error)
            msg = f"已导出 {ok} 份    ·    未改动 {len(jobs) - ok - bad} 份    ·    未完成 {bad} 份"
            review = sum(r.review for r in results)
            if review:
                msg += f"    {review} 处已保留，请点「查看」复核。"
            elif not ok and not bad:
                msg += "    请检查候选或手动补选。"
            if bad:
                msg += "    " + next(r.error for r in results if r.error)
            if len(folders) > 1:
                msg += "    文件分别保存到对应原目录。"
            if subset:
                self.load(msg)
            else:
                self.status = msg
                self.redraw()

        self.work(task, done, "正在写入副本…")

    def close(self):
        if not self.busy:
            self.root.destroy()
        else:
            self.note("正在处理，请等待当前任务完成后关闭窗口。")


def main():
    parser = ArgumentParser()
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--size")
    parser.add_argument("--size-only", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--more", action="store_true")
    parser.add_argument("--same-format", action="store_true")
    args = parser.parse_args()
    if args.batch:
        files = paths(args.inputs)
        if not files:
            return 2
        errors = 0
        for path in files:
            r = process(
                path,
                clean=not args.size_only,
                paper=args.size or ("a4" if args.size_only else None),
                output_dir=args.out,
                level="more" if args.more else "safe",
                same=args.same_format,
            )
            if sys.stdout:
                print(path.name, r.summary(), r.output or "")
            errors += bool(r.error)
        return int(errors > 0)
    ctypes.windll.user32.SetProcessDPIAware()
    root = TkinterDnD.Tk()
    Window(root, args)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

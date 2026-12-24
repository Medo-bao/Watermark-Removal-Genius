"""在 Windows x64 Python 3.12 中运行，依赖见 requirements.txt。"""

from pathlib import Path
import os
import sys
from art import brand
import PyInstaller.__main__ as pack

root = Path(__file__).resolve().parent
os.chdir(root)
work = root.parent / "tmp" / "build"
work.mkdir(exist_ok=True, parents=True)
site = Path(sys.prefix) / "Lib/site-packages"
turbo = next(site.glob("turbojpeg*.dll"))
dnd = site / "tkinterdnd2/tkdnd/win-x64"

brand().save(root / "app.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
pack.run(
    [
        "app.py",
        "--name",
        "智能去水印",
        "--onefile",
        "--windowed",
        "--noupx",
        "--icon",
        str(root / "app.ico"),
        "--noconfirm",
        "--clean",
        "--distpath",
        str(root.parent),
        "--workpath",
        str(work),
        "--specpath",
        str(work),
        "--add-data",
        f"{root / 'patterns'};patterns",
        "--add-data",
        f"{root / 'app.ico'};.",
        "--add-data",
        f"{dnd};tkinterdnd2/tkdnd/win-x64",
        "--add-binary",
        f"{turbo};.",
        "--add-binary",
        f"{site / 'pikepdf.libs'}/*.dll;pikepdf.libs",
        "--exclude-module",
        "unittest",
        "--exclude-module",
        "PIL.ImageQt",
        "--collect-data",
        "pypdfium2_raw",
        "--add-binary",
        f"{site / 'pypdfium2_raw/pdfium.dll'};pypdfium2_raw",
        "--log-level",
        "WARN",
    ]
)

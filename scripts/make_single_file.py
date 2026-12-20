"""Pack the dashboard's front page, its data and small copies of the videos into one HTML file that opens with a double-click.

  python -I scripts/make_single_file.py OUT.html VIDEO_FOLDER      VIDEO_FOLDER holds <video>.mp4; a missing one is left out
"""
import base64
import re
import sys
from pathlib import Path

DASH = Path(__file__).resolve().parents[1] / "dashboard"
out, videos = Path(sys.argv[1]), Path(sys.argv[2])
page = (DASH / "index.html").read_text()
inline = lambda f: "<script>" + (DASH / f).read_text().replace("</script", "<\\/script") + "</script>"
packed = {p.stem: base64.b64encode(p.read_bytes()).decode() for p in sorted(videos.glob("??.mp4"))}
data = "".join(inline(f"data/{p.name}") for p in sorted((DASH / "data").glob("??.js")))
data += "<script>window.LIFTLOG_PACKED = {" + ",".join(f'"{k}":"{v}"' for k, v in packed.items()) + "};</script>"
page = page.replace('<script src="overview.js"></script>', data + '<script src="overview.js"></script>')
page = re.sub(r'<script src="([^"]+)"></script>', lambda m: inline(m.group(1)), page)
page = page.replace('href="details.html"', 'href="https://github.com/William-sqrx/lift-log#does-it-work"')
out.write_text(page)
print(out, round(out.stat().st_size / 1e6, 1), "MB, videos:", " ".join(packed))

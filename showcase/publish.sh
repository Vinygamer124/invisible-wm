#!/usr/bin/env bash
# Đưa video lên Release, ảnh động xem trước lên nhánh "media" (ghi đè, không phình lịch sử), rồi gắn vào README.
set -euo pipefail
V=showcase/showcase.mp4
T=$(mktemp -d)
ffmpeg -v error -y -t 60 -i "$V" -vf "setpts=0.5*PTS,fps=8,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$T/preview.gif"

gh release view showcase >/dev/null 2>&1 || gh release create showcase --title Showcase --notes "Video giới thiệu" --latest=false
gh release upload showcase "$V" --clobber

git init -q "$T/m"
cp "$T/preview.gif" "$T/m/"
AUTH=$(git config --get http.https://github.com/.extraheader || true)
git -C "$T/m" add preview.gif
git -C "$T/m" -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm "preview"
git -C "$T/m" -c "http.https://github.com/.extraheader=$AUTH" push -qf "https://github.com/$GITHUB_REPOSITORY.git" HEAD:media

python - <<'PY'
import os, re, time
repo = os.environ["GITHUB_REPOSITORY"]
a, b = "<!--SHOWCASE-->", "<!--/SHOWCASE-->"
block = (f"{a}\n## Showcase\n"
         f"[![Showcase](https://github.com/{repo}/blob/media/preview.gif?raw=true&t={int(time.time())})]"
         f"(https://github.com/{repo}/releases/download/showcase/showcase.mp4)\n\n"
         f"▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.\n{b}")
s = open("README.md", encoding="utf-8").read()
if a in s:
    s = re.sub(f"{a}.*?{b}", lambda _: block, s, flags=re.S)
else:
    s = s.replace("<!--REPORT-->", block + "\n\n<!--REPORT-->") if "<!--REPORT-->" in s else s + "\n" + block + "\n"
open("README.md", "w", encoding="utf-8").write(s)
PY

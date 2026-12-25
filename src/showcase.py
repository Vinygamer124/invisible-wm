"""Dựng video showcase (1080p) từ kết quả NHÚNG và ĐỌC thật của model hiện tại.
  python -m src.showcase --models export --key "khoá"
Đặt ảnh/video/âm thanh của bạn vào showcase/media/ (music.mp3 = nhạc nền riêng).
Thiếu loại nào thì lấy từ data/."""
import argparse, io, random, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import wm
from . import key as K

W, H, FPS, SR = 1920, 1080, 30, 48000
BLACK, WHITE, GREY, GREEN, RED, BLUE = (0, 0, 0), (245, 245, 247), (134, 134, 139), (48, 209, 88), (255, 69, 58), (41, 151, 255)
VID = {".mp4", ".mov", ".mkv", ".webm"}

# ---------- vẽ ----------
FONTS = {}
def font(size, bold=False):
    if (size, bold) not in FONTS:
        names = ["Inter-SemiBold", "DejaVuSans-Bold"] if bold else ["Inter-Regular", "DejaVuSans"]
        found = [p for n in names for p in sorted(Path("/usr/share/fonts").rglob(n + ".[ot]tf"))]
        FONTS[size, bold] = ImageFont.truetype(str(found[0]), size) if found else ImageFont.load_default(size)
    return FONTS[size, bold]

def ease(x):
    return 1 - (1 - min(max(x, 0.0), 1.0)) ** 3

def mix(c, a):
    return tuple(int(v * a) for v in c)

def text(f, s, y, size, t=9, delay=0, color=WHITE, bold=False, x=W // 2):
    """Chữ hiện dần + trượt lên (trên nền đen)."""
    a = ease((t - delay) / .7)
    if a > 0:
        ImageDraw.Draw(f).text((x, y + (1 - a) * 40), s, font=font(size, bold), fill=mix(color, a), anchor="mm")

def paste(f, im, cx, cy, a=1.0, scale=1.0, radius=28):
    if a <= 0: return
    if scale != 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius, fill=int(255 * min(a, 1)))
    f.paste(im, (round(cx - im.width / 2), round(cy - im.height / 2)), mask)

def cover(im, w, h):
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))

def mark(ok):
    return ("Đọc được", GREEN) if ok else ("Không đọc được", RED)

# ---------- đo thật ----------
def read_image(M, key, uid, a):
    for v in wm.frame_logits(M, a, tta=True):
        r = K.decode(key, v)
        if r and r[0] == uid: return True
    return False

def read_audio(M, key, uid, x16):
    r = wm.detect_audio_array(M, key, x16.astype(np.float32))
    return bool(r and r[0] == uid)

def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")

def tilt(im, deg, vertical=False):
    """Nghiêng phối cảnh thật (góc trống màu đen). vertical=True: ngả trước/sau."""
    if vertical:
        return tilt(im.transpose(Image.TRANSPOSE), deg).transpose(Image.TRANSPOSE)
    w, h = im.size
    c, k = np.cos(np.radians(deg)), np.sin(np.radians(deg)) / 2
    N = np.array([[2 / w, 0, -1], [0, 2 / h, -1], [0, 0, 1]])
    M = np.linalg.inv(N) @ np.array([[c, 0, 0], [0, 1, 0], [-k, 0, 1]]) @ N
    M /= M[2, 2]
    return im.transform((w, h), Image.PERSPECTIVE, tuple(M.ravel()[:8]), Image.BICUBIC)

def image_attacks(im):
    w, h = im.size
    return [("Nén JPEG 50", jpeg(im, 50)),
            ("Thu nhỏ 50%", im.resize((w // 2, h // 2), Image.BILINEAR)),
            ("Tăng sáng 20%", im.point(lambda v: min(255, int(v * 1.2)))),
            ("Cắt 10% viền", im.crop((w // 20, h // 20, w - w // 20, h - h // 20))),
            ("Đen trắng", im.convert("L").convert("RGB")),
            ("Xoay 90°", im.rotate(90, expand=True)),
            ("Nghiêng 3D ngang", tilt(im, 20)),
            ("Nghiêng 3D dọc", tilt(im, 20, True))]

def mp3(x16):
    with tempfile.TemporaryDirectory() as d:
        wm.ff("-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-", "-b:a", "64k", f"{d}/a.mp3",
              input=x16.astype(np.float32).tobytes())
        return wm.load_audio(f"{d}/a.mp3", 16000, 1)[:, 0]

# ---------- nguồn ----------
def media(folder, exts):
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in exts and p.stem != "music")

def get_images(folder, n=50):
    files = media(folder, wm.IMG)
    if len(files) < n:
        pool = sorted(Path("data/images").glob("*.jpg"))
        files += random.Random(7).sample(pool, min(n - len(files), len(pool)))
    out = []
    for p in files[:n]:
        im = Image.open(p).convert("RGB"); im.thumbnail((1600, 1600)); out.append(im)
    return out

def get_videos(folder, images, n=5):
    """Trả về [(nhãn, khung 960x540, âm thanh 48k stereo hoặc None)]."""
    out = []
    for p in media(folder, VID)[:n]:
        raw = wm.ff("-i", str(p), "-t", "4", "-vf",
                    f"fps={FPS},scale=960:540:force_original_aspect_ratio=increase,crop=960:540",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        au = None
        if any(s["codec_type"] == "audio" for s in wm.probe(str(p))):
            au = wm.load_audio(str(p), SR, 2)[:4 * SR]
        out.append((p.name, np.frombuffer(raw, np.uint8).reshape(-1, 540, 960, 3), au))
    k = 0
    while len(out) < n:  # thiếu video: tạo từ ảnh (mỗi video một ảnh, một kiểu lia máy) và ghi rõ trên màn hình
        base = cover(images[(3 + 7 * k) % len(images)], 1152, 648)
        frames = []
        for i in range(4 * FPS):
            u = i / (4 * FPS)
            u = 1 - u if k % 2 else u
            x, y = int(192 * u), int(108 * (u if k % 3 else 1 - u))
            frames.append(np.asarray(base.crop((x, y, x + 960, y + 540))))
        k += 1
        out.append((f"Video {len(out) + 1} · tạo từ ảnh tĩnh", np.stack(frames), None))
    return out

def get_audios(folder, n=10):
    out = [(p.name, wm.load_audio(str(p), SR, 2)[:3 * SR]) for p in media(folder, wm.AUD)[:n]]
    sources = [(name, np.load(f, mmap_mode="r")) for name, f in
               (("Giọng nói", "data/speech.npy"), ("Âm thanh môi trường", "data/other.npy")) if Path(f).exists()]
    k = 0
    while sources and len(out) < n:
        name, data = sources[k % len(sources)]
        at = (k // len(sources) * 137) % max(1, len(data) - 3)
        x = data[at:at + 3].reshape(-1).astype(np.float32) / 32768
        y = wm.resample(x, 16000, SR)
        out.append((f"{name} {k // len(sources) + 1}", np.stack([y, y], 1)))
        k += 1
    return out

# ---------- nhạc nền tự tổng hợp (không vướng bản quyền) ----------
def make_music(sec):
    n = int(sec * SR)
    out, beat = np.zeros(n, np.float32), 60 / 100
    chords = [(57, 60, 64, 71), (53, 57, 60, 67), (48, 55, 64, 71), (55, 59, 62, 69)]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    def add(at, sig):
        s = int(at * SR)
        if s < n: out[s:s + len(sig)] += sig[:n - s]
    def tone(f, dur, decay, amp, attack=.005):
        t = np.arange(int(dur * SR)) / SR
        env = np.minimum(t / attack, 1) * np.exp(-t * decay) * np.minimum((dur - t) / .05, 1)
        return (amp * env * np.sin(2 * np.pi * f * t)).astype(np.float32)
    rng = np.random.default_rng(0)
    for i in range(int(sec / beat) + 1):
        at, c = i * beat, chords[(i // 8) % 4]
        if i % 8 == 0:
            for m in c: add(at, tone(hz(m), 8 * beat, .25, .045, .6))
        for j in range(2):  # arpeggio
            add(at + j * beat / 2, tone(hz(c[(2 * i + j) % 4] + 12), .5, 8, .06))
        if i >= 8:
            t = np.arange(int(.3 * SR)) / SR
            add(at, (.22 * np.exp(-t * 14) * np.sin(2 * np.pi * (48 * t + 3 * (1 - np.exp(-t * 30))))).astype(np.float32))
            hat = np.diff(rng.standard_normal(2401)).astype(np.float32)
            add(at + beat / 2, hat * np.exp(-np.arange(2400) / 400).astype(np.float32) * .025)
    return np.stack([out, out], 1)

# ---------- cảnh ----------
def title(lines, sub="", dur=3.0):
    def draw(f, t):
        for i, s in enumerate(lines):
            text(f, s, 540 - 70 * (len(lines) - 1) + 140 * i - (40 if sub else 0), 120, t, i * .5, bold=True)
        if sub: text(f, sub, 540 + 80 * len(lines) + 20, 42, t, .8, GREY)
    return dur, draw, []

def wipe(a, b, psnr, label):
    a, b = cover(a, 1500, 760), cover(b, 1500, 760)
    def draw(f, t):
        x = int(1500 * ease((t - .8) / 2.4))
        im = a.copy(); im.paste(b.crop((0, 0, x, 760)), (0, 0))
        d = ImageDraw.Draw(im)
        if 0 < x < 1500: d.line((x, 0, x, 760), fill=WHITE, width=4)
        paste(f, im, 960, 500, ease(t / .6), .96 + .04 * ease(t / 4))
        text(f, label, 66, 48, t, bold=True)
        text(f, "Trái: đã nhúng · Phải: gốc", 940, 30, t, .5, GREY)
        text(f, f"PSNR {psnr:.1f} dB", 1010, 44, t, 3.0)
    return 4.8, draw, []

def diff(a, b):
    d = np.clip((np.asarray(b, np.float32) - np.asarray(a, np.float32)) * 20 + 128, 0, 255).astype(np.uint8)
    ims = [cover(x, 560, 620) for x in (a, b, Image.fromarray(d))]
    def draw(f, t):
        text(f, "Mắt thường khó thấy.", 130, 76, t, bold=True)
        for i, (im, s) in enumerate(zip(ims, ("Gốc", "Đã nhúng", "Sai khác ×20"))):
            a_ = ease((t - .3 - i * .6) / .7)
            paste(f, im, 360 + 600 * i, 570 + 60 * (1 - a_), a_)
            text(f, s, 940, 36, t, .5 + i * .6, GREY, x=360 + 600 * i)
    return 4.5, draw, []

def wall(items):
    cells = [(cover(im, 170, 170), ok) for im, ok in items]
    good = sum(ok for _, ok in cells)
    cols = 10
    rows = (len(cells) + cols - 1) // cols
    def draw(f, t):
        text(f, f"{len(cells)} ảnh. Đọc đúng {good}.", 80, 64, t, bold=True)
        for i, (im, ok) in enumerate(cells):
            a = ease((t - .2 - i * .04) / .5)
            cx, cy = 150 + 180 * (i % cols), 560 + 180 * (i // cols) - 90 * (rows - 1)
            paste(f, im, cx, cy, a, .85 + .15 * a, 20)
            if t > 1.8 + i * .04:
                d = ImageDraw.Draw(f); c = (cx + 58, cy + 58)
                d.ellipse((c[0] - 24, c[1] - 24, c[0] + 24, c[1] + 24), fill=GREEN if ok else RED)
                x, y = c
                lines = [[(x - 11, y), (x - 3, y + 8), (x + 12, y - 8)]] if ok else [[(x - 8, y - 8), (x + 8, y + 8)], [(x - 8, y + 8), (x + 8, y - 8)]]
                for pts in lines: d.line(pts, fill=BLACK, width=5, joint="curve")
    return 6.5, draw, []

def attacks(rows):
    ims = [(n, cover(im, 420, 290), ok) for n, im, ok in rows]
    good = sum(r[2] for r in ims)
    def draw(f, t):
        text(f, "Thử phá.", 90, 76, t, bold=True)
        for i, (name, im, ok) in enumerate(ims):
            a = ease((t - .3 - i * .35) / .6)
            cx, cy = 285 + 450 * (i % 4), 340 + 440 * (i // 4)
            paste(f, im, cx, cy + 50 * (1 - a), a)
            text(f, name, cy + 192, 32, t, .5 + i * .35, x=cx)
            text(f, mark(ok)[0], cy + 232, 28, t, 1.2 + i * .35, mark(ok)[1], x=cx)
        text(f, f"{good}/{len(ims)}", 90, 48, t, 3.5, BLUE, True, x=1730)
    return 6.0, draw, []

def video_scene(name, orig, marked, ok, sound):
    dur = len(orig) / FPS + 2
    def draw(f, t):
        i = min(int(t * FPS), len(orig) - 1)
        text(f, "Video cũng vậy.", 150, 76, t, bold=True)
        for k, (fr, s) in enumerate(((orig[i], "Gốc"), (marked[i], "Đã nhúng"))):
            paste(f, Image.fromarray(fr).resize((900, 506)), 500 + 920 * k, 530, ease(t / .6))
            text(f, s, 830, 36, t, .3, GREY, x=500 + 920 * k)
        text(f, mark(ok)[0], 930, 48, t, len(orig) / FPS, mark(ok)[1])
        text(f, name, 1010, 28, t, .5, GREY)
    return dur, draw, [] if sound is None else [(0.0, sound)]

def audio_scene(name, orig, marked, results):
    L = len(orig) / SR
    def bars(x):
        v = np.array([np.abs(c).max() if len(c) else 0 for c in np.array_split(x.mean(1), 150)])
        return v / (v.max() + 1e-6)
    waves = (bars(orig), bars(marked))
    def draw(f, t):
        d = ImageDraw.Draw(f)
        text(f, "Nghe thử.", 130, 76, t, bold=True)
        text(f, name, 220, 32, t, .3, GREY)
        for k, (v, label) in enumerate(zip(waves, ("Gốc", "Đã nhúng"))):
            y, start = 390 + 260 * k, .5 + k * (L + .4)
            p = (t - start) / L
            text(f, label, y - 115, 36, t, .2, WHITE if 0 <= p <= 1 else GREY)
            for i, h in enumerate(v):
                x = 210 + 10 * i
                h = max(3, h * 85 * ease((t - i * .004) / .6))
                d.rounded_rectangle((x, y - h, x + 5, y + h), 2, fill=BLUE if i / len(v) < p else (60, 60, 64))
        for i, (n, ok) in enumerate(results):
            x = 960 + int((i - (len(results) - 1) / 2) * 460)
            text(f, n, 890, 34, t, 2 * L + 1 + i * .4, x=x)
            text(f, mark(ok)[0], 940, 32, t, 2 * L + 1.3 + i * .4, mark(ok)[1], x=x)
    return 2 * L + 3.2, draw, [(.5, orig), (.9 + L, marked)]

def numbers(stats):
    def draw(f, t):
        for i, (val, total, label) in enumerate(stats):
            x = 960 + int((i - (len(stats) - 1) / 2) * 600)
            u = ease((t - .2 - i * .3) / 1.5)
            s = f"{val * u:.1f} dB" if total is None else f"{round(val * u)}/{total}"
            text(f, s, 500, 130, t, i * .3, BLUE, True, x)
            text(f, label, 640, 36, t, .3 + i * .3, GREY, x=x)
        text(f, "Đo trực tiếp bằng model hiện tại, trên các mẫu trong video.", 960, 28, t, 1.5, GREY)
    return 5.0, draw, []

def bento(cards):
    """Bảng tóm tắt dạng ô như cuối video giới thiệu sản phẩm."""
    def draw(f, t):
        text(f, "Tất cả trong một.", 110, 76, t, bold=True)
        for i, (big, small) in enumerate(cards):
            a = ease((t - .3 - i * .15) / .6)
            if a <= 0: continue
            x, y = 110 + 575 * (i % 3), 220 + 390 * (i // 3) + 50 * (1 - a)
            ImageDraw.Draw(f).rounded_rectangle((x, y, x + 550, y + 360), 40, fill=mix((29, 29, 31), a))
            text(f, big, y + 150, 92, t, .3 + i * .15, BLUE, True, x + 275)
            text(f, small, y + 260, 34, t, .4 + i * .15, GREY, x=x + 275)
    return 6.0, draw, []

# ---------- dựng ----------
def build_scenes(M, key, uid, folder, strength=1.0):
    bits = K.encode(key, uid)
    images = get_images(folder)
    if not images: raise SystemExit("Không có ảnh: thêm vào showcase/media/ hoặc chạy python -m src.data --only images")
    marked, oks, psnr = [], [], []
    for im in images:
        a = np.asarray(im)
        b = wm.embed_frame(M, a, bits, strength)
        marked.append(Image.fromarray(b)); oks.append(read_image(M, key, uid, b))
        psnr.append(10 * np.log10(255 ** 2 / max(np.mean((b.astype(np.float32) - a) ** 2), 1e-10)))
    S = [title(["Vô hình."], "Thuỷ vân cho ảnh, video và âm thanh.")]
    S.append(title(["Ảnh."], f"{len(images)} khung hình. Một chữ ký ẩn.", 2.5))
    for i in range(min(6, len(images))):
        S.append(wipe(images[i], marked[i], psnr[i], "Giữ nguyên vẻ đẹp."))
    S.append(diff(images[0], marked[0]))
    S.append(wall(list(zip(marked, oks))))
    S.append(attacks([(n, im, read_image(M, key, uid, np.asarray(im))) for n, im in image_attacks(marked[0])]))

    S.append(title(["Video."], "Từng khung hình đều mang dấu.", 2.5))
    v_ok = []
    for name, frames, sound in get_videos(folder, images):
        out = np.stack([wm.embed_frame(M, f, bits, strength) for f in frames])
        with tempfile.TemporaryDirectory() as d:  # đọc sau khi đã nén H.264
            wm.ff("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540", "-r", str(FPS), "-i", "-",
                  "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", f"{d}/v.mp4", input=out.tobytes())
            raw = wm.ff("-i", f"{d}/v.mp4", "-vf", "fps=4,scale=256:256:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        per = np.mean([wm.frame_logits(M, f, tta=True) for f in np.frombuffer(raw, np.uint8).reshape(-1, 256, 256, 3)], 0)
        ok = any((r := K.decode(key, v)) and r[0] == uid for v in per)
        v_ok.append(ok)
        if sound is not None:
            sound = wm.embed_audio_array(M, sound, SR, bits, strength)
        S.append(video_scene(name, frames, out, ok, sound))

    S.append(title(["Âm thanh."], "Nghe như cũ. Xác minh được.", 2.5))
    a_ok = []
    for name, x in get_audios(folder):
        y = wm.embed_audio_array(M, x, SR, bits, strength)
        low = wm.resample(y.mean(1), SR, 16000)
        noise = np.random.default_rng(1).standard_normal(len(low)) * low.std() * .1  # SNR 20 dB
        res = [("Bản đã nhúng", read_audio(M, key, uid, low)),
               ("Sau MP3 64 kbps", read_audio(M, key, uid, mp3(low))),
               ("Thêm nhiễu nền", read_audio(M, key, uid, low + noise))]
        a_ok.append(res[0][1])
        S.append(audio_scene(name, x, y, res))

    stats = [(sum(oks), len(oks), "ảnh đọc đúng ID"), (sum(v_ok), len(v_ok), "video đọc đúng ID")]
    if a_ok: stats.append((sum(a_ok), len(a_ok), "âm thanh đọc đúng ID"))
    S.append(numbers(stats))
    S.append(numbers([(float(np.mean(psnr)), None, "PSNR ảnh trung bình")]))
    S.append(bento([(f"{sum(oks)}/{len(oks)}", "ảnh đọc đúng"), (f"{sum(v_ok)}/{len(v_ok)}", "video đọc đúng"),
                    (f"{sum(a_ok)}/{len(a_ok)}", "âm thanh đọc đúng"), (f"{np.mean(psnr):.1f} dB", "PSNR trung bình"),
                    ("64 bit", "mỗi dấu ẩn"), ("1080p", "video giới thiệu")]))
    S.append(title(["Không thấy.", "Vẫn đọc được." if all(oks + v_ok + a_ok) else "Vẫn đang hoàn thiện."], dur=3.5))
    return S

def render(scenes, output, folder):
    total = sum(s[0] for s in scenes) + 1
    n = int(total * SR)
    voice, duck = np.zeros((n, 2), np.float32), np.ones(n, np.float32)
    at = 0.0
    for dur, _, sounds in scenes:
        for off, x in sounds:
            s = int((at + off) * SR); x = x[:n - s]
            voice[s:s + len(x)] += x
            duck[max(0, s - SR // 5):s + len(x) + SR // 5] = 0  # tắt nhạc để nghe A/B trung thực
        at += dur
    own = Path(folder) / "music.mp3"
    if own.exists():
        music = wm.load_audio(str(own), SR, 2)
        music = np.tile(music, (n // len(music) + 1, 1))[:n] * .6
    else:
        music = make_music(total)[:n]
        music = np.pad(music, ((0, n - len(music)), (0, 0)))
    duck = np.convolve(duck, np.ones(SR // 4, np.float32) / (SR // 4), "same") if n < 3_000_000 else \
        np.interp(np.arange(n), np.arange(0, n, 480), np.convolve(duck[::480], np.ones(25) / 25, "same"))
    fade = np.minimum(1, np.minimum(np.arange(n) / SR, (n - np.arange(n)) / (2 * SR)))
    mixed = np.clip(music * (duck * fade)[:, None] + voice, -1, 1).astype(np.float32)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        mixed.tofile(f"{d}/a.f32")
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", f"{d}/a.f32",
                                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", output], stdin=subprocess.PIPE)
        for dur, draw, _ in scenes:
            for i in range(round(dur * FPS)):
                t = i / FPS
                f = Image.new("RGB", (W, H), BLACK)
                draw(f, t)
                out = min(1, (dur - t) / .35)  # mờ dần khi chuyển cảnh
                if out < 1: f = f.point(lambda v: int(v * out))
                enc.stdin.write(f.tobytes())
        enc.stdin.close()
        if enc.wait(): raise SystemExit("ffmpeg lỗi")
    print("Đã dựng ->", output)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="export"); ap.add_argument("--precision", default="fp32")
    ap.add_argument("--key", default="showcase-demo-key"); ap.add_argument("--id", type=int, default=2026)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--media", default="showcase/media"); ap.add_argument("--out", default="showcase/showcase.mp4")
    a = ap.parse_args()
    M = wm.Models(a.models, a.precision)
    render(build_scenes(M, a.key or "showcase-demo-key", a.id, a.media, a.strength), a.out, a.media)

if __name__ == "__main__":
    main()

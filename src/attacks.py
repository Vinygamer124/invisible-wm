"""Tấn công ngẫu nhiên: chuỗi phép biến đổi với thứ tự + cường độ ngẫu nhiên (vô hạn tổ hợp).
Bandit: phép nào làm sai nhiều thì được chọn nhiều hơn. Codec thật dùng straight-through."""
import io, random, subprocess, math
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

U = random.uniform
def ste(x, y):
    return x + (y - x).detach()

# ---------- ẢNH ----------
def _warp(x, s, persp=False):
    B, _, H, W = x.shape
    th = torch.zeros(B, 3, 3, device=x.device)
    for i in range(B):
        a = U(-1, 1) * math.radians(30) * s
        z = U(1 - 0.35 * s, 1 + 0.2 * s)
        M = [[math.cos(a) * z, -math.sin(a) * z, U(-.15, .15) * s],
             [math.sin(a) * z, math.cos(a) * z, U(-.15, .15) * s],
             [U(-.12, .12) * s if persp else 0, U(-.12, .12) * s if persp else 0, 1]]
        th[i] = torch.tensor(M)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device),
                            torch.linspace(-1, 1, W, device=x.device), indexing="ij")
    g = torch.stack([xs, ys, torch.ones_like(xs)], -1).view(1, -1, 3) @ th.transpose(1, 2)
    g = (g[..., :2] / g[..., 2:]).view(B, H, W, 2)
    return F.grid_sample(x, g, padding_mode="reflection", align_corners=False)

def _blur(x, s):
    sig = U(0.3, 0.3 + 1.7 * s)
    t = torch.arange(-3, 4, device=x.device).float()
    k = torch.exp(-t ** 2 / (2 * sig ** 2)); k /= k.sum()
    c = x.shape[1]
    x = F.conv2d(x, k.view(1, 1, 1, 7).repeat(c, 1, 1, 1), padding=(0, 3), groups=c)
    return F.conv2d(x, k.view(1, 1, 7, 1).repeat(c, 1, 1, 1), padding=(3, 0), groups=c)

def _resize(x, s):
    H = x.shape[-1]
    h = int(H * U(1 - 0.65 * s, 1))
    y = F.interpolate(x, size=(h, h), mode="bilinear", align_corners=False)
    return F.interpolate(y, size=(H, H), mode=random.choice(["bilinear", "bicubic"]), align_corners=False)

def _noise(x, s):
    return x + torch.randn_like(x) * U(0, 0.08 * s)

def _color(x, s):
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * U(1 - .7 * s, 1 + .7 * s)
    x = (x - .5) * U(1 - .4 * s, 1 + .4 * s) + .5 + U(-.2, .2) * s
    return x.clamp(1e-4, 1) ** U(1 - .4 * s, 1 + .6 * s)

def _erase(x, s):
    B, C, H, W = x.shape
    m = torch.ones_like(x)
    for i in range(B):
        for _ in range(random.randint(1, 4)):
            h, w = int(H * U(.05, .25 * s + .06)), int(W * U(.05, .25 * s + .06))
            y, z = random.randrange(H - h), random.randrange(W - w)
            m[i, :, y:y + h, z:z + w] = 0
    return x * m + (1 - m) * torch.rand(B, C, 1, 1, device=x.device)

def _moire(x, s):
    H, W = x.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    a, f = U(0, math.pi), U(0.3, 2.5)
    return x + U(0, .06 * s) * torch.sin(f * (xs * math.cos(a) + ys * math.sin(a)))

def _codec_img(x, s):
    out = []
    fmt = random.choice(["JPEG", "WEBP"])
    q = int(U(95 - 70 * s, 98))
    for im in x.detach().clamp(0, 1).cpu():
        buf = io.BytesIO()
        Image.fromarray((im.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(buf, fmt, quality=q)
        out.append(torch.from_numpy(np.array(Image.open(buf).convert("RGB"), np.float32) / 255).permute(2, 0, 1))
    return ste(x, torch.stack(out).to(x.device))

def _codec_video(x, s):
    B, _, H, W = x.shape
    raw = (x.detach().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8).tobytes()
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", "25", "-i", "-", "-c:v", random.choice(["libx264", "libx265"]),
                          "-preset", "veryfast", "-crf", str(int(U(20, 20 + 18 * s))), "-pix_fmt", "yuv420p",
                          "-f", "matroska", "-"], input=raw, capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, np.uint8)[:B * H * W * 3].reshape(B, H, W, 3).copy()
    return ste(x, torch.from_numpy(y).permute(0, 3, 1, 2).float().to(x.device) / 255)

IMAGE_OPS = {
    "rotate_crop": _warp, "perspective": lambda x, s: _warp(x, s, True), "blur": _blur,
    "resize": _resize, "noise": _noise, "color": _color, "erase": _erase, "moire": _moire,
    "flip": lambda x, s: x.flip(-1) if random.random() < .5 * s else x,
    "median_sharp": lambda x, s: x + U(-1, 1.5) * s * (x - F.avg_pool2d(x, 3, 1, 1)),
    "jpeg_webp": _codec_img, "h264_h265": _codec_video,
}

from .attacks_extra import IMAGE_EXTRA, AUDIO_EXTRA
IMAGE_OPS.update(IMAGE_EXTRA)

# ---------- ÂM THANH (B, L) ----------
def _fir(x, ir):
    n = x.shape[-1] + ir.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(ir, n), n)[..., :x.shape[-1]]

def _filter(x, s):
    X = torch.fft.rfft(x)
    f = torch.linspace(0, 8000, X.shape[-1], device=x.device)
    lo, hi = U(20, 20 + 380 * s), U(8000 - 4500 * s, 8000)
    g = torch.sigmoid((f - lo) / 30) * torch.sigmoid((hi - f) / 100)
    eq = F.interpolate(torch.randn(1, 1, 12, device=x.device), size=f.shape[0], mode="linear")[0, 0]
    return torch.fft.irfft(X * g * 10 ** (eq * 6 * s / 20), x.shape[-1])

def _stretch(x, s):
    L = x.shape[-1]
    y = F.interpolate(x[:, None], scale_factor=1 + U(-.02, .02) * s, mode="linear", align_corners=False)[:, 0]
    return y[:, :L] if y.shape[-1] >= L else F.pad(y, (0, L - y.shape[-1]))

def _resample(x, s):
    L = x.shape[-1]
    y = F.interpolate(x[:, None], size=int(L * U(1 - .5 * s, 1)), mode="linear", align_corners=False)
    return F.interpolate(y, size=L, mode="linear", align_corners=False)[:, 0]

def _codec_audio(x, s):
    codec, fmt = random.choice([("libmp3lame", "mp3"), ("aac", "adts"), ("libopus", "ogg")])
    br = f"{int(U(128 - 104 * s, 128))}k"
    out = []
    for a in x.detach().cpu().numpy():
        enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-",
                              "-c:a", codec, "-b:a", br, "-f", fmt, "-"],
                             input=a.astype(np.float32).tobytes(), capture_output=True, check=True).stdout
        dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                             input=enc, capture_output=True, check=True).stdout
        y = np.frombuffer(dec, np.float32)[:len(a)]
        out.append(np.pad(y, (0, len(a) - len(y))))
    return ste(x, torch.from_numpy(np.stack(out)).to(x.device))

class AudioBank:
    def __init__(self, noise=None, rir=None):
        self.noise, self.rir = noise, rir

    def _add_noise(self, x, s):
        if self.noise is None or random.random() < .3:
            n = torch.randn_like(x)
        else:
            idx = np.random.randint(0, len(self.noise), len(x))
            n = torch.from_numpy(self.noise[idx].astype(np.float32) / 32768).to(x.device)
        snr = U(40 - 30 * s, 45)
        g = x.pow(2).mean(-1, True).sqrt() / (n.pow(2).mean(-1, True).sqrt() + 1e-6) * 10 ** (-snr / 20)
        return x + n * g

    def _room(self, x, s):
        if self.rir is not None and random.random() < .7:
            ir = torch.from_numpy(self.rir[random.randrange(len(self.rir))].astype(np.float32)).to(x.device)
        else:
            t = torch.arange(4000, device=x.device) / 16000
            ir = torch.randn(4000, device=x.device) * torch.exp(-t / U(.02, .12)) * .2
        ir = ir / (ir.abs().max() + 1e-6)
        ir = ir * s * .6
        ir[0] = 1
        y = _fir(x, ir)
        return y * (x.norm(dim=-1, keepdim=True) / (y.norm(dim=-1, keepdim=True) + 1e-6))

    def ops(self):
        return {
            "gain": lambda x, s: x * 10 ** (U(-12, 6) * s / 20),
            "noise": self._add_noise, "room": self._room, "filter": _filter,
            "stretch": _stretch, "resample": _resample,
            "shift": lambda x, s: torch.roll(x, random.randint(-int(1600 * s), int(1600 * s)), -1),
            "clip": lambda x, s: torch.tanh(x * (1 + 3 * s * random.random())) / (1 + 1.5 * s * random.random()),
            "quantize": lambda x, s: ste(x, torch.round(x * 2 ** (12 - int(5 * s))) / 2 ** (12 - int(5 * s))),
            "codec": _codec_audio, **AUDIO_EXTRA,
        }

# ---------- Bộ chọn tự động ----------
class Bandit:
    def __init__(self, ops, state=None):
        self.ops = ops
        self.err = {k: (state or {}).get(k, 0.25) for k in list(ops) + ["learned"]}

    def apply(self, x, strength, attacker):
        if strength <= 0:
            return x, []
        names = list(self.err)
        w = [0.05 + self.err[n] for n in names]
        k = random.randint(1, 1 + int(round(3 * strength)))
        used = []
        for n in random.choices(names, weights=w, k=k):
            x = attacker(x, strength) if n == "learned" else self.ops[n](x, strength)
            used.append(n)
        return x, used

    def update(self, used, ber):
        for n in used:
            self.err[n] = 0.95 * self.err[n] + 0.05 * ber

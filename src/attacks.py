"""Tấn công ngẫu nhiên: chuỗi phép biến đổi với thứ tự + cường độ ngẫu nhiên (vô hạn tổ hợp).
Bandit: phép nào làm sai nhiều thì được chọn nhiều hơn. Codec thật dùng straight-through."""
import io, random, subprocess, math
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from .models import warp

U = random.uniform
def ste(x, y):
    return x + (y - x).detach()

# ---------- ẢNH ----------
def _warp(x, s, persp=False, ret=False):
    B = x.shape[0]
    th = torch.zeros(B, 3, 3, device=x.device)
    for i in range(B):
        a = U(-1, 1) * math.radians(30) * s
        z = U(1 - 0.35 * s, 1 + 0.2 * s)
        M = [[math.cos(a) * z, -math.sin(a) * z, U(-.15, .15) * s],
             [math.sin(a) * z, math.cos(a) * z, U(-.15, .15) * s],
             [U(-.12, .12) * s if persp else 0, U(-.12, .12) * s if persp else 0, 1]]
        th[i] = torch.tensor(M)
    y = warp(x, th)
    return (y, th) if ret else y

def _tilt3d(x, s, ret=False):
    """Nghiêng 3D như công cụ Phối cảnh: xoay quanh trục dọc (yaw) và/hoặc trục ngang (pitch), tối đa 25 độ."""
    B, f = x.shape[0], 2.0
    th = torch.zeros(B, 3, 3, device=x.device)
    for i in range(B):
        mode = random.choice(["yaw", "pitch", "both"])
        ang = lambda: random.choice([-1, 1]) * math.radians(U(8, 25)) * s
        y, p = (ang() if mode != "pitch" else 0.0), (ang() if mode != "yaw" else 0.0)
        z = U(0.85, 1.05)  # công cụ chỉnh ảnh thường cắt/thu lại một chút
        Y = torch.tensor([[math.cos(y), 0, 0], [0, 1, 0], [-math.sin(y) / f, 0, 1]])
        P = torch.tensor([[1, 0, 0], [0, math.cos(p), 0], [0, -math.sin(p) / f, 1]])
        th[i] = (Y @ P @ torch.diag(torch.tensor([z, z, 1.0]))).to(x.device)
    out = warp(x, th, random.choice(["zeros", "reflection"]))  # góc trống: đen hoặc tự lấp
    return (out, th) if ret else out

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

_QT = torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]]).float()
_n = torch.arange(8).float()
_D = torch.cos((2 * _n[None] + 1) * _n[:, None] * math.pi / 16) * 0.5
_D[0] /= math.sqrt(2)

def _dct_proxy(x, s):
    """Xấp xỉ JPEG/H.264: YCbCr 4:2:0 + lượng tử hoá khối DCT 8x8 với làm tròn mềm."""
    B, C, H, W = x.shape
    q = U(15, 15 + 75 * max(s, 0.05))  # hệ số bước lượng tử, % bảng JPEG
    M = x.new_tensor([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
    t = F.pad(x, (0, (-W) % 16, 0, (-H) % 16), mode="replicate") * 255
    t = torch.einsum("ij,bjhw->bihw", M, t)
    D, Q = _D.to(x.device, x.dtype), (_QT.to(x.device, x.dtype) * q / 50).clamp(min=1)
    def code(p):
        b, c, h, w = p.shape
        k = p.reshape(b, c, h // 8, 8, w // 8, 8).permute(0, 1, 2, 4, 3, 5)
        k = D @ k @ D.T / Q
        k = k - torch.sin(2 * math.pi * k) / (2 * math.pi)
        k = D.T @ (k * Q) @ D
        return k.permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)
    y = code(t[:, :1] - 128) + 128
    uv = F.interpolate(code(F.avg_pool2d(t[:, 1:], 2)), scale_factor=2, mode="bilinear", align_corners=False)
    out = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(M), torch.cat([y, uv], 1)) / 255
    return out[..., :H, :W]

def _codec_img(x, s):
    out = []
    fmt = random.choice(["JPEG", "WEBP"])
    q = int(U(95 - 70 * s, 98))
    for im in x.detach().clamp(0, 1).cpu():
        buf = io.BytesIO()
        Image.fromarray((im.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(buf, fmt, quality=q)
        out.append(torch.from_numpy(np.array(Image.open(buf).convert("RGB"), np.float32) / 255).permute(2, 0, 1))
    return ste(_dct_proxy(x, s), torch.stack(out).to(x.device))

def _codec_video(x, s):
    B, _, H0, W0 = x.shape
    xp = F.pad(x.detach(), (0, W0 % 2, 0, H0 % 2), mode="replicate")  # yuv420p cần cạnh chẵn
    H, W = xp.shape[-2:]
    raw = (xp.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8).tobytes()
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", "25", "-i", "-", "-c:v", random.choice(["libx264", "libx265"]),
                          "-preset", "veryfast", "-crf", str(int(U(20, 20 + 18 * s))), "-pix_fmt", "yuv420p",
                          "-f", "matroska", "-"], input=raw, capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, np.uint8)[:B * H * W * 3].reshape(B, H, W, 3).copy()
    return ste(_dct_proxy(x, s), torch.from_numpy(y[:, :H0, :W0]).permute(0, 3, 1, 2).float().to(x.device) / 255)

IMAGE_OPS = {
    "rotate_crop": _warp, "perspective": lambda x, s: _warp(x, s, True), "tilt3d": _tilt3d, "blur": _blur,
    "resize": _resize, "noise": _noise, "color": _color, "erase": _erase, "moire": _moire,
    "flip": lambda x, s: x.flip(-1) if random.random() < .5 * s else x,
    "median_sharp": lambda x, s: x + U(-1, 1.5) * s * (x - F.avg_pool2d(x, 3, 1, 1)),
    "jpeg_webp": _codec_img, "h264_h265": _codec_video,
}

from .attacks_extra import IMAGE_EXTRA, AUDIO_EXTRA, IMAGE_NEW, _screen
IMAGE_OPS.update(IMAGE_EXTRA)
IMAGE_OPS["screen"] = _screen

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
        names = [n for n in self.err if n in self.ops or n == "learned"]
        w = [0.05 + self.err[n] for n in names]
        k = random.randint(1, 1 + int(round(3 * strength)))
        used = []
        for n in random.choices(names, weights=w, k=k):
            x = attacker(x, strength) if n == "learned" else self.ops[n](x, strength)
            used.append(n)
        return x, used

    def apply_groups(self, x, strength, attacker, op_s, focus, groups=4):
        """Chia batch thành nhóm, mỗi nhóm một chuỗi tấn công riêng; nhóm đầu luôn lấy từ `focus`.
        op_s: {tên kiểu mới: cường độ riêng}. Trả về (ảnh, [(tên, ber_slice)], theta, mask_theta)."""
        B = len(x)
        eye = torch.eye(3, device=x.device).repeat(B, 1, 1)
        if strength <= 0:
            return x, [], eye, torch.zeros(B, dtype=torch.bool, device=x.device)
        for n in op_s:
            self.err.setdefault(n, 0.25)
        base = [n for n in self.err if n in IMAGE_OPS or n == "learned"]
        pool = base + [n for n in op_s if op_s[n] > 0]
        out, used, ths, ok = [], [], [], []
        for gi, idx in enumerate(torch.arange(B).chunk(min(groups, B))):
            z = x[idx]
            T, known = eye[idx].clone(), True
            names = []
            if gi == 0 and focus:
                names.append(random.choices(focus, [0.05 + self.err.get(n, .25) for n in focus])[0])
                k = 1
            else:
                k = random.randint(1, 1 + int(round(2 * strength)))
                names += random.choices(pool, [0.05 + self.err[n] for n in pool], k=k)
            for n in names:
                if n == "learned":
                    z = attacker(z, strength)
                elif n in ("rotate_crop", "perspective"):
                    z, t = _warp(z, strength, n == "perspective", ret=True); T = T @ t
                elif n == "tilt3d":
                    z, t = _tilt3d(z, strength, ret=True); T = T @ t
                elif n == "screen":
                    z, t = _screen(z, strength, ret=True); T = T @ t
                elif n == "crop":
                    z, t = IMAGE_OPS[n](z, strength, ret=True); T = T @ t
                elif n in op_s:
                    z = IMAGE_NEW[n](z, op_s[n])
                    known &= n not in ("lens", "small_crop")
                else:
                    z = self.ops[n](z, strength)
                    known &= n != "flip"
            out.append(z); ths.append(T); ok += [known] * len(idx)
            used.append((names, slice(int(idx[0]), int(idx[-1]) + 1)))
        return torch.cat(out), used, torch.cat(ths), torch.tensor(ok, device=x.device)

    def update(self, used, ber):
        for n in used:
            self.err[n] = 0.95 * self.err.get(n, 0.25) + 0.05 * ber

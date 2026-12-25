"""Tấn công bổ sung DÙNG KHI TRAIN (vi phân được). Các tấn công chỉ để chấm nằm ở holdout.py, đừng chuyển sang đây."""
import random, math
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw

U = random.uniform
_taesd = None

def _regen(x, s):
    """Tái tạo ảnh qua autoencoder nhỏ TAESD (mô phỏng tấn công xoá bằng AI sinh ảnh)."""
    global _taesd
    if _taesd is None:
        from diffusers import AutoencoderTiny
        _taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").eval().requires_grad_(False)
    _taesd.to(x.device)
    z = _taesd.encode(x.clamp(0, 1) * 2 - 1).latents
    z = z + torch.randn_like(z) * U(0, 0.15 * s)
    y = (_taesd.decode(z).sample + 1) / 2
    a = U(0.5 * s, s)  # trộn theo cường độ để học dần
    return x + a * (y - x)

def _denoise(x, s):
    """Thêm nhiễu rồi khử nhiễu (làm mượt giữ cạnh)."""
    y = x + torch.randn_like(x) * U(0, 0.06 * s)
    B, C, H, W = y.shape
    p = F.unfold(F.pad(y, (2, 2, 2, 2), "reflect"), 5).view(B, C, 25, H, W)
    w = torch.exp(-((p - y[:, :, None]) ** 2).sum(1, keepdim=True) / (2 * (0.03 + 0.12 * s) ** 2))
    return (p * w).sum(2) / w.sum(2)

def _crop(x, s, ret=False, lo=0.35):
    """Cắt một phần rồi phóng to lại. ret=True trả thêm ma trận 3x3 của phép cắt."""
    B, _, H, W = x.shape
    r = U(1 - lo * s, 1)
    h, w = int(H * r), int(W * r)
    t, l = random.randint(0, H - h), random.randint(0, W - w)
    y = F.interpolate(x[..., t:t + h, l:l + w], size=(H, W), mode="bilinear", align_corners=False)
    if not ret:
        return y
    T = x.new_tensor([[w / W, 0, (2 * l + w) / W - 1], [0, h / H, (2 * t + h) / H - 1], [0, 0, 1]])
    return y, T.repeat(B, 1, 1)

def _mix(x, s):
    """Trộn với ảnh khác trong batch."""
    a = U(0, 0.3 * s)
    return (1 - a) * x + a * x.roll(1, 0)

def _posterize(x, s):
    n = 2 ** (7 - int(3 * s)) - 1
    return x + (torch.round(x.clamp(0, 1) * n) / n - x).detach()

def _screen(x, s, ret=False):
    """Chụp màn hình/chụp lại: nghiêng nhẹ + nhoè + moire + gamma + nhiễu + JPEG."""
    from .attacks import _warp, _blur, _moire, _noise, _codec_img
    y, T = _warp(x, 0.3 * s, True, ret=True)
    y = _moire(_blur(y, 0.3 * s), 0.6 * s).clamp(1e-4, 1) ** U(1 - .25 * s, 1 + .25 * s)
    y = _codec_img(_noise(y, 0.4 * s), 0.6 * s)
    return (y, T) if ret else y

# ---------- KIỂU MỚI (mở dần theo đợt, xem config.yaml -> curriculum) ----------
def _grid(x):
    H, W = x.shape[-2:]
    xs = (torch.arange(W, device=x.device, dtype=x.dtype) * 2 + 1) / W - 1
    ys = (torch.arange(H, device=x.device, dtype=x.dtype) * 2 + 1) / H - 1
    return torch.meshgrid(ys, xs, indexing="ij")

def _motion_blur(x, s):
    n = 3 + 2 * int(round(4 * s))  # 3..11 điểm ảnh
    a, c = U(0, math.pi), n // 2
    k = x.new_zeros(n, n)
    for t in range(-c, c + 1):
        k[int(round(c + t * math.sin(a))), int(round(c + t * math.cos(a)))] = 1
    k = (k / k.sum()).expand(x.shape[1], 1, n, n)
    return F.conv2d(F.pad(x, (c,) * 4, mode="replicate"), k, groups=x.shape[1])

def _lens(x, s):
    ys, xs = _grid(x)
    f = 1 + U(-.2, .2) * s * (xs ** 2 + ys ** 2)
    g = torch.stack([xs * f, ys * f], -1).expand(len(x), -1, -1, -1)
    return F.grid_sample(x, g, padding_mode="reflection", align_corners=False)

def _rot90(x, s):
    return torch.rot90(x, random.choice([1, 2, 3]), (2, 3))

def _vflip(x, s):
    return x.flip(-2)

def _gray(x, s):
    g = (x * x.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return x + s * (g.expand_as(x) - x)

def _hue(x, s):
    a = random.choice([-1, 1]) * U(0.3, 1) * math.pi * s
    T = x.new_tensor([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]])
    R = x.new_tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return torch.einsum("ij,bjhw->bihw", torch.linalg.inv(T) @ R @ T, x).clamp(0, 1)

def _channel_swap(x, s):
    p = random.choice([[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
    return x + s * (x[:, p] - x)

def _small_crop(x, s):
    return _crop(x, s, lo=0.55)  # giữ tối thiểu 45% mỗi cạnh

def _overlay(x, s):
    """Chèn chữ, sticker, viền."""
    B, _, H, W = x.shape
    out = []
    for i in range(B):
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        col = lambda: tuple(random.randrange(256) for _ in range(3)) + (255,)
        for _ in range(random.randint(1, 1 + int(3 * s))):  # chữ
            t = Image.new("RGBA", (64, 12), (0, 0, 0, 0))
            ImageDraw.Draw(t).text((0, 0), "".join(random.choices("ABCDEFGH123456 ", k=10)), fill=col())
            w = int(W * U(.2, .25 + .55 * s))
            t = t.resize((w, max(1, w * 12 // 64)), Image.NEAREST)
            im.alpha_composite(t, (random.randrange(max(1, W - w)), random.randrange(max(1, H - t.height))))
        for _ in range(random.randint(0, int(round(2 * s)))):  # sticker
            r = int(min(H, W) * U(.05, .05 + .12 * s))
            cx, cy = random.randrange(W), random.randrange(H)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col())
        b = int(min(H, W) * U(0, .08 * s))
        if b:
            d.rectangle((0, 0, W - 1, H - 1), outline=col(), width=b)
        out.append(torch.from_numpy(np.array(im, np.float32) / 255).permute(2, 0, 1))
    o = torch.stack(out).to(x.device)
    return x * (1 - o[:, 3:]) + o[:, :3] * o[:, 3:]

def _collage(x, s):
    """Ghép ô: chia lưới 3x3, thay vài ô bằng ô của ảnh khác (batch 1 ảnh: dùng bản lật)."""
    H, W = x.shape[-2:]
    other = x.roll(1, 0) if len(x) > 1 else x.flip(-1, -2)
    m = torch.zeros_like(x[:, :1])
    for c in random.sample(range(9), max(1, int(round(3 * s)))):
        r, k = divmod(c, 3)
        m[..., r * H // 3:(r + 1) * H // 3, k * W // 3:(k + 1) * W // 3] = 1
    return x * (1 - m) + other * m

def _salt_pepper(x, s):
    r = torch.rand_like(x[:, :1])
    p = U(.005, .005 + .035 * s)
    y = torch.where(r < p / 2, torch.zeros_like(x), x)
    return torch.where(r > 1 - p / 2, torch.ones_like(x), y)

def _vignette(x, s):
    ys, xs = _grid(x)
    return x * (1 - U(.3, 1) * s * .4 * (xs ** 2 + ys ** 2)).clamp(0, 1)

def _upscale_sharpen(x, s):
    H, W = x.shape[-2:]
    f = U(1.2, 1.2 + 0.8 * s)
    y = F.interpolate(x, size=(int(H * f), int(W * f)), mode="bicubic", align_corners=False)
    y = y + U(0.3, 0.3 + 1.7 * s) * (y - F.avg_pool2d(y, 3, 1, 1, count_include_pad=False))
    return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)

IMAGE_NEW = {
    "motion_blur": _motion_blur, "lens": _lens, "rot90": _rot90, "vflip": _vflip, "gray": _gray,
    "hue": _hue, "channel_swap": _channel_swap, "small_crop": _small_crop, "overlay": _overlay,
    "collage": _collage, "salt_pepper": _salt_pepper, "vignette": _vignette, "upscale_sharpen": _upscale_sharpen,
}

IMAGE_EXTRA = {"regen": _regen, "denoise": _denoise, "crop": _crop, "mix": _mix, "posterize": _posterize}

def _gate(x, s):
    """Khử nhiễu phổ: dìm các ô phổ yếu."""
    win = torch.hann_window(512, device=x.device)
    S = torch.stft(x, 512, 128, window=win, return_complex=True)
    mag = S.abs()
    thr = mag.median(-1, True).values * U(0, 2.0 * s)
    g = torch.sigmoid((mag - thr) / (thr * 0.2 + 1e-4))
    return torch.istft(S * g, 512, 128, window=win, length=x.shape[-1])

def _speed(x, s):
    """Đổi tốc độ kèm cao độ tới ±6%."""
    L = x.shape[-1]
    y = F.interpolate(x[:, None], size=int(L * (1 + U(-.06, .06) * s)), mode="linear", align_corners=False)[:, 0]
    return y[:, :L] if y.shape[-1] >= L else F.pad(y, (0, L - y.shape[-1]))

def _mask(x, s):
    """Xoá vài đoạn ngắn."""
    m = torch.ones_like(x)
    L = x.shape[-1]
    for _ in range(random.randint(1, 4)):
        n = int(L * U(0, 0.05 * s))
        t = random.randrange(L - n)
        m[..., t:t + n] = 0
    return x * m

def _echo(x, s):
    d = random.randint(400, 4000)
    return x + U(0, 0.5 * s) * F.pad(x[..., :-d], (d, 0))

AUDIO_EXTRA = {"gate": _gate, "speed": _speed, "mask": _mask, "echo": _echo}

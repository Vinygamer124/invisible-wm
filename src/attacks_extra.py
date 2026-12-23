"""Tấn công bổ sung DÙNG KHI TRAIN (vi phân được). Các tấn công chỉ để chấm nằm ở holdout.py, đừng chuyển sang đây."""
import random, math
import torch, torch.nn.functional as F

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

def _crop(x, s):
    """Cắt một phần rồi phóng to lại."""
    H, W = x.shape[-2:]
    r = U(1 - 0.35 * s, 1)
    h, w = int(H * r), int(W * r)
    t, l = random.randint(0, H - h), random.randint(0, W - w)
    return F.interpolate(x[..., t:t + h, l:l + w], size=(H, W), mode="bilinear", align_corners=False)

def _mix(x, s):
    """Trộn với ảnh khác trong batch."""
    a = U(0, 0.3 * s)
    return (1 - a) * x + a * x.roll(1, 0)

def _posterize(x, s):
    n = 2 ** (7 - int(3 * s)) - 1
    return x + (torch.round(x.clamp(0, 1) * n) / n - x).detach()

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

import torch, torch.nn as nn, torch.nn.functional as F

def block(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, d, d), nn.GroupNorm(8, o), nn.SiLU())

class ImageEncoder(nn.Module):
    def __init__(self, nbits=64, c=32, strength=0.04):
        super().__init__()
        self.strength = strength
        # tin được lặp đều ở MỌI vị trí, để thuỷ vân không thể học cách dồn vào một góc cố định
        self.d1 = block(3 + nbits, c)
        self.d2 = block(c, c * 2, 2)
        self.d3 = block(c * 2, c * 4, 2)
        self.mid = block(c * 4 + nbits, c * 4)
        self.u2 = block(c * 6, c * 2)
        self.u1 = block(c * 3, c)
        self.out = nn.Conv2d(c + nbits, 3, 3, 1, 1)
        # sóng mang: mỗi bit một hoạ tiết 32x32 học được, lát kín ảnh (vùng nào cũng mang đủ tin).
        # Tin lặp dạng hằng số ở trên chỉ tạo ra lệch màu đều, bộ giải mã không đọc được.
        self.carrier = nn.Parameter(torch.randn(nbits, 3, 32, 32) * 0.15)
        # mix: 0 = cách tạo phần dư của bản cũ, 1 = mặt nạ mới + giảm sắc độ. Tăng dần khi train (lưu trong checkpoint).
        self.register_buffer("mix", torch.zeros(()))
        self.psnr_lo, self.psnr_hi = 42.5, 44.5
        self.legacy = False  # True: chạy y như bản cũ (để đo "trước")

    def forward(self, x, m):
        spread = lambda ref: (m * 2 - 1)[:, :, None, None].expand(-1, -1, *ref.shape[-2:])
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        a = self.d1(torch.cat([x * 2 - 1, spread(x)], 1))
        b = self.d2(a)
        c = self.d3(b)
        c = self.mid(torch.cat([c, spread(c)], 1))
        b = self.u2(torch.cat([up(c, b), b], 1))
        a = self.u1(torch.cat([up(b, a), a], 1))
        # che giấu theo độ phức tạp cục bộ: vùng phẳng nhúng nhẹ, vùng chi tiết nhúng mạnh
        g = x.mean(1, keepdim=True)
        mu = F.avg_pool2d(g, 7, 1, 3, count_include_pad=False)
        var = F.avg_pool2d(g * g, 7, 1, 3, count_include_pad=False) - mu * mu
        std = torch.sqrt(F.relu(var) + 1e-6)
        jnd = 0.5 + torch.clamp(std * 10, 0, 1)
        H, W = x.shape[-2:]
        tile = torch.einsum("bn,nchw->bchw", m * 2 - 1, self.carrier)
        tile = tile.repeat(1, 1, (H + 31) // 32, (W + 31) // 32)[..., :H, :W]
        raw = self.strength * torch.tanh(self.out(torch.cat([a, spread(a)], 1)) + tile)
        if self.legacy:
            return raw * jnd
        # mặt nạ mới: vùng phẳng nhúng nhẹ hơn (0.25), vùng chi tiết mạnh hơn (1.75); làm mượt để tránh viền
        tex = F.avg_pool2d(torch.clamp((std - 0.01) * 14, 0, 1), 5, 1, 2, count_include_pad=False)
        jnd = jnd + self.mix * (0.25 + 1.5 * tex - jnd)
        res = raw * jnd
        # đưa tín hiệu sang độ sáng: sắc độ bị 4:2:0 / ảnh xám / đổi hue phá, và gây ám màu
        lum = (res * res.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        res = lum + (1 - 0.65 * self.mix) * (res - lum)
        # giữ PSNR từng ảnh trong [psnr_lo, psnr_hi]
        rms = torch.sqrt((res * res).mean((1, 2, 3), keepdim=True) + 1e-12)
        # lúc mới train cho phép nhúng mạnh (30 dB) để học được, rồi siết dần theo mix
        lo = 30 + (self.psnr_lo - 30) * self.mix
        want = torch.clamp(rms, min=10 ** (-self.psnr_hi / 20))
        want = torch.minimum(want, 10 ** (-lo / 20))
        return res * (want / rms)

class Aligner(nn.Module):
    """Đoán phép biến đổi phối cảnh ngược (xoay/crop/nghiêng) rồi nắn ảnh trước khi giải mã.
    Lớp cuối khởi tạo 0 => đồng nhất, nên checkpoint cũ cho kết quả y như trước."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(block(3, 16, 2), block(16, 32, 2), block(32, 64, 2), block(64, 64, 2),
                                 nn.AvgPool2d(2), nn.Flatten(), nn.Linear(64 * 16, 128), nn.SiLU(), nn.Linear(128, 8))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def theta(self, x):
        d = torch.tanh(self.net(F.avg_pool2d(x, 2) * 2 - 1))
        d = d * d.new_tensor([.6, .6, .6, .6, .6, .6, .25, .25])
        d = torch.cat([d, torch.zeros_like(d[:, :1])], 1).view(-1, 3, 3)
        return d + torch.eye(3, device=x.device)

    def forward(self, x):
        th = self.theta(x)
        return warp(x, th, "border"), th

def warp(x, th, pad="reflection"):
    """o(p) = x(th * p), toạ độ chuẩn hoá [-1, 1] (tâm điểm ảnh)."""
    H, W = x.shape[-2:]
    xs = (torch.arange(W, device=x.device, dtype=x.dtype) * 2 + 1) / W - 1
    ys = (torch.arange(H, device=x.device, dtype=x.dtype) * 2 + 1) / H - 1
    g = torch.stack([xs.repeat(H), ys.repeat_interleave(W), torch.ones_like(xs).repeat(H)], -1)
    g = torch.matmul(g[None], th.transpose(1, 2))
    g = g[..., :2] / g[..., 2:].clamp(min=0.2)
    return F.grid_sample(x, g.reshape(-1, H, W, 2), padding_mode=pad, align_corners=False)

class ImageDecoder(nn.Module):
    def __init__(self, nbits=64, c=48):
        super().__init__()
        self.net = nn.Sequential(
            block(3, c, 2), block(c, c), block(c, c * 2, 2), block(c * 2, c * 2),
            block(c * 2, c * 3, 2), block(c * 3, c * 3), block(c * 3, c * 4, 2),
            block(c * 4, c * 4, 2))
        self.head = nn.Sequential(nn.Conv2d(c * 4, 512, 1), nn.SiLU(), nn.Conv2d(512, nbits, 1))
        self.stn = Aligner()  # khai báo SAU CÙNG để thứ tự tham số cũ không đổi

    def forward(self, x, with_theta=False):
        x, th = self.stn(x)
        out = self.head(self.net(x * 2 - 1)).mean((2, 3))  # mọi vùng cùng bỏ phiếu
        return (out, th) if with_theta else out

def norm_spec(mag):
    s = torch.log(mag + 1e-4)
    return (s - s.mean((2, 3), keepdim=True)) / (s.std((2, 3), keepdim=True) + 1e-5)

class AudioEncoder(nn.Module):
    """vào: biên độ STFT (B,1,257,T) -> hệ số nhân phổ (B,1,257,T)"""
    def __init__(self, nbits=64, c=32, alpha=0.25):
        super().__init__()
        self.alpha = alpha
        self.msg = nn.Linear(nbits, 257)
        self.net = nn.Sequential(block(2, c), block(c, c, d=2), block(c, c, d=4), block(c, c, d=8),
                                 block(c, c), nn.Conv2d(c, 1, 3, 1, 1))
        f = torch.arange(257) * 16000 / 512
        band = ((f > 200) & (f < 5000)).float()  # dải sống sót qua loa -> micro
        self.register_buffer("band", band.view(1, 1, -1, 1))

    def forward(self, mag, m):
        msg = self.msg(m * 2 - 1)[:, None, :, None].expand(-1, 1, -1, mag.shape[-1])
        d = self.net(torch.cat([norm_spec(mag), msg], 1))
        return 1 + self.alpha * torch.tanh(d) * self.band

class AudioDecoder(nn.Module):
    def __init__(self, nbits=64, c=48):
        super().__init__()
        self.net = nn.Sequential(
            block(1, c), block(c, c, (2, 1)), block(c, c * 2, 2), block(c * 2, c * 2, (2, 1)),
            block(c * 2, c * 3, 2), block(c * 3, c * 3, (2, 1)), block(c * 3, c * 3, (2, 1)))
        self.head = nn.Sequential(nn.Linear(c * 3 * 5, 512), nn.SiLU(), nn.Linear(512, nbits))

    def forward(self, mag):
        h = self.net(norm_spec(mag)).mean(-1)  # trung bình theo thời gian
        return self.head(h.flatten(1))

class Attacker(nn.Module):
    """Mạng tấn công tự học: tìm nhiễu (có giới hạn) làm bộ giải mã sai nhiều nhất."""
    def __init__(self, ch=3, eps=0.03, one_d=False):
        super().__init__()
        C = nn.Conv1d if one_d else nn.Conv2d
        k = 15 if one_d else 3
        self.eps, self.one_d = eps, one_d
        self.net = nn.Sequential(C(ch, 16, k, 1, k // 2), nn.SiLU(), C(16, 16, k, 1, k // 2),
                                 nn.SiLU(), C(16, ch, k, 1, k // 2))

    def forward(self, x, s=1.0):
        n = self.net(x[:, None])[:, 0] if self.one_d else self.net(x)
        return x + self.eps * s * torch.tanh(n)

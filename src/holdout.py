"""Tấn công CHỈ DÙNG ĐỂ CHẤM (không bao giờ train) + tỉ lệ đọc đúng ID, báo nhầm, giả mạo."""
import random
import numpy as np, torch, torch.nn.functional as F
from . import key as K

KEY, UID = "holdout-eval-key", 123456789

def pgd(decode, x, msg, eps, steps=20):
    """Tấn công hộp trắng: kẻ tấn công có model, tối ưu nhiễu nhỏ để bộ giải mã đọc sai."""
    d = torch.zeros_like(x)
    with torch.enable_grad():
        for _ in range(steps):
            d.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(decode(x + d), msg)
            g, = torch.autograd.grad(loss, d)
            d = (d.detach() + eps / 5 * g.sign()).clamp(-eps, eps)
    return x + d

def griffin_lim(x, iters=32):
    """Dựng lại âm thanh chỉ từ biên độ phổ (bỏ pha gốc)."""
    win = torch.hann_window(512, device=x.device)
    stft = lambda a: torch.stft(a, 512, 128, window=win, return_complex=True)
    istft = lambda S: torch.istft(S, 512, 128, window=win, length=x.shape[-1])
    mag = stft(x).abs()
    y = istft(torch.polar(mag, torch.rand_like(mag) * 6.2832))
    for _ in range(iters):
        y = istft(torch.polar(mag, stft(y).angle()))
    return y

def exact(logits):
    out = []
    for l in logits:
        r = K.decode(KEY, l)
        out.append(bool(r) and r[0] == UID)
    return out

def views(dec, x):
    """Giống wm.py detect: 8 hướng (xoay 0/90/180/270, có/không lật ngang)."""
    v = [torch.rot90(b, k, (2, 3)) for b in (x, x.flip(-1)) for k in range(4)]
    return np.stack([dec(a.clamp(0, 1)).cpu().numpy() for a in v], 1)  # (B, 8, 64)

def found(logits8):
    return [any(exact(v)) for v in logits8]

def sd_vae(dev):
    from diffusers import AutoencoderKL
    v = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev).eval()
    return lambda x: ((v.decode(v.encode(x * 2 - 1).latent_dist.mode()).sample + 1) / 2).clamp(0, 1)

def report_image(m, data, dev, n=96, fp_keys=100):
    bits = torch.from_numpy(K.encode(KEY, UID)).to(dev)
    vae = sd_vae(dev)
    atk = {
        "Không tấn công": lambda y, msg: y,
        "Tái tạo SD-VAE": lambda y, msg: vae(y),
        "Tái tạo SD-VAE 2 lần": lambda y, msg: vae(vae(y)),
        "Attacker tự học": lambda y, msg: m["iatk"](y, 1.0).clamp(0, 1),
        "PGD hộp trắng (eps 4/255)": lambda y, msg: pgd(lambda a: m["id"](a.clamp(0, 1)), y, msg, 4 / 255).clamp(0, 1),
    }
    hit, acc = {k: [] for k in atk}, {k: [] for k in atk}
    forged, clean, res_prev = [], [], None
    for i in range(0, min(n, len(data.f) // 8 * 8), 8):
        x = data.batch(8, dev, range(i, i + 8))
        msg = bits.repeat(8, 1)
        y = ((x + m["ie"](x, msg)).clamp(0, 1) * 255).round() / 255
        for name, f in atk.items():
            z = f(y, msg)
            v = views(m["id"], z)
            hit[name] += found(v)
            acc[name].append(float(((m["id"](z) > 0) == (msg > .5)).float().mean()))
        clean.append(views(m["id"], x))
        if res_prev is not None:  # chép phần dư của ảnh khác sang ảnh sạch
            forged += found(views(m["id"], (x + res_prev).clamp(0, 1)))
        res_prev = y - x
    clean = np.concatenate(clean)
    fp = trials = 0
    for j in range(fp_keys):  # nhiều key sai trên ảnh sạch
        for v in clean:
            fp += any(K.decode(f"fp-{j}", l) for l in v)
            trials += 1
    md = ["### Kiểm tra giữ lại: ảnh (không dùng khi train)", "| Tấn công | Đọc đúng ID | Bit Accuracy |", "|---|---|---|"]
    md += [f"| {k} | {np.mean(hit[k]):.1%} | {np.mean(acc[k]):.1%} |" for k in atk]
    md += ["", f"Báo nhầm trên ảnh sạch: {fp}/{trials} lượt ({len(clean)} ảnh × {fp_keys} key).",
           f"Giả mạo bằng cách chép thuỷ vân sang ảnh khác: {np.mean(forged) if forged else 0:.1%} thành công (càng thấp càng tốt)."]
    return md

def report_audio(m, ad, embed, stft, dev, batches=4):
    bits = torch.from_numpy(K.encode(KEY, UID)).to(dev)
    dec = lambda a: m["ad"](stft(a).abs()[:, None])
    atk = {
        "Không tấn công": lambda y, msg: y,
        "Dựng lại pha (Griffin-Lim)": lambda y, msg: griffin_lim(y),
        "Attacker tự học": lambda y, msg: m["aatk"](y, 1.0),
        "PGD hộp trắng (eps 0.002)": lambda y, msg: pgd(dec, y, msg, 0.002),
    }
    hit, acc = {k: [] for k in atk}, {k: [] for k in atk}
    for _ in range(batches):
        x = ad.batch(16, dev)
        msg = bits.repeat(len(x), 1)
        y = embed(m["ae"], x, msg).clamp(-1, 1)
        for name, f in atk.items():
            lg = dec(f(y, msg))
            hit[name] += exact(lg.cpu().numpy())
            acc[name].append(float(((lg > 0) == (msg > .5)).float().mean()))
    md = ["### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)", "| Tấn công | Đọc đúng ID | Bit Accuracy |", "|---|---|---|"]
    return md + [f"| {k} | {np.mean(hit[k]):.1%} | {np.mean(acc[k]):.1%} |" for k in atk]

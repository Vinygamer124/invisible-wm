"""Bộ đo cố định (cùng seed) cho từng tấn công: dùng cho báo cáo trước/sau và cổng chặn khi mở kiểu mới."""
import random
import numpy as np, torch
from . import attacks as A
from . import holdout as H
from .attacks_extra import IMAGE_NEW

# Nhóm cũ: giữ đúng tên và cường độ của báo cáo trước đây
CORE = {
    "Không tấn công": lambda x: x, "JPEG/WebP": lambda x: A._codec_img(x, .7),
    "H264/H265": lambda x: A._codec_video(x, .7), "Xoay+crop": lambda x: A._warp(x, .5),
    "Phối cảnh": lambda x: A._warp(x, .5, True), "Thu nhỏ": lambda x: A._resize(x, .8),
    "Mờ": lambda x: A._blur(x, .7), "Nhiễu": lambda x: A._noise(x, .7),
    "Màu": lambda x: A._color(x, .7), "Che vùng": lambda x: A._erase(x, .6),
    "Chụp màn hình (chuỗi)": lambda x: A._codec_img(A._noise(A._moire(A._blur(A._warp(x, .25, True), .3), .5), .3), .5),
}
NEW = {n: (lambda f: lambda x: f(x, .7))(f) for n, f in IMAGE_NEW.items()}
NEW["Nghiêng 3D (dọc/ngang)"] = lambda x: A._tilt3d(x, .8)
# tên kiểu trong huấn luyện -> dòng trong CORE (dùng cho cổng chặn)
PROBE_CORE = list(CORE)

def seeded(i):
    random.seed(1000 + i); np.random.seed(1000 + i); torch.manual_seed(1000 + i)

@torch.no_grad()
def run(dec, images, bits, attacks, ids=True):
    """images: list batch ảnh đã nhúng (cùng tin `bits`). Trả về {tên: {bit, bit_tta, id}}."""
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    want = bits > .5
    res = {}
    for k, (name, f) in enumerate(attacks.items()):
        bit, tta, hit = [], [], []
        for b, y in enumerate(images):
            seeded(100 * k + b)
            z = f(y).clamp(0, 1)
            if not ids:
                bit.append(float(((dec(z) > 0) == want).float().mean()))
                continue
            v = torch.from_numpy(H.views(dec, z)).to(y.device)          # (B, V, 64)
            bit.append(float(((v[:, 0] > 0) == want).float().mean()))
            best = v[torch.arange(len(v)), v.abs().mean(-1).argmax(1)]  # chọn hướng tự tin nhất, không biết đáp án
            tta.append(float(((best > 0) == want).float().mean()))
            hit += H.found(v.cpu().numpy())
        res[name] = {"bit": float(np.mean(bit))}
        if ids:
            res[name].update(bit_tta=float(np.mean(tta)), id=float(np.mean(hit)))
    random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
    return res

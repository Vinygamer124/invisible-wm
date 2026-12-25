"""Thử nhanh mỗi hàm tấn công: kích thước, giá trị hữu hạn, gradient. Chạy: python -m tests.smoke (cần ffmpeg)."""
import random, torch
from src import attacks as A
from src.attacks_extra import IMAGE_NEW
from src.models import Attacker, warp

def main():
    random.seed(0); torch.manual_seed(0)
    base = torch.nn.functional.interpolate(torch.rand(4, 3, 16, 16), size=(256, 256), mode="bilinear")
    ops = {**A.IMAGE_OPS, **IMAGE_NEW}
    bad = []
    for name, f in ops.items():
        if name == "regen":
            try:
                import diffusers
                f(base[:1], 1.0)
            except Exception as e:
                print(f"{name:16s} BỎ QUA (không tải được TAESD: {type(e).__name__})"); continue
        for s in (0.1, 0.7, 1.0):
            x = base.clone().requires_grad_(True)
            try:
                y = f(x, s)
                assert y.shape == x.shape, y.shape
                assert torch.isfinite(y).all(), "không hữu hạn"
                if y.requires_grad:
                    (y * torch.rand_like(y)).sum().backward()
                    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0, "gradient hỏng"
                else:
                    assert name == "flip" and y is x, "mất gradient"
            except Exception as e:
                bad.append((name, s, repr(e)[:200]))
        print(f"{name:16s} {'LỖI' if any(b[0] == name for b in bad) else 'OK'}")
    # ma trận hình học (dùng để dạy bộ nắn ảnh) phải đúng chiều
    mid = lambda a: a[..., 80:176, 80:176]
    for name, f in (("xoay", lambda x: A._warp(x, .5, ret=True)), ("phối cảnh", lambda x: A._warp(x, .5, True, ret=True)),
                    ("nghiêng 3D", lambda x: A._tilt3d(x, .6, ret=True)),
                    ("crop", lambda x: A.IMAGE_OPS["crop"](x, .8, ret=True))):
        y, T = f(base)
        e_crop = (mid(warp(base, T)) - mid(y)).abs().mean().item()
        e_back = (mid(warp(y, torch.linalg.inv(T))) - mid(base)).abs().mean().item()
        e_none = (mid(y) - mid(base)).abs().mean().item()
        print(f"{name}: sai số ma trận {e_crop:.4f}, nắn lại {e_back:.4f}, không nắn {e_none:.4f}")
        if not (e_crop < 0.02 and e_back < 0.02 and e_back < e_none):
            bad.append((name, "ma trận sai"))
    # chuỗi theo nhóm
    b = A.Bandit(A.IMAGE_OPS)
    x = base.clone().requires_grad_(True)
    for _ in range(30):
        b.ops = {k: v for k, v in A.IMAGE_OPS.items() if k != "regen"}
        b.err.pop("regen", None)
        z, used, th, ok = b.apply_groups(x, 1.0, Attacker(3), {n: 1.0 for n in IMAGE_NEW}, ["h264_h265", "screen"])
        assert z.shape == x.shape and th.shape == (4, 3, 3) and ok.shape == (4,)
        z.sum().backward()
    assert torch.isfinite(x.grad).all()
    print("apply_groups x30 OK")
    for bs in (1, 2):  # batch nhỏ
        for n, f in IMAGE_NEW.items():
            assert f(base[:bs], 1.0).shape == base[:bs].shape, n
    print("LỖI:", bad) if bad else print("TẤT CẢ ĐẠT")
    raise SystemExit(bool(bad))

if __name__ == "__main__":
    main()

from contextlib import contextmanager
import torch


@contextmanager
def trusted_load():
    """PyTorch >= 2.6 mặc định weights_only=True, không đọc được file .pth định dạng cũ
    đi kèm lpips. Chỉ dùng quanh code nạp trọng số từ thư viện tin cậy."""
    orig = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = orig

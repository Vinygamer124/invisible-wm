"""Khoá người dùng -> payload 64 bit. Chỉ cần numpy."""
import functools, hashlib, hmac, itertools
import numpy as np

NBITS = 64

@functools.lru_cache(maxsize=512)
def _derive(key: str):
    if not key:
        raise ValueError("Cần nhập key (--key hoặc biến môi trường WM_KEY)")
    k = hashlib.pbkdf2_hmac("sha256", key.encode(), b"invisible-wm-v1", 100_000)
    seed = np.frombuffer(hashlib.sha256(k + b"perm").digest(), dtype=np.uint32)
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(NBITS)
    mask = rng.integers(0, 2, NBITS).astype(np.uint8)
    return k, perm, mask

def _tag(k, msg: int):
    return int.from_bytes(hmac.new(k, msg.to_bytes(4, "big"), "sha256").digest()[:4], "big")

def encode(key: str, msg: int) -> np.ndarray:
    k, perm, mask = _derive(key)
    v = (msg << 32) | _tag(k, msg)
    bits = np.array([(v >> (63 - i)) & 1 for i in range(NBITS)], dtype=np.uint8) ^ mask
    out = np.empty(NBITS, np.float32)
    out[perm] = bits
    return out

def decode(key: str, logits: np.ndarray, max_flips: int = 3, weak: int = 12):
    """Trả về (msg, số bit đã sửa) hoặc None. Thử lật các bit kém chắc nhất rồi kiểm HMAC."""
    k, perm, mask = _derive(key)
    logits = np.asarray(logits).reshape(NBITS)[perm]
    bits = (logits > 0).astype(np.uint8) ^ mask
    order = np.argsort(np.abs(logits))[:weak]
    base = 0
    for b in bits:
        base = (base << 1) | int(b)
    for n in range(max_flips + 1):
        for combo in itertools.combinations(order, n):
            v = base
            for i in combo:
                v ^= 1 << (63 - int(i))
            if _tag(k, v >> 32) == v & 0xFFFFFFFF:
                return v >> 32, n
    return None

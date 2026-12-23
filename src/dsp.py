"""STFT/ISTFT bằng numpy, khớp torch.stft(center=True, hann periodic)."""
import numpy as np

N, HOP, SEG = 512, 128, 16000
WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)).astype(np.float32)

def stft(x):
    x = np.pad(x, N // 2, mode="reflect")
    n = 1 + (len(x) - N) // HOP
    frames = np.stack([x[i * HOP:i * HOP + N] for i in range(n)])
    return np.fft.rfft(frames * WIN, axis=1).T  # (257, T)

def istft(S, length):
    frames = np.fft.irfft(S.T, n=N, axis=1) * WIN
    total = N + HOP * (len(frames) - 1)
    y, w = np.zeros(total), np.zeros(total)
    for i, f in enumerate(frames):
        y[i * HOP:i * HOP + N] += f
        w[i * HOP:i * HOP + N] += WIN ** 2
    y /= np.maximum(w, 1e-8)
    return y[N // 2:N // 2 + length].astype(np.float32)

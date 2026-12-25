#!/usr/bin/env python3
"""Nhúng / đọc thuỷ vân. Chỉ cần numpy, pillow, onnxruntime, ffmpeg (không cần torch).
  python wm.py embed  in.mp4 out.mp4 --key "khoá" --id 1234
  python wm.py detect out.mp4 --key "khoá"
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
from src import key as K
from src.dsp import stft, istft, SEG

IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
AUD = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}

class Models:
    def __init__(self, d, p):
        self.d, self.p, self.c = Path(d), p, {}
    def __call__(self, name, **feed):
        if name not in self.c:
            self.c[name] = ort.InferenceSession(str(self.d / f"{name}_{self.p}.onnx"), providers=["CPUExecutionProvider"])
        return self.c[name].run(None, feed)[0]

def small(a):
    return (np.asarray(Image.fromarray(a).resize((256, 256), Image.BILINEAR), np.float32) / 255).transpose(2, 0, 1)[None]

def embed_frame(M, a, bits, strength=1.0):
    res = M("image_encoder", image=small(a), bits=bits[None])[0]
    h, w = a.shape[:2]
    up = np.stack([np.asarray(Image.fromarray(c, "F").resize((w, h), Image.BICUBIC)) for c in res], -1)
    return np.clip(a + up * 255 * strength + 0.5, 0, 255).astype(np.uint8)

def frame_logits(M, a, tta=False):
    x = small(a)
    views = [np.rot90(b, k, (2, 3)) for b in (x, x[..., ::-1]) for k in range(4)] if tta else [x]
    return [M("image_decoder", image=np.ascontiguousarray(v))[0] for v in views]

def ff(*a, **kw):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True, capture_output=True, **kw).stdout

def load_audio(path, sr, ch):
    return np.frombuffer(ff("-i", path, "-vn", "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-"), np.float32).reshape(-1, ch)

def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path], capture_output=True, check=True)
    return json.loads(r.stdout)["streams"]

def resample(x, a, b):
    if a == b: return x
    raw = ff("-f", "f32le", "-ar", str(a), "-ac", "1", "-i", "-", "-f", "f32le", "-ar", str(b), "-", input=x.astype(np.float32).tobytes())
    return np.frombuffer(raw, np.float32)

def embed_audio_array(M, x, sr, bits, strength=1.0):
    """x: (N, ch) ở sr gốc. Chỉ cộng phần dư 16 kHz nên giữ nguyên dải cao."""
    out = x.copy()
    mono = x.mean(1)
    low = resample(mono, sr, 16000)
    pad = np.pad(low, (0, (-len(low)) % SEG))
    res = np.zeros_like(pad)
    for s in range(0, len(pad), SEG):
        seg = pad[s:s + SEG]
        S = stft(seg)
        g = M("audio_encoder", mag=np.abs(S)[None, None].astype(np.float32), bits=bits[None])[0, 0]
        res[s:s + SEG] = istft(S * g, SEG) - seg
    up = resample(res[:len(low)], 16000, sr)
    up = np.pad(up, (0, max(0, len(out) - len(up))))[:len(out)]
    return np.clip(out + up[:, None] * strength, -1, 1)

def detect_audio_array(M, key, x16):
    best = None
    for off in range(0, SEG, 2000):  # tự đồng bộ khi bản ghi bị cắt lệch
        d = x16[off:]
        n = max(1, len(d) // SEG)
        d = np.pad(d, (0, max(0, n * SEG - len(d))))
        lg = np.mean([M("audio_decoder", mag=np.abs(stft(d[i * SEG:(i + 1) * SEG]))[None, None].astype(np.float32))[0]
                      for i in range(min(n, 60))], 0)
        r = K.decode(key, lg)
        if r: return r
        if len(x16) < SEG: break
    return best

def embed(M, a, bits):
    src, dst, ext = a.input, a.output, Path(a.input).suffix.lower()
    if ext in IMG:
        im = Image.open(src)
        alpha = im.convert("RGBA").getchannel("A") if "A" in im.mode else None
        rgb = np.asarray(im.convert("RGB"))
        res = embed_frame(M, rgb, bits, a.strength)
        mse = np.mean((res.astype(np.float32) - rgb) ** 2)
        print(f"PSNR = {10 * np.log10(255 ** 2 / max(mse, 1e-10)):.1f} dB")
        out = Image.fromarray(res)
        if alpha and Path(dst).suffix.lower() in (".png", ".webp"): out.putalpha(alpha)
        out.save(dst, quality=95)
    elif ext in AUD:
        st = next(s for s in probe(src) if s["codec_type"] == "audio")
        sr, ch = int(st["sample_rate"]), int(st["channels"])
        y = embed_audio_array(M, load_audio(src, sr, ch), sr, bits, a.strength)
        ff("-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-", dst, input=y.astype(np.float32).tobytes())
    else:
        streams = probe(src)
        v = next(s for s in streams if s["codec_type"] == "video")
        au = next((s for s in streams if s["codec_type"] == "audio"), None)
        fps = v.get("avg_frame_rate", "30/1")
        with tempfile.TemporaryDirectory() as tmp:
            silent = f"{tmp}/v.mkv"
            # ffmpeg tự xoay theo metadata; lấy kích thước thật từ khung đầu tiên
            first = ff("-i", src, "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-")
            import io
            w, h = Image.open(io.BytesIO(first)).size
            dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-r", fps, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
            enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
                                    "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", silent], stdin=subprocess.PIPE)
            while len(buf := dec.stdout.read(w * h * 3)) == w * h * 3:
                enc.stdin.write(embed_frame(M, np.frombuffer(buf, np.uint8).reshape(h, w, 3), bits, a.strength).tobytes())
            enc.stdin.close()
            if enc.wait() or dec.wait(): sys.exit("ffmpeg lỗi khi xử lý video")
            if au is None:
                ff("-i", silent, "-c", "copy", dst)
            else:
                sr, ch = int(au["sample_rate"]), int(au["channels"])
                y = embed_audio_array(M, load_audio(src, sr, ch), sr, bits, a.strength)
                wav = f"{tmp}/a.f32"; y.astype(np.float32).tofile(wav)
                ff("-i", silent, "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", wav, "-map", "0:v", "-map", "1:a",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", dst)
    print("Đã nhúng ->", dst)

def detect(M, a):
    src, ext = a.input, Path(a.input).suffix.lower()
    found = {}
    if ext in IMG:
        views = frame_logits(M, np.asarray(Image.open(src).convert("RGB")), tta=True)
        found["ảnh"] = next((r for r in (K.decode(a.key, v) for v in views) if r), None)
    else:
        types = {s["codec_type"] for s in probe(src)}
        if ext not in AUD and "video" in types:
            raw = ff("-i", src, "-vf", "fps=4,scale=256:256:flags=bilinear", "-frames:v", "120", "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
            fr = np.frombuffer(raw, np.uint8).reshape(-1, 256, 256, 3)
            per = np.mean([frame_logits(M, f, tta=True) for f in fr], 0)  # trung bình theo khung, từng hướng
            found["hình"] = next((r for r in (K.decode(a.key, v) for v in per) if r), None)
        if "audio" in types:
            x = np.frombuffer(ff("-i", src, "-vn", "-t", "90", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"), np.float32)
            found["âm thanh"] = detect_audio_array(M, a.key, x)
    for k, r in found.items():
        print(f"{k}: " + (f"CÓ thuỷ vân, ID={r[0]} (đã sửa {r[1]} bit)" if r else "không tìm thấy (sai key, không có, hoặc đã bị phá)"))
    return 0 if any(found.values()) else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "detect"])
    ap.add_argument("input"); ap.add_argument("output", nargs="?")
    ap.add_argument("--key", default=os.environ.get("WM_KEY"))
    ap.add_argument("--id", type=int, default=1, help="số 0..4294967295 được giấu trong file")
    ap.add_argument("--models", default="export")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "int8"])
    ap.add_argument("--strength", type=float, default=1.0,
                    help="hệ số nhúng 0.25..3 (mặc định 1). Cao = bền hơn nhưng dễ thấy hơn: PSNR giảm ~20*log10(strength) dB")
    a = ap.parse_args()
    if not 0.25 <= a.strength <= 3: ap.error("--strength phải trong 0.25..3")
    if not a.key: a.key = input("Nhập key: ")
    if not 0 <= a.id < 2 ** 32: ap.error("--id ngoài phạm vi")
    M = Models(a.models, a.precision)
    if a.cmd == "embed":
        if not a.output: ap.error("thiếu file đầu ra")
        embed(M, a, K.encode(a.key, a.id))
    else:
        sys.exit(detect(M, a))

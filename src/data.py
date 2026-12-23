"""Tải dataset công khai và đóng gói thành file nhỏ gọn trong data/."""
import io, random, subprocess, tarfile, zipfile, shutil, yaml, argparse
from pathlib import Path
import numpy as np
from PIL import Image

RAW, OUT = Path("raw"), Path("data")
URLS = {
    "coco": "http://images.cocodataset.org/zips/val2017.zip",
    "div2k": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "speech": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "esc50": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
    "rir": "https://www.openslr.org/resources/28/rirs_noises.zip",
}

def fetch(name):
    dst = RAW / name
    if (dst / ".ok").exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    url = URLS[name]
    f = RAW / url.split("/")[-1]
    subprocess.run(["curl", "-fL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", str(f), url], check=True)
    if f.name.endswith(".zip"):
        zipfile.ZipFile(f).extractall(dst)
    else:
        tarfile.open(f).extractall(dst, filter="data")
    f.unlink()
    (dst / ".ok").touch()
    return dst

def images(n, size):
    files = []
    for name in ("coco", "div2k"):
        d = fetch(name)
        files += list(d.rglob("*.jpg")) + list(d.rglob("*.png"))
    random.Random(0).shuffle(files)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    i = 0
    while i < n:
        im = Image.open(files[i % len(files)]).convert("RGB")
        side = int(min(im.size) * random.uniform(0.6, 1.0))
        x, y = random.randint(0, im.width - side), random.randint(0, im.height - side)
        im.crop((x, y, x + side, y + side)).resize((size, size), Image.LANCZOS).save(OUT / "images" / f"{i:06d}.jpg", quality=96)
        i += 1
    for name in ("coco", "div2k"):
        shutil.rmtree(RAW / name)

def read_audio(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "s16le", "-af", "pan=mono|c0=c0", "-ar", "16000", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.int16)

def clips(files, n, L=16000):
    out = []
    random.Random(1).shuffle(files)
    for p in files:
        a = read_audio(p)
        for s in range(0, len(a) - L + 1, L):
            c = a[s:s + L]
            if np.abs(c.astype(np.int32)).mean() > 100:
                out.append(c.copy())
            if len(out) >= n:
                return np.stack(out)
    return np.stack(out)

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["images", "audio"])
    only = ap.parse_args().only
    OUT.mkdir(exist_ok=True)
    if only != "audio":
        images(cfg["image"]["n_train"], cfg["image"]["size"])
    if only != "images":
        a = cfg["audio"]
        np.save(OUT / "speech.npy", clips(list(fetch("speech").rglob("*.flac")), a["n_speech"]))
        esc = list(fetch("esc50").rglob("*.wav"))
        rirs = fetch("rir")
        noise = list(rirs.rglob("pointsource_noises/*.wav"))
        other = clips(esc + noise, a["n_other"])
        np.save(OUT / "other.npy", other)
        np.save(OUT / "noise.npy", other[::3])
        ir = []
        found = sorted(rirs.rglob("real_rirs_isotropic_noises/*rir*.wav")) or sorted(rirs.rglob("simulated_rirs/**/*.wav"))
        for p in random.Random(2).sample(found, min(200, len(found))):
            x = read_audio(p).astype(np.float32)
            x = x[int(np.argmax(np.abs(x))):][:4000]
            ir.append(np.pad(x / (np.abs(x).max() + 1e-6), (0, 4000 - len(x))))
        np.save(OUT / "rir.npy", np.stack(ir).astype(np.float32))

if __name__ == "__main__":
    main()

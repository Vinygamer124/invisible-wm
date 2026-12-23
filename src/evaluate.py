"""Đo chỉ số, sinh bằng chứng trước/sau, cập nhật README, quyết định dừng."""
import json, random, shutil, subprocess, time, yaml
from pathlib import Path
import numpy as np, torch, soundfile as sf, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_msssim import ssim, ms_ssim
import lpips
from .compat import trusted_load
from DISTS_pytorch import DISTS
from pesq import pesq
from pystoi import stoi
from . import attacks as A
from . import holdout as H
from .train import build, load_state, Images, Audio, embed_audio, stft, CKPT, STATE

R = Path("reports")

def save_img(t, p):
    Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(p)

@torch.no_grad()
def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    cfg, state = yaml.safe_load(open("config.yaml")), load_state()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build(cfg, dev)
    c = torch.load(CKPT, map_location=dev, weights_only=False)
    for k in m: m[k].load_state_dict(c["models"][k]); m[k].eval()
    R.mkdir(exist_ok=True)
    mean = lambda v: float(np.mean(v))

    # ----- ảnh -----
    data = Images(val=True)
    with trusted_load():
        lp, di = lpips.LPIPS(net="alex").to(dev), DISTS().to(dev)
    names = {"Không tấn công": lambda x: x, "JPEG/WebP": lambda x: A._codec_img(x, .7),
             "H264/H265": lambda x: A._codec_video(x, .7), "Xoay+crop": lambda x: A._warp(x, .5),
             "Phối cảnh": lambda x: A._warp(x, .5, True), "Thu nhỏ": lambda x: A._resize(x, .8),
             "Mờ": lambda x: A._blur(x, .7), "Nhiễu": lambda x: A._noise(x, .7),
             "Màu": lambda x: A._color(x, .7), "Che vùng": lambda x: A._erase(x, .6),
             "Chụp màn hình (chuỗi)": lambda x: A._codec_img(A._noise(A._moire(A._blur(A._warp(x, .25, True), .3), .5), .3), .5)}
    q, att = {k: [] for k in ["PSNR", "SSIM", "MS-SSIM", "LPIPS", "DISTS"]}, {k: [] for k in names}
    for i in range(0, min(96, len(data.f) // 8 * 8), 8):
        x = data.batch(8, dev, range(i, i + 8))
        msg = torch.randint(0, 2, (8, 64), device=dev).float()
        y = ((x + m["ie"](x, msg)).clamp(0, 1) * 255).round() / 255
        q["PSNR"].append(float((-10 * torch.log10(((y - x) ** 2).mean((1, 2, 3)) + 1e-10)).mean()))
        q["SSIM"].append(float(ssim(y, x, data_range=1)))
        q["MS-SSIM"].append(float(ms_ssim(y, x, data_range=1, win_size=7)))
        q["LPIPS"].append(float(lp(y * 2 - 1, x * 2 - 1).mean()))
        q["DISTS"].append(float(di(y, x).mean()))
        for n, f in names.items():
            att[n].append(float(((m["id"](f(y).clamp(0, 1)) > 0) == (msg > .5)).float().mean()))
        if i == 0:
            for j in range(3):
                save_img(x[j], R / f"img{j}_before.png"); save_img(y[j], R / f"img{j}_after.png")
                save_img((y[j] - x[j]) * 20 + .5, R / f"img{j}_diff_x20.png")
                z = torch.cat([x[j][:, 96:160, 96:160], y[j][:, 96:160, 96:160]], 2)
                save_img(z.repeat_interleave(6, 1).repeat_interleave(6, 2), R / f"img{j}_zoom.png")
            frames = y.cpu(); orig = x.cpu()
            for tag, fr in (("before", orig), ("after", frames)):
                raw = (fr.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8).tobytes()
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256",
                                "-r", "4", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                                str(R / f"video_{tag}.mp4")], input=raw, check=True)

    # ----- âm thanh -----
    ad = Audio(val=True)
    bank = A.AudioBank(np.load("data/noise.npy"), np.load("data/rir.npy"))
    ops = bank.ops()
    anames = {"Không tấn công": lambda x: x, "MP3/AAC/Opus": lambda x: ops["codec"](x, .7),
              "Nhiễu nền": lambda x: ops["noise"](x, .7), "Lọc + EQ": lambda x: ops["filter"](x, .6),
              "Đổi tốc độ": lambda x: ops["stretch"](x, .5), "Lệch thời điểm": lambda x: ops["shift"](x, .7),
              "Analog hole (giả lập)": lambda x: ops["noise"](ops["clip"](ops["filter"](ops["room"](x, .7), .5), .3), .4)}
    aq, aatt = {k: [] for k in ["SNR", "SI-SDR", "LSD", "PESQ", "STOI"]}, {k: [] for k in anames}
    for b in range(8):
        x = ad.batch(16, dev)
        msg = torch.randint(0, 2, (len(x), 64), device=dev).float()
        y = embed_audio(m["ae"], x, msg).clamp(-1, 1)
        e = y - x
        aq["SNR"].append(float((10 * torch.log10(x.pow(2).sum(-1) / (e.pow(2).sum(-1) + 1e-9))).mean()))
        t = (y * x).sum(-1, True) / (x.pow(2).sum(-1, True) + 1e-9) * x
        aq["SI-SDR"].append(float((10 * torch.log10(t.pow(2).sum(-1) / ((y - t).pow(2).sum(-1) + 1e-9))).mean()))
        lsd = (torch.log10(stft(x).abs() ** 2 + 1e-8) - torch.log10(stft(y).abs() ** 2 + 1e-8)) * 10
        aq["LSD"].append(float(lsd.pow(2).mean(1).sqrt().mean()))
        for u, v in zip(x[:8].cpu().numpy(), y[:8].cpu().numpy()):  # nửa đầu batch là giọng nói
            try:
                aq["PESQ"].append(pesq(16000, u, v, "wb")); aq["STOI"].append(stoi(u, v, 16000))
            except Exception as err:
                print("bỏ qua 1 mẫu PESQ:", err)
        for n, f in anames.items():
            aatt[n].append(float(((m["ad"](stft(f(y)).abs()[:, None]) > 0) == (msg > .5)).float().mean()))
        if b == 0:
            for tag, a in (("before", x), ("after", y)):
                sf.write(R / f"audio_{tag}.wav", a[:4].flatten().cpu().numpy(), 16000)
            fig, ax = plt.subplots(3, 1, figsize=(9, 8))
            for axis, (tag, a) in zip(ax, (("Trước", x[0]), ("Sau", y[0]), ("Chênh lệch x10", (y[0] - x[0]) * 10))):
                axis.specgram(a.cpu().numpy() + 1e-9, Fs=16000, NFFT=512, noverlap=384, vmin=-120, vmax=-30)
                axis.set_title(tag)
            fig.tight_layout(); fig.savefig(R / "spectrogram.png", dpi=90); plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(R / "video_after.mp4"), "-i", str(R / "audio_after.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(R / "video_av_after.mp4")], check=True)

    q = {k: mean(v) for k, v in q.items()}; att = {k: mean(v) for k, v in att.items()}
    aq = {k: mean(v) if v else float("nan") for k, v in aq.items()}; aatt = {k: mean(v) for k, v in aatt.items()}
    T = cfg["targets"]
    checks = [q["PSNR"] >= T["img_psnr"], q["SSIM"] >= T["img_ssim"], q["LPIPS"] <= T["img_lpips"],
              min(att.values()) >= T["img_acc_attacked"], aq["SNR"] >= T["aud_snr"],
              aq["PESQ"] >= T["aud_pesq"], min(aatt.values()) >= T["aud_acc_attacked"]]
    score = mean(list(att.values())) + mean(list(aatt.values())) + min(q["PSNR"], 45) / 45 + min(aq["SNR"], 30) / 30
    full = state["img"]["s"] >= 1 and state["aud"]["s"] >= 1
    improved = score > state["best"] + 0.003
    if improved or not Path("ckpt/best.pt").exists():
        state["best"] = max(score, state["best"]); state["stale"] = 0
        shutil.copy(CKPT, "ckpt/best.pt")
    elif full:
        state["stale"] += 1
    if all(checks):
        state.update(done=True, reason="Đạt toàn bộ mục tiêu"); shutil.copy(CKPT, "ckpt/best.pt")
    elif state["stale"] >= cfg["stop"]["patience"]:
        state.update(done=True, reason="Ngừng tiến bộ (CHƯA đạt hết mục tiêu)")
    elif state["round"] >= cfg["stop"]["max_rounds"]:
        state.update(done=True, reason="Hết số vòng tối đa (CHƯA đạt hết mục tiêu)")
    STATE.write_text(json.dumps(state, indent=1))

    md = [f"## Báo cáo vòng {state['round']} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})",
          f"Trạng thái: **{state['reason'] or 'đang huấn luyện'}** · cường độ tấn công ảnh {state['img']['s']:.2f}, âm thanh {state['aud']['s']:.2f} · đạt {sum(checks)}/{len(checks)} mục tiêu",
          "BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.", "", "### Chất lượng ảnh", "| Chỉ số | Giá trị |", "|---|---|"]
    md += [f"| {k} | {v:.4f} |" for k, v in q.items()]
    md += ["", "### Chất lượng âm thanh", "| Chỉ số | Giá trị |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in aq.items()]
    for title, d in (("Độ bền ảnh/khung video", att), ("Độ bền âm thanh", aatt)):
        md += ["", f"### {title}", "| Tấn công | Bit Accuracy | BER |", "|---|---|---|"]
        md += [f"| {k} | {v:.1%} | {1 - v:.1%} |" for k, v in d.items()]
    md += [""] + H.report_image(m, data, dev)
    md += [""] + H.report_audio(m, ad, embed_audio, stft, dev)
    md += ["", "### Bằng chứng", "| Trước | Sau | Sai khác ×20 |", "|---|---|---|"]
    md += [f"| ![](reports/img{j}_before.png) | ![](reports/img{j}_after.png) | ![](reports/img{j}_diff_x20.png) |" for j in range(3)]
    md += ["", "Phóng to 6 lần (trái: gốc, phải: đã nhúng)", "", "![](reports/img0_zoom.png)", "",
           "![](reports/spectrogram.png)", "",
           "[Audio trước](reports/audio_before.wav) · [Audio sau](reports/audio_after.wav) · "
           "[Video trước](reports/video_before.mp4) · [Video sau](reports/video_after.mp4) · [Video + âm thanh đã nhúng](reports/video_av_after.mp4)"]
    readme = Path("README.md").read_text(encoding="utf-8")
    a, b = "<!--REPORT-->", "<!--/REPORT-->"
    Path("README.md").write_text(readme.split(a)[0] + a + "\n" + "\n".join(md) + "\n" + b + readme.split(b)[1], encoding="utf-8")

if __name__ == "__main__":
    main()

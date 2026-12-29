import argparse, json, random, time, yaml
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ms_ssim, ssim
import lpips
from .compat import trusted_load
from .models import ImageEncoder, ImageDecoder, AudioEncoder, AudioDecoder, Attacker
from .attacks import IMAGE_OPS, AudioBank, Bandit
from . import attacks as A, bench, key as K

CKPT, STATE = Path("ckpt/last.pt"), Path("state.json")

VERSION = 3
IMG_GEN = 2  # tăng số này = bỏ toàn bộ phần ảnh và train lại; âm thanh giữ nguyên
IMG_MODELS, IMG_OPTS = ("ie", "id", "iatk"), ("img", "stn", "img_atk")
WQ_MAX = 5.0

def load_state():
    s = json.loads(STATE.read_text()) if STATE.exists() else {
        "round": 0, "done": False, "reason": "", "best": -1e9, "stale": 0, "version": VERSION,
        "img": {"s": 0.0, "wq": 0.2, "step": 0, "bandit": {}},
        "aud": {"s": 0.0, "wq": 0.2, "step": 0, "bandit": {}}}
    if s.get("version", 1) < VERSION:  # state của bản cũ: điểm số đổi cách tính, mở lại việc train
        s.update(version=VERSION, best=-1e9, stale=0, done=False, reason="")
    if s.get("img_gen", 1) < IMG_GEN:
        s["img"] = {"s": 0.0, "wq": 0.2, "step": 0, "bandit": {}}
        s.update(img_gen=IMG_GEN, best=-1e9, stale=0, done=False, reason="")
        s.pop("best_bench", None)
        s.pop("best_key", None)
    for k, v in (("stage", -1), ("op_s", {}), ("ref", {}), ("forge", 0.0)):
        s["img"].setdefault(k, v)
    for k in ("img", "aud"):  # state cũ có thể đã đẩy wq quá cao
        s[k]["wq"] = min(s[k]["wq"], WQ_MAX)
    return s

def load_models(m, sd):
    """Nạp checkpoint cũ hoặc mới. Chỉ cho phép thiếu phần mới thêm (stn, mix)."""
    for k, v in m.items():
        missing, extra = v.load_state_dict(sd[k], strict=False)
        bad = [n for n in missing if not (n.startswith("stn.") or n == "mix")]
        if bad or extra:
            raise SystemExit(f"checkpoint không khớp ở {k}: thiếu {bad}, thừa {extra}")

class Images:
    def __init__(self, val=False, root="data/images"):
        f = sorted(Path(root).glob("*.jpg"))
        cut = int(len(f) * 0.95)
        self.f = f[cut:] if val else f[:cut]

    def batch(self, n, dev, idx=None):
        ps = [self.f[i] for i in idx] if idx is not None else random.sample(self.f, n)
        a = np.stack([np.asarray(Image.open(p), np.float32) / 255 for p in ps])
        return torch.from_numpy(a).permute(0, 3, 1, 2).to(dev)

class Audio:
    def __init__(self, val=False):
        parts = []
        for name in ("speech", "other"):
            a = np.load(f"data/{name}.npy", mmap_mode="r")
            cut = int(len(a) * 0.95)
            parts.append(a[cut:] if val else a[:cut])
        self.speech, self.other = parts

    def batch(self, n, dev):
        a = np.concatenate([p[np.sort(np.random.choice(len(p), n // 2))] for p in (self.speech, self.other)])
        return torch.from_numpy(a.astype(np.float32) / 32768).to(dev)

def build(cfg, dev):
    n = cfg["nbits"]
    m = {"ie": ImageEncoder(n, strength=cfg["image"]["strength"]), "id": ImageDecoder(n),
         "ae": AudioEncoder(n, alpha=cfg["audio"]["alpha"]), "ad": AudioDecoder(n),
         "iatk": Attacker(3), "aatk": Attacker(1, 0.005, one_d=True)}
    return {k: v.to(dev) for k, v in m.items()}

def stft(x):
    return torch.stft(x, 512, 128, window=torch.hann_window(512, device=x.device), return_complex=True)

def embed_audio(enc, x, msg):
    S = stft(x)
    gain = enc(S.abs()[:, None], msg)[:, 0]
    return torch.istft(S * gain, 512, 128, window=torch.hann_window(512, device=x.device), length=x.shape[-1])

def adapt(st, clean_acc, att_acc, quality):
    """quality: 'bad' | 'ok' | 'surplus'. Đọc được -> tăng tấn công; ảnh xấu -> tăng wq; dư -> giảm wq."""
    if clean_acc > 0.95 and att_acc > 0.85:
        st["s"] = min(1.0, st["s"] + 0.05)
    elif att_acc < 0.65:
        st["s"] = max(0.1 if clean_acc > 0.9 else 0.0, st["s"] - 0.02)
    # Ưu tiên đọc đúng: chỉ siết chất lượng khi còn dư độ chính xác.
    # (bản cũ tăng wq hễ clean > 0.9 => mục tiêu LPIPS chưa đạt thì bit acc bị kéo về ~0.90)
    if clean_acc < 0.95:
        st["wq"] = max(0.1, st["wq"] * 0.9)
    elif quality == "bad" and clean_acc > 0.975:
        st["wq"] = min(WQ_MAX, st["wq"] * 1.05)
    elif quality == "surplus":
        st["wq"] = max(0.1, st["wq"] * 0.93)

def judge(psnr, ssim_v, lp, T):
    if psnr < T["img_psnr"] or ssim_v < T["img_ssim"] or lp > T["img_lpips"]:
        return "bad"
    if ssim_v > T["img_ssim"] + 0.003 and lp < T["img_lpips"] * 0.6:
        return "surplus"
    return "ok"

@torch.no_grad()
def probe(enc, dec, batches, msg, names):
    imgs = [((x + enc(x, msg)).clamp(0, 1) * 255).round() / 255 for x in batches]
    attacks = {**{n: bench.CORE[n] for n in bench.PROBE_CORE}, **{n: (lambda f, n: lambda y: f(y, 0.7))(A.IMAGE_NEW[n], n) for n in names}}
    return {k: v["bit"] for k, v in bench.run(dec, imgs, msg, attacks, ids=False).items()}

def curriculum(st, cfg, enc, dec, batches, msg, clean_acc):
    """Mở 2-3 kiểu mới mỗi đợt, tăng dần cường độ; kiểu cũ tụt quá 3 điểm thì lùi lại."""
    stages, drop = cfg["curriculum"]["stages"], cfg["curriculum"]["max_drop"]
    if st["stage"] < 0:
        if clean_acc < 0.95:
            return
        st["stage"] = 0
        st["ref"] = probe(enc, dec, batches, msg, [])
        st["op_s"] = {n: 0.2 for n in stages[0]}
        return
    seen = [n for g in stages[:st["stage"] + 1] for n in g]
    acc = probe(enc, dec, batches, msg, seen)
    lost = [n for n, r in st["ref"].items() if n in acc and acc[n] < r - drop]
    cur = stages[min(st["stage"], len(stages) - 1)]
    if lost:
        for n in cur:
            st["op_s"][n] = max(0.1, st["op_s"][n] * 0.7)
    else:
        for n in cur:
            if acc[n] > 0.7:
                st["op_s"][n] = min(1.0, st["op_s"][n] + 0.1)
        for n, v in acc.items():
            if n in bench.CORE:
                st["ref"][n] = max(st["ref"].get(n, 0.0), v)
        if st["stage"] + 1 < len(stages) and all(st["op_s"][n] >= 1 for n in cur):
            st["stage"] += 1
            st["ref"].update({n: acc[n] for n in cur})  # đợt trước trở thành "kiểu cũ"
            st["op_s"].update({n: 0.2 for n in stages[st["stage"]]})
    st["lost"] = lost
    print(f"curriculum đợt={st['stage']} tụt={lost} " + " ".join(f"{n}={acc[n]:.2f}" for n in cur), flush=True)

def corners(th):
    p = th.new_tensor([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    q = p @ th.transpose(1, 2)
    return q[..., :2] / q[..., 2:].clamp(min=0.2)

def run_phase(kind, seconds, cfg, m, opt, st, data, dev, extra, save):
    enc, dec, atk = (m["ie"], m["id"], m["iatk"]) if kind == "img" else (m["ae"], m["ad"], m["aatk"])
    main_opt, atk_opt = opt[kind], opt[kind + "_atk"]
    bs = cfg["image" if kind == "img" else "audio"]["batch"]
    if dev == "cpu":
        bs = max(4, bs // 2)
    bandit = Bandit(IMAGE_OPS if kind == "img" else extra.ops(), st["bandit"])
    end, hist, last_save = time.time() + seconds, [], time.time()
    c = 0.0
    T = cfg["targets"]
    if kind == "img":
        val = Images(val=True)
        pmsg = torch.from_numpy(K.encode("probe", 1)).to(dev)
        n_probe = min(32, len(val.f) // 8 * 8)
        pbatch = [val.batch(8, dev, range(i, i + 8)) for i in range(0, n_probe, 8)]
        focus = ["h264_h265", "rotate_crop", "perspective", "tilt3d", "screen"]
        next_probe = st["step"] + cfg["curriculum"]["every"]
    while time.time() < end:
        x = data.batch(bs, dev)
        msg = torch.randint(0, 2, (len(x), cfg["nbits"]), device=dev).float()
        if kind == "img":
            res = enc(x, msg)
            y = (x + res).clamp(0, 1)
            y = y + ((y * 255).round() / 255 - y).detach()  # làm tròn 8 bit như lúc dùng thật
            lp = extra(y * 2 - 1, x * 2 - 1).mean()
            ms = ms_ssim(y, x, data_range=1, win_size=7)
            q = F.mse_loss(y, x) * 500 + lp + (1 - ms) + (1 - ssim(y, x, data_range=1))
            # phạt nhiễu đơn lẻ, đốm tần số thấp ở vùng phẳng và lệch màu
            g = x.mean(1, keepdim=True)
            flat = torch.exp(-F.avg_pool2d((g - F.avg_pool2d(g, 7, 1, 3)).abs(), 15, 1, 7) * 40)
            q = q + res.abs().amax((1, 2, 3)).mean() * 2
            q = q + (F.avg_pool2d(res, 15, 1, 7).abs() * flat).mean() * 100
            q = q + (res - res.mean(1, keepdim=True)).abs().mean() * 20
        else:
            y = embed_audio(enc, x, msg)
            S0, S1 = stft(x).abs(), stft(y).abs()
            q = F.l1_loss(torch.log(S1 + 1e-3), torch.log(S0 + 1e-3)) * 10 + \
                F.l1_loss(y, x) / (x.abs().mean() + 1e-4) * 3
            snr = 10 * torch.log10(x.pow(2).sum(-1) / ((y - x).pow(2).sum(-1) + 1e-9)).mean().item()
        extra_loss = 0.0
        if kind == "img":
            z, used, th, known = bandit.apply_groups(y, st["s"], atk, st["op_s"], focus)
            logits, pred = dec(z.clamp(0, 1), with_theta=True)
            if known.any():  # dạy bộ nắn ảnh bằng phép biến đổi đã biết
                extra_loss = F.smooth_l1_loss(corners(pred[known]), corners(torch.linalg.inv(th[known])), beta=0.1) * 2
            if st["forge"] > 0:  # chống chép: phần dư của ảnh khác phải cho ra "đoán mò"
                moved = (x.roll(1, 0) + res).clamp(0, 1)
                half = torch.full_like(msg, 0.5)
                extra_loss = extra_loss + F.binary_cross_entropy_with_logits(dec(moved), half) * st["forge"]
        else:
            z, used = bandit.apply(y, st["s"], atk)
            logits = dec(stft(z).abs()[:, None])
        if kind == "img":  # chống dồn thuỷ vân vào một góc: cân năng lượng giữa các ô 4x4
            e = F.avg_pool2d((res ** 2).mean(1, keepdim=True), 64)
            e = e / (e.mean((2, 3), keepdim=True) + 1e-12)
            extra_loss = extra_loss + (F.relu(0.6 - e).mean() + F.relu(e - 1.8).mean()) * 2
        bce = F.binary_cross_entropy_with_logits(logits, msg)
        # khởi động: bỏ hẳn loss chất lượng cho tới khi giải mã đọc được tin
        # warm: tăng dần loss chất lượng qua 2000 bước để encoder không tụt về 0
        if st.get("warm"):
            st["ramp"] = min(1.0, st.get("ramp", 0.0) + 1 / 2000)
        loss = bce * 5 + q * st["wq"] * st.get("ramp", 0.0) + extra_loss
        main_opt.zero_grad(set_to_none=True); atk_opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            for g in main_opt.param_groups:
                g["lr"] *= 0.5
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
        main_opt.step()
        if kind == "img":
            opt["stn"].step(); opt["stn"].zero_grad(set_to_none=True)
            if not st.get("warm"):  # chưa đọc được ảnh sạch: giữ bộ nắn ảnh ở đồng nhất (không nắn)
                with torch.no_grad():
                    dec.stn.net[-1].weight.zero_()
                    dec.stn.net[-1].bias.zero_()
            if st.get("warm"):
                enc.mix.fill_(min(1.0, enc.mix.item() + 1 / cfg["image"]["mix_steps"]))
        names = [n for u in used for n in u[0]] if kind == "img" else used
        if "learned" in names:  # đối kháng: attacker tối đa hoá lỗi (đảo gradient)
            for p in atk.parameters():
                if p.grad is not None:
                    p.grad.neg_()
            atk_opt.step()
        acc = ((logits > 0) == (msg > 0.5)).float().mean().item()
        if kind == "img":
            ok = ((logits > 0) == (msg > 0.5)).float()
            for u, sl in used:
                bandit.update(u, 1 - ok[sl].mean().item())
        else:
            bandit.update(used, 1 - acc)
        with torch.no_grad():
            if st["step"] % 20 == 0:
                clean = y if kind == "img" else stft(y).abs()[:, None]
                cacc = ((dec(clean) > 0) == (msg > 0.5)).float().mean().item()
                if kind == "img":
                    qv = (-10 * torch.log10(F.mse_loss(y, x) + 1e-12).item(), ssim(y, x, data_range=1).item(), lp.item())
                else:
                    qv = (snr,)
                hist.append((cacc, acc, *qv))
        st["step"] += 1
        if len(hist) >= 5:
            c, a, *qv = map(np.mean, zip(*hist))
            if c > 0.9:
                st["warm"] = True
            if st.get("warm"):
                quality = judge(*qv, T) if kind == "img" else ("ok" if qv[0] >= T["aud_snr"] else "bad")
                adapt(st, c, a, quality)
            if kind == "img" and c > 0.95:
                st["forge"] = min(cfg["image"]["forge_weight"], st["forge"] + 0.02)
            elif kind == "img" and c < 0.9:
                st["forge"] = max(0.0, st["forge"] - 0.05)
            info = " ".join(f"{v:.4f}" for v in qv)
            print(f"{kind} step={st['step']} clean={c:.3f} attacked={a:.3f} strength={st['s']:.2f} wq={st['wq']:.2f} chất_lượng={info}", flush=True)
            hist = []
        if kind == "img" and st.get("warm") and st["step"] >= next_probe:
            enc.eval(); dec.eval()
            curriculum(st, cfg, enc, dec, pbatch, pmsg.repeat(8, 1), c)
            for n in st.get("lost", []):  # kiểu bị tụt được chọn nhiều hơn
                op = {"JPEG/WebP": "jpeg_webp", "H264/H265": "h264_h265", "Xoay+crop": "rotate_crop",
                      "Phối cảnh": "perspective", "Thu nhỏ": "resize", "Mờ": "blur", "Nhiễu": "noise",
                      "Màu": "color", "Che vùng": "erase", "Chụp màn hình (chuỗi)": "screen"}.get(n, n)
                if op in bandit.err:
                    bandit.err[op] = min(0.5, bandit.err[op] + 0.1)
            enc.train(); dec.train()
            next_probe = st["step"] + cfg["curriculum"]["every"]
        if time.time() - last_save > 600:
            st["bandit"] = bandit.err; save(); last_save = time.time()
    st["bandit"] = bandit.err

def overfit_test(cfg, data, dev, max_steps=1500, goal=0.9):
    """1 batch ảnh cố định, tin ngẫu nhiên mỗi bước, không tấn công. Không học được thì dừng ngay.
    Dùng model tạm, không đụng vào model thật. Tin phải đổi liên tục để bộ giải mã không học vẹt theo ảnh."""
    m = build(cfg, dev)
    enc, dec = m["ie"], m["id"]
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.net.parameters()) + list(dec.head.parameters()), cfg["image"]["lr"])
    x = data.batch(8, dev)
    acc = 0.0
    for step in range(1, max_steps + 1):
        msg = torch.randint(0, 2, (len(x), cfg["nbits"]), device=dev).float()
        y = (x + enc(x, msg)).clamp(0, 1)
        y = y + ((y * 255).round() / 255 - y).detach()
        logits = dec(y)  # STN khởi tạo đồng nhất và không được cập nhật
        loss = F.binary_cross_entropy_with_logits(logits, msg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
        opt.step()
        acc = 0.9 * acc + 0.1 * ((logits > 0) == (msg > 0.5)).float().mean().item()
        if step % 50 == 0:
            print(f"overfit step={step} loss={loss.item():.4f} acc={acc:.3f}", flush=True)
        if acc > goal:
            print(f"overfit ĐẠT sau {step} bước", flush=True)
            return
    raise SystemExit(f"overfit THẤT BẠI: acc={acc:.3f} sau {max_steps} bước. Lỗi ở code/kiến trúc, không train tiếp.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=90)
    args = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state, m = load_state(), build(cfg, dev)
    par = lambda *k: [p for n in k for p in m[n].parameters()]
    stn = list(m["id"].stn.parameters())
    base = [p for p in par("ie", "id") if all(p is not s for s in stn)]  # giữ nguyên nhóm cũ để nạp được optimizer cũ
    opt = {"img": torch.optim.AdamW(base, cfg["image"]["lr"]),
           "stn": torch.optim.AdamW(stn, cfg["image"]["lr"]),
           "aud": torch.optim.AdamW(par("ae", "ad"), cfg["audio"]["lr"]),
           "img_atk": torch.optim.Adam(par("iatk"), 1e-4), "aud_atk": torch.optim.Adam(par("aatk"), 1e-4)}
    if CKPT.exists():
        c = torch.load(CKPT, map_location=dev, weights_only=False)
        reset = c.get("img_gen", 1) < IMG_GEN
        if reset:  # giữ trọng số ảnh mới khởi tạo, chỉ nạp âm thanh
            for k in IMG_MODELS:
                c["models"][k] = m[k].state_dict()
            Path("ckpt/best.pt").unlink(missing_ok=True)
            print("Đặt lại phần ảnh, giữ phần âm thanh", flush=True)
        load_models(m, c["models"])
        for k in opt:
            if k in c["opt"] and not (reset and k in IMG_OPTS):
                opt[k].load_state_dict(c["opt"][k])
    elif state["round"] > 0:
        raise SystemExit("state.json báo đã train nhưng thiếu checkpoint: dừng để không mất tiến độ")
    CKPT.parent.mkdir(exist_ok=True)
    def save():
        torch.save({"img_gen": IMG_GEN, "models": {k: v.state_dict() for k, v in m.items()},
                    "opt": {k: v.state_dict() for k, v in opt.items()}}, CKPT)
        STATE.write_text(json.dumps(state, indent=1))
    noise, rir = np.load("data/noise.npy"), np.load("data/rir.npy")
    with trusted_load():
        perc = lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False)
    if not state["img"].get("overfit_ok"):
        overfit_test(cfg, Images(), dev)
        state["img"]["overfit_ok"] = True
    half = args.minutes * 30
    run_phase("img", half, cfg, m, opt, state["img"], Images(), dev, perc, save)
    run_phase("aud", half, cfg, m, opt, state["aud"], Audio(), dev, AudioBank(noise, rir), save)
    state["round"] += 1
    save()

if __name__ == "__main__":
    main()

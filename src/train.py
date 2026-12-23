import argparse, json, random, time, yaml
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ms_ssim
import lpips
from .compat import trusted_load
from .models import ImageEncoder, ImageDecoder, AudioEncoder, AudioDecoder, Attacker
from .attacks import IMAGE_OPS, AudioBank, Bandit

CKPT, STATE = Path("ckpt/last.pt"), Path("state.json")

def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {
        "round": 0, "done": False, "reason": "", "best": -1e9, "stale": 0,
        "img": {"s": 0.0, "wq": 0.2, "step": 0, "bandit": {}},
        "aud": {"s": 0.0, "wq": 0.2, "step": 0, "bandit": {}}}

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

def adapt(st, clean_acc, att_acc, quality_ok):
    """Tự điều khiển: đọc được -> tăng tấn công; chất lượng kém -> tăng trọng số chất lượng."""
    if clean_acc > 0.95 and att_acc > 0.85:
        st["s"] = min(1.0, st["s"] + 0.05)
    elif att_acc < 0.65:
        st["s"] = max(0.1 if clean_acc > 0.9 else 0.0, st["s"] - 0.02)
    if clean_acc > 0.95 and not quality_ok:
        st["wq"] = min(20.0, st["wq"] * 1.08)
    elif clean_acc < 0.85:
        st["wq"] = max(0.1, st["wq"] * 0.9)

def run_phase(kind, seconds, cfg, m, opt, st, data, dev, extra, save):
    enc, dec, atk = (m["ie"], m["id"], m["iatk"]) if kind == "img" else (m["ae"], m["ad"], m["aatk"])
    main_opt, atk_opt = opt[kind], opt[kind + "_atk"]
    bs = cfg["image" if kind == "img" else "audio"]["batch"]
    if dev == "cpu":
        bs = max(4, bs // 2)
    bandit = Bandit(IMAGE_OPS if kind == "img" else extra.ops(), st["bandit"])
    end, hist, last_save = time.time() + seconds, [], time.time()
    while time.time() < end:
        x = data.batch(bs, dev)
        msg = torch.randint(0, 2, (len(x), cfg["nbits"]), device=dev).float()
        if kind == "img":
            res = enc(x, msg)
            y = (x + res).clamp(0, 1)
            q = F.mse_loss(y, x) * 500 + extra(y * 2 - 1, x * 2 - 1).mean() + (1 - ms_ssim(y, x, data_range=1, win_size=7))
            # phạt nhiễu đơn lẻ lộ ra khi phóng to
            q = q + res.abs().amax((1, 2, 3)).mean() * 2
            qok = -10 * torch.log10(F.mse_loss(y, x)).item() >= cfg["targets"]["img_psnr"]
        else:
            y = embed_audio(enc, x, msg)
            S0, S1 = stft(x).abs(), stft(y).abs()
            q = F.l1_loss(torch.log(S1 + 1e-3), torch.log(S0 + 1e-3)) * 10 + \
                F.l1_loss(y, x) / (x.abs().mean() + 1e-4) * 3
            snr = 10 * torch.log10(x.pow(2).sum(-1) / ((y - x).pow(2).sum(-1) + 1e-9)).mean().item()
            qok = snr >= cfg["targets"]["aud_snr"]
        z, used = bandit.apply(y, st["s"], atk)
        logits = dec(z.clamp(0, 1) if kind == "img" else stft(z).abs()[:, None])
        bce = F.binary_cross_entropy_with_logits(logits, msg)
        # khởi động: bỏ hẳn loss chất lượng cho tới khi giải mã đọc được tin
        # warm: tăng dần loss chất lượng qua 2000 bước để encoder không tụt về 0
        if st.get("warm"):
            st["ramp"] = min(1.0, st.get("ramp", 0.0) + 1 / 2000)
        loss = bce * 5 + q * st["wq"] * st.get("ramp", 0.0)
        main_opt.zero_grad(set_to_none=True); atk_opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            for g in main_opt.param_groups:
                g["lr"] *= 0.5
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
        main_opt.step()
        if "learned" in used:  # đối kháng: attacker tối đa hoá lỗi (đảo gradient)
            for p in atk.parameters():
                if p.grad is not None:
                    p.grad.neg_()
            atk_opt.step()
        acc = ((logits > 0) == (msg > 0.5)).float().mean().item()
        bandit.update(used, 1 - acc)
        with torch.no_grad():
            if st["step"] % 20 == 0:
                clean = y if kind == "img" else stft(y).abs()[:, None]
                cacc = ((dec(clean) > 0) == (msg > 0.5)).float().mean().item()
                hist.append((cacc, acc, qok))
        st["step"] += 1
        if len(hist) >= 5:
            c, a, k = map(np.mean, zip(*hist))
            if c > 0.9:
                st["warm"] = True
            if st.get("warm"):
                adapt(st, c, a, k >= 0.5)
            print(f"{kind} step={st['step']} clean={c:.3f} attacked={a:.3f} strength={st['s']:.2f} wq={st['wq']:.2f}", flush=True)
            hist = []
        if time.time() - last_save > 600:
            st["bandit"] = bandit.err; save(); last_save = time.time()
    st["bandit"] = bandit.err

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=90)
    args = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state, m = load_state(), build(cfg, dev)
    par = lambda *k: [p for n in k for p in m[n].parameters()]
    opt = {"img": torch.optim.AdamW(par("ie", "id"), cfg["image"]["lr"]),
           "aud": torch.optim.AdamW(par("ae", "ad"), cfg["audio"]["lr"]),
           "img_atk": torch.optim.Adam(par("iatk"), 1e-4), "aud_atk": torch.optim.Adam(par("aatk"), 1e-4)}
    if CKPT.exists():
        c = torch.load(CKPT, map_location=dev, weights_only=False)
        for k in m: m[k].load_state_dict(c["models"][k])
        for k in opt: opt[k].load_state_dict(c["opt"][k])
    elif state["round"] > 0:
        raise SystemExit("state.json báo đã train nhưng thiếu checkpoint: dừng để không mất tiến độ")
    CKPT.parent.mkdir(exist_ok=True)
    def save():
        torch.save({"models": {k: v.state_dict() for k, v in m.items()},
                    "opt": {k: v.state_dict() for k, v in opt.items()}}, CKPT)
        STATE.write_text(json.dumps(state, indent=1))
    noise, rir = np.load("data/noise.npy"), np.load("data/rir.npy")
    with trusted_load():
        perc = lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False)
    half = args.minutes * 30
    run_phase("img", half, cfg, m, opt, state["img"], Images(), dev, perc, save)
    run_phase("aud", half, cfg, m, opt, state["aud"], Audio(), dev, AudioBank(noise, rir), save)
    state["round"] += 1
    save()

if __name__ == "__main__":
    main()

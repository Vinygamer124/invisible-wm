"""Xuất ONNX (fp32, fp16, int8) + pth, đo dung lượng, độ trễ và độ khớp bit."""
import json, time, yaml, shutil
from pathlib import Path
import numpy as np, torch, onnx, onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import quantize_dynamic, QuantType
from .train import build

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    m = build(cfg, "cpu")
    c = torch.load("ckpt/best.pt", map_location="cpu", weights_only=False)
    for k in m: m[k].load_state_dict(c["models"][k]); m[k].eval()
    out = Path("export"); shutil.rmtree(out, ignore_errors=True); out.mkdir()
    img, bits, mag = torch.rand(1, 3, 256, 256), torch.randint(0, 2, (1, 64)).float(), torch.rand(1, 1, 257, 126)
    specs = {"image_encoder": (m["ie"], (img, bits), ["image", "bits"]),
             "image_decoder": (m["id"], (img,), ["image"]),
             "audio_encoder": (m["ae"], (mag, bits), ["mag", "bits"]),
             "audio_decoder": (m["ad"], (mag,), ["mag"])}
    info = {}
    for name, (net, inp, names) in specs.items():
        base = out / f"{name}_fp32.onnx"
        torch.onnx.export(net, inp, str(base), input_names=names, output_names=["out"], opset_version=17,
                          dynamic_axes={n: {0: "b"} for n in names + ["out"]}, dynamo=False)
        for tag, make in (("fp16", lambda f: onnx.save(float16.convert_float_to_float16(onnx.load(str(base)), keep_io_types=True), f)),
                          ("int8", lambda f: quantize_dynamic(str(base), f, weight_type=QuantType.QUInt8))):
            try:
                make(str(out / f"{name}_{tag}.onnx"))
            except Exception as e:
                info[f"{name}_{tag}"] = f"lỗi lượng tử hoá: {e}"
        ref = None
        for p in ("fp32", "fp16", "int8"):
            f = out / f"{name}_{p}.onnx"
            feed = {n: v.numpy() for n, v in zip(names, inp)}
            try:
                s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
                t = time.time(); r = s.run(None, feed)[0]; ms = (time.time() - t) * 1000
            except Exception as e:
                info[f.name] = f"không chạy được: {e}"; f.unlink(missing_ok=True); continue
            ref = r if ref is None else ref
            info[f.name] = {"MB": round(f.stat().st_size / 1e6, 2), "ms": round(ms, 1),
                            "sai_lech_so_voi_fp32": float(np.abs(r - ref).mean())}
    torch.save({k: m[k].state_dict() for k in ("ie", "id", "ae", "ad")}, out / "watermark.pth")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()

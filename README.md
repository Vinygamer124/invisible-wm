# Invisible Watermark (ảnh · video · âm thanh)

## Chạy
1. Tạo repo mới, đẩy toàn bộ file này lên nhánh mặc định.
2. Settings → Actions → General → Workflow permissions → **Read and write**.
3. Actions → **1-setup** → Run workflow. Nó tải dữ liệu rồi tự gọi **2-train**, train nối vòng đến khi dừng.
4. Model ở Release `model` (ONNX fp32/fp16/int8 + pth).

Muốn dừng: tắt workflow `2-train` hoặc huỷ run. Train lại từ đầu: xoá `state.json` và Release `checkpoint`.

## Dùng
```bash
pip install numpy pillow onnxruntime     # cần thêm ffmpeg
unzip model.zip -d export
python wm.py embed  goc.mp4 da_nhung.mp4 --key "khoa-bi-mat-dai" --id 1234
python wm.py detect da_nhung.mp4 --key "khoa-bi-mat-dai"
```

## Giới hạn cần biết
- Runner miễn phí của GitHub chỉ có CPU: train tới chất lượng cao có thể mất rất nhiều vòng hoặc không đạt. Nên dùng runner GPU self-hosted.
- Không thuỷ vân nào chịu được mọi tấn công (tái tạo bằng AI sinh ảnh, crop quá nhỏ, cắt ghép mạnh...). "Không thấy được" được đo bằng chỉ số, không phải bảo đảm tuyệt đối.
- Analog hole được **giả lập** khi train; hãy tự thử bằng loa + micro, màn hình + camera thật.
- Video: xoay/crop mạnh và đổi tốc độ làm giảm khả năng đọc. Âm thanh cần ít nhất 1 giây, càng dài càng chắc.
- Key bảo vệ nội dung payload và việc xác thực; ai có model vẫn có thể cố xoá thuỷ vân. Giữ model riêng tư nếu cần chống xoá.
- Repo public thì dataset, model trong Release cũng public. Kiểm tra giấy phép dataset trước khi dùng thương mại.

<!--REPORT-->
## Báo cáo vòng 3 (2026-12-24 04:30 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.60, âm thanh 0.00 · đạt 1/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 33.4575 |
| SSIM | 0.9779 |
| MS-SSIM | 0.9755 |
| LPIPS | 0.0815 |
| DISTS | 0.1342 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 17.269 |
| SI-SDR | 17.585 |
| LSD | 1.501 |
| PESQ | 4.530 |
| STOI | 0.971 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 98.9% | 1.1% |
| JPEG/WebP | 98.4% | 1.6% |
| H264/H265 | 94.0% | 6.0% |
| Xoay+crop | 69.3% | 30.7% |
| Phối cảnh | 69.9% | 30.1% |
| Thu nhỏ | 98.9% | 1.1% |
| Mờ | 98.9% | 1.1% |
| Nhiễu | 98.8% | 1.2% |
| Màu | 97.7% | 2.3% |
| Che vùng | 98.0% | 2.0% |
| Chụp màn hình (chuỗi) | 84.2% | 15.8% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 82.0% | 18.0% |
| MP3/AAC/Opus | 81.1% | 18.9% |
| Nhiễu nền | 77.3% | 22.7% |
| Lọc + EQ | 81.9% | 18.1% |
| Đổi tốc độ | 80.3% | 19.7% |
| Lệch thời điểm | 81.2% | 18.8% |
| Analog hole (giả lập) | 71.2% | 28.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 93.8% | 98.5% |
| Tái tạo SD-VAE | 65.6% | 95.9% |
| Tái tạo SD-VAE 2 lần | 59.4% | 95.0% |
| Attacker tự học | 93.8% | 98.5% |
| PGD hộp trắng (eps 4/255) | 0.0% | 61.5% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 70.5% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 80.5% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 79.8% |
| Attacker tự học | 0.0% | 80.4% |
| PGD hộp trắng (eps 0.002) | 0.0% | 38.2% |

### Bằng chứng
| Trước | Sau | Sai khác ×20 |
|---|---|---|
| ![](reports/img0_before.png) | ![](reports/img0_after.png) | ![](reports/img0_diff_x20.png) |
| ![](reports/img1_before.png) | ![](reports/img1_after.png) | ![](reports/img1_diff_x20.png) |
| ![](reports/img2_before.png) | ![](reports/img2_after.png) | ![](reports/img2_diff_x20.png) |

Phóng to 6 lần (trái: gốc, phải: đã nhúng)

![](reports/img0_zoom.png)

![](reports/spectrogram.png)

[Audio trước](reports/audio_before.wav) · [Audio sau](reports/audio_after.wav) · [Video trước](reports/video_before.mp4) · [Video sau](reports/video_after.mp4) · [Video + âm thanh đã nhúng](reports/video_av_after.mp4)
<!--/REPORT-->

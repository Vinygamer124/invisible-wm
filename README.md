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
# --strength 0.25..3 (mặc định 1): 1.5 => PSNR ảnh giảm ~3,5 dB, 0.7 => tăng ~3 dB
python wm.py embed goc.png ra.png --key "khoa-bi-mat-dai" --id 1234 --strength 1.3
python -m tests.smoke     # thử nhanh các hàm tấn công (cần torch + ffmpeg)
```

## Video showcase
Tự chạy sau mỗi vòng train (hoặc Actions → **3-showcase** → Run workflow). Video 1080p nằm ở Release `showcase`.
Chép ảnh, video, âm thanh của bạn vào `showcase/media/` để video đẹp hơn (`music.mp3` để thay nhạc nền).
Kết quả đọc được/không đọc được trong video là kết quả đọc thật.

## Train tiếp từ checkpoint cũ
Chép đè mã mới, **giữ nguyên** `state.json` và Release `checkpoint` (nên tải một bản sao trước), rồi chạy **2-train**.
Vòng đầu sẽ đo mốc "trước" vào `reports/before.json`.

## Giới hạn cần biết
- Runner miễn phí của GitHub chỉ có CPU: train tới chất lượng cao có thể mất rất nhiều vòng hoặc không đạt. Nên dùng runner GPU self-hosted.
- Không thuỷ vân nào chịu được mọi tấn công (tái tạo bằng AI sinh ảnh, crop quá nhỏ, cắt ghép mạnh...). "Không thấy được" được đo bằng chỉ số, không phải bảo đảm tuyệt đối.
- Analog hole được **giả lập** khi train; hãy tự thử bằng loa + micro, màn hình + camera thật.
- Video: xoay/crop mạnh và đổi tốc độ làm giảm khả năng đọc. Âm thanh cần ít nhất 1 giây, càng dài càng chắc.
- Key bảo vệ nội dung payload và việc xác thực; ai có model vẫn có thể cố xoá thuỷ vân. Giữ model riêng tư nếu cần chống xoá.
- Repo public thì dataset, model trong Release cũng public. Kiểm tra giấy phép dataset trước khi dùng thương mại.

<!--SHOWCASE-->
## Showcase
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798212442)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 8 (2026-12-25 16:31 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 43.6470 |
| SSIM | 0.9969 |
| MS-SSIM | 0.9973 |
| LPIPS | 0.0123 |
| DISTS | 0.0316 |
| Dồn cục (ô mạnh nhất / TB) | 2.1125 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 25.643 |
| SI-SDR | 25.711 |
| LSD | 1.060 |
| PESQ | 4.607 |
| STOI | 0.996 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 43.6296 |
| SSIM | 0.9977 | 0.9969 |
| LPIPS | 0.0126 | 0.0126 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 94.1% | 94.1% | 76.0% | 50.0% |
| JPEG/WebP | 90.5% | 84.9% | 83.8% | 20.8% | 6.2% |
| H264/H265 | 79.1% | 70.1% | 64.5% | 3.1% | 0.0% |
| Xoay+crop | 58.1% | 58.3% | 53.2% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 58.3% | 52.2% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 94.0% | 94.0% | 74.0% | 50.0% |
| Mờ | 96.2% | 93.8% | 93.8% | 70.8% | 49.0% |
| Nhiễu | 94.5% | 90.1% | 90.1% | 49.0% | 19.8% |
| Màu | 94.1% | 91.5% | 91.2% | 52.1% | 41.7% |
| Che vùng | 94.8% | 92.2% | 92.2% | 56.2% | 36.5% |
| Chụp màn hình (chuỗi) | 68.5% | 66.2% | 57.6% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 93.7% | 93.7% | 62.5% | 44.8% |
| lens *(mới)* | 72.2% | 73.0% | 67.8% | 12.5% | 14.6% |
| rot90 *(mới)* | 51.1% | 49.9% | 94.1% | 76.0% | 50.0% |
| vflip *(mới)* | 51.5% | 50.0% | 94.1% | 76.0% | 50.0% |
| gray *(mới)* | 95.0% | 91.7% | 91.7% | 55.2% | 29.2% |
| hue *(mới)* | 60.8% | 62.4% | 61.2% | 2.1% | 2.1% |
| channel_swap *(mới)* | 52.4% | 56.6% | 57.7% | 10.4% | 8.3% |
| small_crop *(mới)* | 57.1% | 53.4% | 53.6% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 78.6% | 78.1% | 2.1% | 1.0% |
| collage *(mới)* | 96.3% | 93.7% | 93.7% | 68.8% | 38.5% |
| salt_pepper *(mới)* | 96.5% | 94.1% | 94.1% | 72.9% | 47.9% |
| vignette *(mới)* | 96.5% | 93.8% | 93.8% | 72.9% | 42.7% |
| upscale_sharpen *(mới)* | 96.7% | 94.1% | 94.1% | 75.0% | 49.0% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 63.3% | 54.8% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở H264/H265.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 92.1% | 7.9% |
| MP3/AAC/Opus | 90.5% | 9.5% |
| Nhiễu nền | 86.5% | 13.5% |
| Lọc + EQ | 91.8% | 8.2% |
| Đổi tốc độ | 87.6% | 12.4% |
| Lệch thời điểm | 91.3% | 8.7% |
| Analog hole (giả lập) | 68.2% | 31.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 50.0% | 94.1% |
| Tái tạo SD-VAE | 0.0% | 70.3% |
| Tái tạo SD-VAE 2 lần | 1.0% | 68.4% |
| Attacker tự học | 6.2% | 86.6% |
| PGD hộp trắng (eps 4/255) | 0.0% | 23.7% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 28.4% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 71.9% | 94.7% |
| Dựng lại pha (Griffin-Lim) | 56.2% | 94.3% |
| Attacker tự học | 71.9% | 94.7% |
| PGD hộp trắng (eps 0.002) | 0.0% | 27.4% |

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

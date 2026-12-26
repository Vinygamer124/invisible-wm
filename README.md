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

<<<<<<< HEAD
=======
<!--SHOWCASE-->
## Showcase
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798259748)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

>>>>>>> branch 'main' of https://github.com/Vinygamer124/invisible-wm.git
<!--REPORT-->
## Báo cáo vòng 12 (2026-12-26 03:54 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.50 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 44.1817 |
| SSIM | 0.9952 |
| MS-SSIM | 0.9957 |
| LPIPS | 0.0187 |
| DISTS | 0.0431 |
| Dồn cục (ô mạnh nhất / TB) | 1.8147 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 20.504 |
| SI-SDR | 20.817 |
| LSD | 1.346 |
| PESQ | 4.571 |
| STOI | 0.992 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 44.1931 |
| SSIM | 0.9977 | 0.9952 |
| LPIPS | 0.0126 | 0.0182 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 95.9% | 95.9% | 76.0% | 70.8% |
| JPEG/WebP | 90.5% | 86.8% | 84.1% | 20.8% | 14.6% |
| H264/H265 | 79.1% | 70.2% | 64.5% | 3.1% | 2.1% |
| Xoay+crop | 58.1% | 63.2% | 52.8% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 62.7% | 53.8% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 96.0% | 96.0% | 74.0% | 71.9% |
| Mờ | 96.2% | 95.9% | 95.9% | 70.8% | 70.8% |
| Nhiễu | 94.5% | 92.3% | 92.3% | 49.0% | 33.3% |
| Màu | 94.1% | 93.0% | 92.7% | 52.1% | 52.1% |
| Che vùng | 94.8% | 94.1% | 93.7% | 56.2% | 50.0% |
| Chụp màn hình (chuỗi) | 68.5% | 70.4% | 59.5% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 94.6% | 94.6% | 62.5% | 56.2% |
| lens *(mới)* | 72.2% | 79.4% | 72.7% | 12.5% | 17.7% |
| rot90 *(mới)* | 51.1% | 51.7% | 95.9% | 76.0% | 70.8% |
| vflip *(mới)* | 51.5% | 48.3% | 95.9% | 76.0% | 70.8% |
| gray *(mới)* | 95.0% | 94.1% | 94.1% | 55.2% | 54.2% |
| hue *(mới)* | 60.8% | 62.1% | 60.0% | 2.1% | 3.1% |
| channel_swap *(mới)* | 52.4% | 57.9% | 56.7% | 10.4% | 10.4% |
| small_crop *(mới)* | 57.1% | 56.6% | 54.2% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 86.0% | 85.9% | 2.1% | 7.3% |
| collage *(mới)* | 96.3% | 95.4% | 95.4% | 68.8% | 63.5% |
| salt_pepper *(mới)* | 96.5% | 95.8% | 95.8% | 72.9% | 66.7% |
| vignette *(mới)* | 96.5% | 95.8% | 95.8% | 72.9% | 70.8% |
| upscale_sharpen *(mới)* | 96.7% | 95.9% | 95.9% | 75.0% | 70.8% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 71.9% | 59.7% | 0.0% | 1.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở H264/H265, vflip.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 94.9% | 5.1% |
| MP3/AAC/Opus | 93.9% | 6.1% |
| Nhiễu nền | 91.4% | 8.6% |
| Lọc + EQ | 94.8% | 5.2% |
| Đổi tốc độ | 90.7% | 9.3% |
| Lệch thời điểm | 94.8% | 5.2% |
| Analog hole (giả lập) | 74.8% | 25.2% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 70.8% | 95.9% |
| Tái tạo SD-VAE | 2.1% | 70.7% |
| Tái tạo SD-VAE 2 lần | 1.0% | 69.2% |
| Attacker tự học | 5.2% | 84.0% |
| PGD hộp trắng (eps 4/255) | 0.0% | 22.0% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 37.5% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 89.1% | 96.5% |
| Dựng lại pha (Griffin-Lim) | 82.8% | 96.5% |
| Attacker tự học | 89.1% | 96.5% |
| PGD hộp trắng (eps 0.002) | 0.0% | 32.6% |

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

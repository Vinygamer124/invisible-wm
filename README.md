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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798204906)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 7 (2026-12-25 15:06 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 42.8467 |
| SSIM | 0.9973 |
| MS-SSIM | 0.9977 |
| LPIPS | 0.0108 |
| DISTS | 0.0295 |
| Dồn cục (ô mạnh nhất / TB) | 2.1578 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 24.753 |
| SI-SDR | 24.869 |
| LSD | 1.080 |
| PESQ | 4.606 |
| STOI | 0.996 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 42.8161 |
| SSIM | 0.9977 | 0.9973 |
| LPIPS | 0.0126 | 0.0113 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 93.0% | 93.0% | 76.0% | 33.3% |
| JPEG/WebP | 90.5% | 83.9% | 83.3% | 20.8% | 6.2% |
| H264/H265 | 79.1% | 69.8% | 63.3% | 3.1% | 0.0% |
| Xoay+crop | 58.1% | 54.4% | 51.6% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 55.1% | 50.6% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 93.1% | 93.1% | 74.0% | 33.3% |
| Mờ | 96.2% | 92.9% | 92.9% | 70.8% | 33.3% |
| Nhiễu | 94.5% | 89.1% | 89.1% | 49.0% | 8.3% |
| Màu | 94.1% | 90.5% | 90.3% | 52.1% | 24.0% |
| Che vùng | 94.8% | 91.6% | 91.6% | 56.2% | 28.1% |
| Chụp màn hình (chuỗi) | 68.5% | 63.3% | 58.2% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 92.5% | 92.5% | 62.5% | 35.4% |
| lens *(mới)* | 72.2% | 66.0% | 62.4% | 12.5% | 9.4% |
| rot90 *(mới)* | 51.1% | 46.8% | 93.0% | 76.0% | 33.3% |
| vflip *(mới)* | 51.5% | 47.2% | 93.0% | 76.0% | 33.3% |
| gray *(mới)* | 95.0% | 90.6% | 90.6% | 55.2% | 20.8% |
| hue *(mới)* | 60.8% | 59.0% | 58.9% | 2.1% | 2.1% |
| channel_swap *(mới)* | 52.4% | 51.5% | 55.0% | 10.4% | 5.2% |
| small_crop *(mới)* | 57.1% | 53.1% | 52.9% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 76.4% | 76.0% | 2.1% | 1.0% |
| collage *(mới)* | 96.3% | 92.5% | 92.5% | 68.8% | 33.3% |
| salt_pepper *(mới)* | 96.5% | 92.7% | 92.7% | 72.9% | 32.3% |
| vignette *(mới)* | 96.5% | 92.6% | 92.6% | 72.9% | 32.3% |
| upscale_sharpen *(mới)* | 96.7% | 93.0% | 93.0% | 75.0% | 34.4% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 58.5% | 52.2% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở JPEG/WebP, H264/H265, Xoay+crop, Chụp màn hình (chuỗi), lens, rot90, vflip.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 90.9% | 9.1% |
| MP3/AAC/Opus | 89.7% | 10.3% |
| Nhiễu nền | 85.9% | 14.1% |
| Lọc + EQ | 90.4% | 9.6% |
| Đổi tốc độ | 86.8% | 13.2% |
| Lệch thời điểm | 90.5% | 9.5% |
| Analog hole (giả lập) | 67.6% | 32.4% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 33.3% | 93.0% |
| Tái tạo SD-VAE | 1.0% | 69.2% |
| Tái tạo SD-VAE 2 lần | 1.0% | 67.4% |
| Attacker tự học | 1.0% | 86.7% |
| PGD hộp trắng (eps 4/255) | 0.0% | 25.1% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 20.5% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 39.1% | 94.1% |
| Dựng lại pha (Griffin-Lim) | 42.2% | 93.9% |
| Attacker tự học | 40.6% | 94.2% |
| PGD hộp trắng (eps 0.002) | 0.0% | 29.2% |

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

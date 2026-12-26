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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798280030)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

>>>>>>> branch 'main' of https://github.com/Vinygamer124/invisible-wm.git
<!--REPORT-->
## Báo cáo vòng 13 (2026-12-26 09:40 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.40, âm thanh 1.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 44.3318 |
| SSIM | 0.9947 |
| MS-SSIM | 0.9952 |
| LPIPS | 0.0204 |
| DISTS | 0.0434 |
| Dồn cục (ô mạnh nhất / TB) | 1.9099 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 19.285 |
| SI-SDR | 20.098 |
| LSD | 1.419 |
| PESQ | 4.529 |
| STOI | 0.991 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 44.3209 |
| SSIM | 0.9977 | 0.9946 |
| LPIPS | 0.0126 | 0.0203 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 97.3% | 97.3% | 76.0% | 80.2% |
| JPEG/WebP | 90.5% | 87.8% | 87.5% | 20.8% | 18.8% |
| H264/H265 | 79.1% | 71.0% | 65.8% | 3.1% | 2.1% |
| Xoay+crop | 58.1% | 65.5% | 55.0% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 63.6% | 55.6% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 97.2% | 97.2% | 74.0% | 79.2% |
| Mờ | 96.2% | 97.0% | 97.0% | 70.8% | 80.2% |
| Nhiễu | 94.5% | 93.0% | 93.0% | 49.0% | 39.6% |
| Màu | 94.1% | 93.7% | 92.9% | 52.1% | 61.5% |
| Che vùng | 94.8% | 95.3% | 95.3% | 56.2% | 64.6% |
| Chụp màn hình (chuỗi) | 68.5% | 72.0% | 61.5% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 96.2% | 96.0% | 62.5% | 72.9% |
| lens *(mới)* | 72.2% | 81.4% | 76.4% | 12.5% | 22.9% |
| rot90 *(mới)* | 51.1% | 50.0% | 97.3% | 76.0% | 80.2% |
| vflip *(mới)* | 51.5% | 53.2% | 97.3% | 76.0% | 80.2% |
| gray *(mới)* | 95.0% | 94.6% | 94.0% | 55.2% | 58.3% |
| hue *(mới)* | 60.8% | 64.3% | 62.4% | 2.1% | 5.2% |
| channel_swap *(mới)* | 52.4% | 57.3% | 57.5% | 10.4% | 13.5% |
| small_crop *(mới)* | 57.1% | 57.1% | 54.9% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 90.6% | 89.9% | 2.1% | 29.2% |
| collage *(mới)* | 96.3% | 97.0% | 97.0% | 68.8% | 74.0% |
| salt_pepper *(mới)* | 96.5% | 97.1% | 97.1% | 72.9% | 78.1% |
| vignette *(mới)* | 96.5% | 97.2% | 97.2% | 72.9% | 82.3% |
| upscale_sharpen *(mới)* | 96.7% | 97.2% | 97.2% | 75.0% | 80.2% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 73.3% | 64.7% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở H264/H265.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 94.6% | 5.4% |
| MP3/AAC/Opus | 94.0% | 6.0% |
| Nhiễu nền | 92.2% | 7.8% |
| Lọc + EQ | 94.3% | 5.7% |
| Đổi tốc độ | 90.2% | 9.8% |
| Lệch thời điểm | 94.6% | 5.4% |
| Analog hole (giả lập) | 76.5% | 23.5% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 80.2% | 97.3% |
| Tái tạo SD-VAE | 2.1% | 70.9% |
| Tái tạo SD-VAE 2 lần | 1.0% | 69.9% |
| Attacker tự học | 5.2% | 77.6% |
| PGD hộp trắng (eps 4/255) | 0.0% | 31.1% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 19.3% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 92.2% | 98.0% |
| Dựng lại pha (Griffin-Lim) | 92.2% | 97.6% |
| Attacker tự học | 92.2% | 98.0% |
| PGD hộp trắng (eps 0.002) | 0.0% | 37.5% |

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

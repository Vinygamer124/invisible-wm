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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798235165)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

>>>>>>> branch 'main' of https://github.com/Vinygamer124/invisible-wm.git
<!--REPORT-->
<<<<<<< HEAD
_Chưa có báo cáo. Sẽ tự cập nhật sau vòng train đầu tiên._
=======
## Báo cáo vòng 11 (2026-12-25 21:23 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 44.3122 |
| SSIM | 0.9952 |
| MS-SSIM | 0.9955 |
| LPIPS | 0.0188 |
| DISTS | 0.0425 |
| Dồn cục (ô mạnh nhất / TB) | 2.0068 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 25.570 |
| SI-SDR | 25.629 |
| LSD | 1.089 |
| PESQ | 4.602 |
| STOI | 0.996 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 44.3185 |
| SSIM | 0.9977 | 0.9952 |
| LPIPS | 0.0126 | 0.0187 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 92.0% | 92.0% | 76.0% | 28.1% |
| JPEG/WebP | 90.5% | 84.4% | 83.3% | 20.8% | 9.4% |
| H264/H265 | 79.1% | 67.6% | 60.9% | 3.1% | 2.1% |
| Xoay+crop | 58.1% | 58.8% | 51.5% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 59.9% | 53.3% | 0.0% | 1.0% |
| Thu nhỏ | 96.8% | 91.8% | 91.8% | 74.0% | 28.1% |
| Mờ | 96.2% | 91.8% | 91.8% | 70.8% | 29.2% |
| Nhiễu | 94.5% | 88.0% | 88.0% | 49.0% | 9.4% |
| Màu | 94.1% | 88.9% | 88.3% | 52.1% | 19.8% |
| Che vùng | 94.8% | 89.9% | 89.5% | 56.2% | 16.7% |
| Chụp màn hình (chuỗi) | 68.5% | 67.4% | 59.1% | 0.0% | 1.0% |
| motion_blur *(mới)* | 96.0% | 92.2% | 92.2% | 62.5% | 28.1% |
| lens *(mới)* | 72.2% | 70.5% | 63.8% | 12.5% | 5.2% |
| rot90 *(mới)* | 51.1% | 48.8% | 92.0% | 76.0% | 28.1% |
| vflip *(mới)* | 51.5% | 48.2% | 92.0% | 76.0% | 28.1% |
| gray *(mới)* | 95.0% | 91.2% | 91.2% | 55.2% | 31.2% |
| hue *(mới)* | 60.8% | 60.5% | 60.3% | 2.1% | 1.0% |
| channel_swap *(mới)* | 52.4% | 56.0% | 55.7% | 10.4% | 4.2% |
| small_crop *(mới)* | 57.1% | 54.1% | 52.9% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 78.3% | 77.8% | 2.1% | 0.0% |
| collage *(mới)* | 96.3% | 91.6% | 91.6% | 68.8% | 24.0% |
| salt_pepper *(mới)* | 96.5% | 91.6% | 91.6% | 72.9% | 24.0% |
| vignette *(mới)* | 96.5% | 92.0% | 92.0% | 72.9% | 25.0% |
| upscale_sharpen *(mới)* | 96.7% | 91.8% | 91.8% | 75.0% | 26.0% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 64.7% | 56.0% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở JPEG/WebP, H264/H265, Nhiễu, lens, rot90, vflip.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 93.5% | 6.5% |
| MP3/AAC/Opus | 92.1% | 7.9% |
| Nhiễu nền | 88.4% | 11.6% |
| Lọc + EQ | 93.5% | 6.5% |
| Đổi tốc độ | 89.0% | 11.0% |
| Lệch thời điểm | 93.2% | 6.8% |
| Analog hole (giả lập) | 68.4% | 31.6% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 28.1% | 92.0% |
| Tái tạo SD-VAE | 0.0% | 68.3% |
| Tái tạo SD-VAE 2 lần | 0.0% | 66.4% |
| Attacker tự học | 0.0% | 82.3% |
| PGD hộp trắng (eps 4/255) | 0.0% | 23.1% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 11.4% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 79.7% | 95.8% |
| Dựng lại pha (Griffin-Lim) | 67.2% | 95.0% |
| Attacker tự học | 84.4% | 95.8% |
| PGD hộp trắng (eps 0.002) | 0.0% | 29.7% |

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
>>>>>>> branch 'main' of https://github.com/Vinygamer124/invisible-wm.git
<!--/REPORT-->

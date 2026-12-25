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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798175719)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 2 (2026-12-25 04:56 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.00, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 43.1264 |
| SSIM | 0.9966 |
| MS-SSIM | 0.9964 |
| LPIPS | 0.0157 |
| DISTS | 0.0279 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 16.805 |
| SI-SDR | 17.295 |
| LSD | 1.559 |
| PESQ | 4.502 |
| STOI | 0.985 |

### Trước / sau (cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | nan | 43.1223 |
| SSIM | nan | 0.9966 |
| LPIPS | nan | 0.0158 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | chưa đo | 97.2% | 97.2% | chưa đo | 81.2% |
| JPEG/WebP | chưa đo | 86.8% | 85.3% | chưa đo | 6.2% |
| H264/H265 | chưa đo | 75.8% | 68.9% | chưa đo | 0.0% |
| Xoay+crop | chưa đo | 53.6% | 52.2% | chưa đo | 0.0% |
| Phối cảnh | chưa đo | 53.1% | 52.0% | chưa đo | 0.0% |
| Thu nhỏ | chưa đo | 96.6% | 96.6% | chưa đo | 75.0% |
| Mờ | chưa đo | 96.0% | 95.1% | chưa đo | 64.6% |
| Nhiễu | chưa đo | 95.7% | 95.7% | chưa đo | 60.4% |
| Màu | chưa đo | 94.7% | 92.9% | chưa đo | 60.4% |
| Che vùng | chưa đo | 95.4% | 94.7% | chưa đo | 59.4% |
| Chụp màn hình (chuỗi) | chưa đo | 59.6% | 58.8% | chưa đo | 0.0% |
| motion_blur *(mới)* | chưa đo | 94.5% | 93.4% | chưa đo | 58.3% |
| lens *(mới)* | chưa đo | 66.9% | 66.4% | chưa đo | 8.3% |
| rot90 *(mới)* | chưa đo | 51.5% | 97.2% | chưa đo | 81.2% |
| vflip *(mới)* | chưa đo | 49.5% | 97.2% | chưa đo | 81.2% |
| gray *(mới)* | chưa đo | 96.2% | 95.3% | chưa đo | 70.8% |
| hue *(mới)* | chưa đo | 52.7% | 49.3% | chưa đo | 2.1% |
| channel_swap *(mới)* | chưa đo | 45.1% | 50.1% | chưa đo | 11.5% |
| small_crop *(mới)* | chưa đo | 52.1% | 52.9% | chưa đo | 0.0% |
| overlay *(mới)* | chưa đo | 75.6% | 66.5% | chưa đo | 1.0% |
| collage *(mới)* | chưa đo | 96.9% | 96.6% | chưa đo | 80.2% |
| salt_pepper *(mới)* | chưa đo | 97.0% | 97.0% | chưa đo | 81.2% |
| vignette *(mới)* | chưa đo | 97.0% | 96.5% | chưa đo | 78.1% |
| upscale_sharpen *(mới)* | chưa đo | 97.2% | 97.2% | chưa đo | 80.2% |

Không cập nhật best.pt: tụt quá ngưỡng ở channel_swap.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 79.8% | 20.2% |
| MP3/AAC/Opus | 78.9% | 21.1% |
| Nhiễu nền | 77.3% | 22.7% |
| Lọc + EQ | 79.5% | 20.5% |
| Đổi tốc độ | 78.5% | 21.5% |
| Lệch thời điểm | 79.4% | 20.6% |
| Analog hole (giả lập) | 67.0% | 33.0% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 81.2% | 97.2% |
| Tái tạo SD-VAE | 0.0% | 75.5% |
| Tái tạo SD-VAE 2 lần | 0.0% | 74.2% |
| Attacker tự học | 81.2% | 97.2% |
| PGD hộp trắng (eps 4/255) | 0.0% | 43.8% |

Báo nhầm trên ảnh sạch: 1/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 65.9% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 83.6% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 83.0% |
| Attacker tự học | 0.0% | 83.5% |
| PGD hộp trắng (eps 0.002) | 0.0% | 31.7% |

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

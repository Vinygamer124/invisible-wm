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
## Báo cáo vòng 3 (2026-12-25 06:51 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.20, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 42.9578 |
| SSIM | 0.9972 |
| MS-SSIM | 0.9970 |
| LPIPS | 0.0139 |
| DISTS | 0.0282 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 16.870 |
| SI-SDR | 17.639 |
| LSD | 1.561 |
| PESQ | 4.502 |
| STOI | 0.986 |

### Trước / sau (cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | nan | 42.9365 |
| SSIM | nan | 0.9973 |
| LPIPS | nan | 0.0141 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | chưa đo | 91.9% | 89.9% | chưa đo | 9.4% |
| JPEG/WebP | chưa đo | 88.7% | 84.4% | chưa đo | 8.3% |
| H264/H265 | chưa đo | 78.1% | 69.9% | chưa đo | 0.0% |
| Xoay+crop | chưa đo | 56.7% | 55.3% | chưa đo | 0.0% |
| Phối cảnh | chưa đo | 56.8% | 54.7% | chưa đo | 0.0% |
| Thu nhỏ | chưa đo | 91.9% | 90.0% | chưa đo | 11.5% |
| Mờ | chưa đo | 91.8% | 89.8% | chưa đo | 8.3% |
| Nhiễu | chưa đo | 90.1% | 87.6% | chưa đo | 6.2% |
| Màu | chưa đo | 89.6% | 86.8% | chưa đo | 5.2% |
| Che vùng | chưa đo | 90.5% | 88.3% | chưa đo | 6.2% |
| Chụp màn hình (chuỗi) | chưa đo | 66.8% | 61.6% | chưa đo | 0.0% |
| motion_blur *(mới)* | chưa đo | 92.3% | 89.7% | chưa đo | 11.5% |
| lens *(mới)* | chưa đo | 67.3% | 66.7% | chưa đo | 1.0% |
| rot90 *(mới)* | chưa đo | 52.5% | 89.9% | chưa đo | 9.4% |
| vflip *(mới)* | chưa đo | 51.4% | 89.9% | chưa đo | 9.4% |
| gray *(mới)* | chưa đo | 90.7% | 87.8% | chưa đo | 2.1% |
| hue *(mới)* | chưa đo | 52.1% | 50.9% | chưa đo | 0.0% |
| channel_swap *(mới)* | chưa đo | 44.1% | 51.9% | chưa đo | 0.0% |
| small_crop *(mới)* | chưa đo | 53.1% | 53.8% | chưa đo | 0.0% |
| overlay *(mới)* | chưa đo | 69.9% | 58.5% | chưa đo | 0.0% |
| collage *(mới)* | chưa đo | 91.5% | 89.8% | chưa đo | 5.2% |
| salt_pepper *(mới)* | chưa đo | 91.9% | 89.3% | chưa đo | 6.2% |
| vignette *(mới)* | chưa đo | 91.3% | 89.4% | chưa đo | 4.2% |
| upscale_sharpen *(mới)* | chưa đo | 91.9% | 89.9% | chưa đo | 8.3% |

Không cập nhật best.pt: tụt quá ngưỡng ở channel_swap.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 84.2% | 15.8% |
| MP3/AAC/Opus | 83.2% | 16.8% |
| Nhiễu nền | 81.1% | 18.9% |
| Lọc + EQ | 83.7% | 16.3% |
| Đổi tốc độ | 81.8% | 18.2% |
| Lệch thời điểm | 83.6% | 16.4% |
| Analog hole (giả lập) | 67.9% | 32.1% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 9.4% | 91.9% |
| Tái tạo SD-VAE | 1.0% | 79.2% |
| Tái tạo SD-VAE 2 lần | 1.0% | 77.2% |
| Attacker tự học | 5.2% | 91.7% |
| PGD hộp trắng (eps 4/255) | 0.0% | 43.2% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 3.4% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 81.8% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 81.8% |
| Attacker tự học | 0.0% | 81.7% |
| PGD hộp trắng (eps 0.002) | 0.0% | 31.8% |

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

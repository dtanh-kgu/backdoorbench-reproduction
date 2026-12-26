# Tái lập và mở rộng thực nghiệm BackdoorBench trên CIFAR-10

Bài tập nhóm 8, học phần Chuyên đề Chính sách và quản trị an ninh mạng (CTC003), cao học ngành Công nghệ Thông tin, Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ.

Thành viên: Danh Thế Anh (M5125001), Nguyễn Đặng Minh Hoàng (M5125003), Lê Bình Nguyên (M5125018).

Bài gốc: Wu et al. (2022), *BackdoorBench: A Comprehensive Benchmark of Backdoor Learning*, NeurIPS 2022 Datasets and Benchmarks. Mã gốc: <https://github.com/SCLBD/BackdoorBench>, commit `f02e353`.

> Đã chạy đủ seed 0, 1, 2 (75 việc) ngày 23/12/2026 trên Kaggle: 2 GPU Tesla T4, Python 3.13.16, PyTorch 2.11.0, CUDA 13.0.

## Chạy thử nhanh trên trình duyệt

[Mở chay_thu.ipynb trên Google Colab](https://colab.research.google.com/github/dtanh-kgu/backdoorbench-reproduction/blob/main/chay_thu.ipynb): dạy một mô hình nhỏ có cửa hậu rồi đoán ảnh ngay tại chỗ (bản minh họa rút gọn, mã ở `demo_truc_tiep.py`, không phải nguồn số liệu của bài báo), sau đó tính lại các bảng từ kết quả gốc. Chạy được trên GPU hoặc CPU.

## Chạy lại

Cần GPU NVIDIA và khoảng 5 GB đĩa trống.

```bash
conda env create -f environment.yml && conda activate bdb-repro
python run_experiments.py --seeds 0 1 2   # tải mã gốc, CIFAR-10, rồi chạy mọi cấu hình
python aggregate.py results               # sinh bảng trong results/summary/
```

Muốn thử nhanh (2 epoch, số liệu không dùng cho báo cáo): `python run_experiments.py --seeds 0 --mode bench --out results_bench`.

Script dùng hết số GPU đang có và bỏ qua việc đã xong khi chạy lại. Nếu dừng vì quá `--max_hours` (mặc định 11 giờ), chỉ cần chạy lại đúng lệnh cũ.

## Bảng nào lấy từ đâu

| Nội dung | File |
|---|---|
| Bảng 2, Hình 2: so sánh với bài gốc | `results/summary/summary.csv` |
| Bảng 4: chọn ngưỡng ANP (mở rộng 1) | `results/summary/anp_selection_summary.csv` |
| Bảng 5: độ nhạy của FT (mở rộng 2: `ft_r01`, `ft`, `ft_r10`, `ft_lr05`) | `results/summary/summary.csv` |
| Hình 3: quét ngưỡng ANP | `results/summary/anp_sweep.csv` |
| Mục 3.3: kiểm chứng FP | `results_fp_scope/*/finetune_df.csv` (dòng cuối) |
| Từng seed | `results/summary/raw.csv` |
| Số liệu bài gốc | `results/paper_cifar10.csv` |

Mỗi thư mục `results/<cấu hình>_s<seed>/` giữ lệnh đã chạy (`command.txt`), log và CSV do BackdoorBench ghi ra. `results/` còn có phiên bản thư viện (`pip_freeze_s*.txt`), phần cứng và thời gian chạy; `logs/` là log đầy đủ của bốn lần chạy trên Kaggle. Để tạo lại các bảng mà không cần GPU: `python aggregate.py results`.

## Kiểm chứng nguyên nhân FP lệch bài gốc

```bash
python fp_scope.py --models results --out results_fp_scope   # cần results/*_p10_s0/model.pt
```

Mã FP nhánh `v1` chỉ tinh chỉnh `layer4[1].conv2` và `linear`; mã hiện hành tinh chỉnh toàn mạng. Script chỉ đổi phạm vi tinh chỉnh, giữ nguyên phần còn lại. Kết quả trên mô hình seed 0, ba cách lấy 5% ảnh sạch:

| ASR sau FP (%) | Toàn mạng, seed 0 | Chỉ hai lớp | Bài gốc |
|---|---|---|---|
| BadNets 10% | 1,01 | 28,65 ± 9,34 | 57,13 |
| Blended 10% | 27,90 | 93,35 ± 4,80 | 99,26 |

## Demo

```bash
python demo.py --models results --bb work/BackdoorBench --out demo   # cần mô hình seed 0; chạy được trên CPU
```

Video đã dựng: `demo/demo.mp4` (70 giây, đã kéo dài mỗi cảnh so với bản script ghi ra); số liệu từng cảnh: `demo/demo.json`.

## Khác với mã gốc

- `patches/compat_torch2_numpy2.patch`: chỉ sửa tương thích với PyTorch 2.6+ và NumPy 2, không đổi thuật toán.
- Bật AMP khi huấn luyện mô hình có cửa hậu (cấu hình gốc tắt).

## Giấy phép và an toàn

Mã BackdoorBench theo giấy phép CC BY-NC 4.0 và không được chép vào kho này; script tải trực tiếp từ kho gốc. Chỉ dùng cho học tập, trên mô hình và dữ liệu của nhóm. Trọng số mô hình có cửa hậu không được đưa lên kho.

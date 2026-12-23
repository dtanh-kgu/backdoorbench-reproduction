# Tái lập và mở rộng thực nghiệm BackdoorBench trên CIFAR-10

Bài tập nhóm 8, học phần Chuyên đề Chính sách và quản trị an ninh mạng (CTC003), cao học ngành Công nghệ Thông tin, Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ.

Thành viên: Danh Thế Anh (M5125001), Nguyễn Đặng Minh Hoàng (M5125003), Lê Bình Nguyên (M5125018).

Bài gốc: Wu et al. (2022), *BackdoorBench: A Comprehensive Benchmark of Backdoor Learning*, NeurIPS 2022 Datasets and Benchmarks. Mã gốc: <https://github.com/SCLBD/BackdoorBench>, commit `f02e353`.

> Trạng thái: các lần chạy đầy đủ (seed 0, 1, 2) đang thực hiện; `results/` hiện chỉ có số liệu của bài gốc.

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
| So sánh với bài gốc | `results/summary/summary.csv` |
| Mở rộng 1: chọn ngưỡng ANP | `results/summary/anp_selection_summary.csv` |
| Mở rộng 2: độ nhạy của FT (`ft_r01`, `ft_r10`, `ft_lr05`) | `results/summary/summary.csv` |
| Từng lần chạy | `results/summary/raw.csv` |
| Số liệu bài gốc | `results/paper_cifar10.csv` |

Mỗi thư mục `results/<cấu hình>_s<seed>/` giữ lệnh đã chạy (`command.txt`), log và CSV do BackdoorBench ghi ra.

## Kiểm chứng nguyên nhân FP lệch bài gốc

```bash
python fp_scope.py --models results --out results_fp_scope   # cần results/*_p10_s0/model.pt
```

Mã FP nhánh `v1` chỉ tinh chỉnh `layer4[1].conv2` và `linear`; mã hiện hành tinh chỉnh toàn mạng. Script chỉ đổi phạm vi tinh chỉnh, giữ nguyên phần còn lại.

## Demo

```bash
python demo.py --models results --bb work/BackdoorBench --out demo   # cần mô hình seed 0; chạy được trên CPU
```

## Khác với mã gốc

- `patches/compat_torch2_numpy2.patch`: chỉ sửa tương thích với PyTorch 2.6+ và NumPy 2, không đổi thuật toán.
- Bật AMP khi huấn luyện mô hình có cửa hậu (cấu hình gốc tắt).

## Giấy phép và an toàn

Mã BackdoorBench theo giấy phép CC BY-NC 4.0 và không được chép vào kho này; script tải trực tiếp từ kho gốc. Chỉ dùng cho học tập, trên mô hình và dữ liệu của nhóm. Trọng số mô hình có cửa hậu không được đưa lên kho.

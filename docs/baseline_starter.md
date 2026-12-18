# Baseline Numbers (Sebelum Modifikasi NeRF / AR)

Dicatat pada 2026-12-18 di macOS (Apple Silicon), Python 3.11.0, NumPy 1.26.4.
Script inti NeRF (`nerf_toy.py`, `capture.py`, `fit_nerf_toy.py`, `nerf_bug.py`)
tidak berubah sejak commit awal `8a2de47`; angka di bawah adalah output aktual
saat dijalankan ulang di host ini.

## 1. `fit_nerf_toy.py` — 12³ VoxelGrid, 8 view, 20×16 px, 32 sampel/sinar, lr=100.0, 800 iterasi, seed=0

| Iterasi | Train MSE |
|---|---|
| 0 | 0.13714 |
| 200 | 0.02095 |
| 400 | 0.01390 |
| 600 | 0.01083 |
| 799 | 0.00912 |

- **Mean training-view PSNR:** 20.69 dB
- **Held-out novel view (`22.5°`, antara view `0°` dan `45°`) PSNR:** 14.44 dB
- Output: `out/novel_view_{target,predicted,diff_x4}.ppm`
  (salinan PNG di `docs/figures/`).

## 2. `nerf_bug.py` — 12³ VoxelGrid, 20×16 px, 32 sampel/sinar, lr=100.0, 500 iterasi, seed=0

| Kondisi | Jumlah & sudut view | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out novel view (`190.0°`) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 view `[0, 20]°` | 0.14053 | 0.00866 | 21.03 dB | 9.30 dB |
| FIXED | 8 view `[0, 45, 90, 135, 180, 225, 270, 315]°` | 0.13714 | 0.01214 | 19.49 dB | 12.02 dB |

- **Selisih novel-view PSNR (FIXED − BUGGY):** `+2.71 dB`

## 3. Tes awal

`python3 tests.py` → `ALL CHECKS PASSED` (67 ok setelah penambahan tes AR,
sumber hotspot, dan provenance; angka NeRF di atas tidak berubah).

## 4. Cara reproduksi

```bash
python3 capture.py
python3 fit_nerf_toy.py
python3 nerf_bug.py
python3 experiment_sigma_init.py
```

Catatan: `capture.py` menulis ulang `data/pusaka_capture/poses.json`. Di
NumPy 1.26 representasi float bisa berbeda di digit terakhir dari file yang
di-commit (dibuat dengan NumPy lain versi), tetapi nilainya identik secara
matematis. Untuk mengembalikan file persis seperti di Git:
`git checkout -- data/pusaka_capture/poses.json`.

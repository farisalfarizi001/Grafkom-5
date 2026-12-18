# Pitfall Experiment: Inisialisasi `sigma_raw` Sweep (G)

Script: [`experiment_sigma_init.py`](../experiment_sigma_init.py)
Konfigurasi: `12³` VoxelGrid, 8 view, `20×16 px`, 32 sampel/sinar,
`lr = 100.0`, `seed = 0`, 800 iterasi, novel view `22.5°`.
Dijalankan 2026-12-18 di macOS Apple Silicon, Python 3.11.0, NumPy 1.26.4,
matplotlib 3.10.9.

| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (`22.5°`) |
|---|---|---|---|---|---|
| `-5.0` | 0.10842 | 0.07704 | 0.05453 | 0.04797 | 9.73 dB |
| `-2.0` | 0.06948 | 0.02815 | 0.01518 | 0.00822 | 19.56 dB |
| `0.0` | 0.13714 | 0.02095 | 0.01390 | 0.00912 | 14.44 dB |
| `2.0` | 0.15274 | 0.02802 | 0.02267 | 0.01864 | 11.24 dB |

Grafik: [`docs/figures/sigma_init_sweep.png`](figures/sigma_init_sweep.png)

## Temuan

- Aktivasi densitas adalah `sigma = softplus(sigma_raw)`, sehingga
  `d sigma / d sigma_raw = sigmoid(sigma_raw)`.

  | `sigma_raw` | `sigmoid` (faktor gradien) | `softplus` (densitas awal) |
  |---|---|---|
  | `-5.0` | 0.0067 | 0.0067 |
  | `-2.0` | 0.1192 | 0.1269 |
  | `0.0` | 0.5000 | 0.6931 |
  | `+2.0` | 0.8808 | 2.1269 |

- **`sigma_raw = -5.0` → crushed gradient.** Faktor gradien `≈ 0.0067`
  membuat pembaruan densitas nyaris berhenti: MSE hanya turun
  `0.10842 → 0.04797` dan novel PSNR `9.73 dB`.
- **`sigma_raw = +2.0` → terlalu pekat di awal.** `softplus(2) ≈ 2.13`
  membuat sampel luar cepat opak sehingga transmittance (`T`) runtuh dan
  gradien ke bagian dalam objek tertahan: MSE akhir `0.01864`, novel PSNR
  `11.24 dB`.
- **`sigma_raw = -2.0` terbaik pada scene ini.** Densitas awal kecil
  (`≈ 0.127`) cocok karena sebagian besar volume kosong, sementara
  `sigmoid(-2) ≈ 0.119` masih memberi gradien yang hidup. MSE akhir
  `0.00822`, novel PSNR `19.56 dB` — mengalahkan inisialisasi `0.0`
  (`0.00912`, `14.44 dB`).
- **`sigma_raw = 0.0` identik dengan baseline `fit_nerf_toy.py`**
  (`0.13714 → 0.00912`, novel `14.44 dB`), menjadi kontrol yang baik.

## Interpretasi

Pitfall *crushed gradient* terjadi pada nilai negatif **ekstrem** (`-5.0`),
bukan berarti semua nilai negatif buruk. Untuk scene yang didominasi ruang
kosong, inisialisasi sedikit negatif (`-2.0`) justru lebih dekat ke target
`sigma ≈ 0` dan tetap mempertahankan gradien. Sebaliknya, inisialisasi
positif besar membuat volume terlalu opak sejak awal sehingga sinyal gradien
tertahan di lapisan luar.

## Keterbatasan

- Hanya satu scene (`_TIERS` 4 tingkat), satu seed (`0`), satu sudut novel
  view (`22.5°`), dan resolusi `12³`.
- Hasil ini tidak boleh digeneralisasi sebagai "nilai awal optimal untuk
  semua NeRF"; ini demonstrasi mekanisme `softplus'` pada toy renderer.

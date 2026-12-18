# Diagnose-and-Fix: View Coverage (`nerf_bug.py`)

## Prediksi sebelum melihat angka novel-view

Dengan hanya 2 view berdekatan (`0°` dan `20°`), model hanya melihat objek
dari satu sisi dengan baseline sangat sempit. Model diprediksi akan menghafal
dua view tersebut (*view overfitting*) dan gagal merekonstruksi sisi belakang
pada sudut baru `190°`, sehingga novel-view PSNR-nya jauh lebih rendah
daripada model yang dilatih pada 8 view yang tersebar mengelilingi objek
(`0°..315°`, langkah `45°`).

## Hasil aktual (`python3 nerf_bug.py`)

Konfigurasi identik untuk kedua kondisi: `12³` VoxelGrid, resolusi `20×16`
px, `32` sampel/sinar, `lr = 100.0`, 500 iterasi, `seed = 0`. Novel view
held-out yang sama untuk keduanya: `190.0°`.

| Kondisi | Jumlah & sudut view | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Held-out novel view (`190.0°`) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 view `[0, 20]°` | 0.14053 | 0.00866 | 21.03 dB | 9.30 dB |
| FIXED | 8 view `[0, 45, 90, 135, 180, 225, 270, 315]°` | 0.13714 | 0.01214 | 19.49 dB | 12.02 dB |

- **Selisih novel-view PSNR (FIXED − BUGGY):** `+2.71 dB`
  (syarat tes `> 1.0 dB` terpenuhi).
- Gambar perbandingan (diperbesar 8× nearest-neighbor dari PPM):
  - `docs/figures/bug_novel_target.png`
  - `docs/figures/bug_novel_buggy.png`
  - `docs/figures/bug_novel_fixed.png`

## Mengapa PSNR training saja tidak cukup?

Pada kondisi BUGGY, mean training PSNR justru **lebih tinggi** (`21.03 dB`)
daripada FIXED (`19.49 dB`), tetapi novel-view PSNR di `190°` jatuh ke
`9.30 dB` (vs `12.02 dB`). Penyebabnya:

1. **View overfitting / depth ambiguity.** Dengan dua sudut yang hanya
   terpisah `20°`, banyak konfigurasi densitas dan warna bisa cocok dengan
   kedua gambar latih, termasuk menempatkan densitas di kedalaman yang salah
   (*floaters*). Tidak ada kendala dari sisi samping atau belakang.
2. **Training PSNR mengukur kecocokan pada sudut yang sudah dilihat.** Model
   2-view memang sangat pas pada dua sudut itu, tetapi tidak punya alasan
   untuk benar di sudut lain.
3. **Delapan view melingkar memaksa konsistensi 3D.** Dengan view dari
   segala arah, solusi yang hanya cocok dari satu sisi tidak lagi cukup,
   sehingga generalisasi ke `190°` naik `+2.71 dB`.

## Catatan iterasi desain

Percobaan pertama memakai sudut novel `22.5°` untuk kedua model dan hasilnya
terbalik: model 2-view terlihat lebih baik karena `22.5°` hanya `2.5°` dari
view latih `20°` (interpolasi mudah), sementara model 8-view harus
menginterpolasi `22.5°` di antara `0°` dan `45°`. Evaluasi dipindah ke sudut
`190°` yang jauh dari klaster 2-view. Ini menunjukkan bahwa pemilihan sudut
uji dapat membalik kesimpulan diagnose-and-fix.

## Keterbatasan

- Toy-scale: grid `12³` dengan nearest-voxel lookup, gambar `20×16 px`.
- Hanya satu scene sintetik dan satu seed; angka PSNR absolut tidak
  merepresentasikan NeRF fotorealistis.
- Scene NeRF di repo ini hanya berisi 4 tingkat candi (`_TIERS`), tidak
  memuat candi perwara; jadi tidak ada analisis visibilitas perwara di sini.

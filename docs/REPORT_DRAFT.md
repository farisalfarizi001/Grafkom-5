# Module 5 Analysis Report Draft (A1–A5)

> Laporan analisis praktikum Modul 5 — Pusaka3D AR Explainer. Semua angka di
> dokumen ini berasal dari eksekusi nyata di repo ini pada 2026-12-18
> (macOS Apple Silicon, Python 3.11.0, NumPy 1.26.4). Batasan pengujian
> perangkat fisik dicatat jujur di A4: iPhone sudah diuji lewat Safari →
> AR Quick Look (model dan versi iOS tidak tercatat), Android belum diuji,
> dan halaman GitHub Pages final belum diuji di perangkat fisik.

---

## A1 — Pinhole Ray Generation & Perhitungan Kamera

### Verifikasi numerik E1 (`python3 ray_generator.py`)

Input: `f = fx = fy = 100 px`, principal point `(cx, cy) = (320, 240)`,
piksel `(u, v) = (400, 240)`, kamera identitas menghadap `-z`.

Rumus di `ray_generator.pixel_to_camera_dir`:

```text
d_cam = ((u - cx) / fx, -(v - cy) / fy, -1)
      = (0.800, 0.000, -1.000)
||d_cam|| = sqrt(0.8^2 + 0^2 + (-1)^2) = 1.280625
d_hat = d_cam / ||d_cam|| = (0.624695..., 0.0, -0.780869...)
```

Output aktual:

```text
pixel (400, 240), f=100, principal point (320, 240)
unnormalised camera-space direction = (0.800, -0.000, -1.000)
normalised direction                = (0.625, -0.000, -0.781)
```

- Tanda `y` dibalik karena koordinat piksel bertambah ke bawah, sedangkan
  konvensi kamera OpenGL/Modul 3 memakai `+y` ke atas.
- `generate_rays()` membentuk satu sinar per piksel, merotasikan arah ke ruang
  dunia dengan `cam_to_world`, lalu menormalkannya. `tests.py` memeriksa arah
  belum ternormalisasi, arah ternormalisasi, dan panjang unit (`≈1.0`).

### Catatan tentang focal length HP

Repo ini **tidak mencatat data kamera HP pribadi** (resolusi foto, focal
length fisik, atau pixel pitch), jadi tidak ada klaim perhitungan manual
kamera tertentu di sini. Jika ingin menghitung sendiri, pakai
`f_px = focal_length_mm / pixel_pitch_mm` lalu masukkan `fx = fy = f_px`,
`cx = W/2`, `cy = H/2`, dan piksel non-pusat `(u, v)` ke rumus yang sama.

---

## A2 — Volume Rendering, Gradien Analitik, & Eksperimen `sigma_raw`

### Verifikasi numerik E2 (`python3 volume_render.py`)

Tiga sampel sepanjang sinar:

| Sampel | Warna | `alpha` | `T` sebelum sampel | `weight = T * alpha` |
|---|---|---|---|---|
| 1 | merah | 0.500 | 1.000 | 0.500 |
| 2 | hijau | 0.500 | 0.500 | 0.250 |
| 3 (opak) | biru | 1.000 | 0.250 | 0.250 |

- `background weight` = `0.000`; total bobot + background = `1.000`.
- Warna piksel akhir = `(0.500, 0.250, 0.250)`.

Rumus yang dipakai: `alpha = 1 - exp(-sigma * delta)`,
`T_i = prod_{j<i} (1 - alpha_j)`, `w_i = T_i * alpha_i`,
`C = sum(w_i * c_i) + w_bg * c_bg`.

### Training mini-NeRF (`python3 fit_nerf_toy.py`)

Konfigurasi: `VoxelGrid 12^3`, 8 view sintetik `20x16 px`, 32 sampel/sinar,
`lr = 100.0`, 800 iterasi, `seed = 0`, inisialisasi `sigma_raw = 0`.

| Iterasi | Train MSE |
|---|---|
| 0 | 0.13714 |
| 200 | 0.02095 |
| 400 | 0.01390 |
| 600 | 0.01083 |
| 799 | 0.00912 |

- Mean PSNR view training: **20.69 dB**
- PSNR held-out novel view (`22.5°`, tepat di antara view `0°` dan `45°`):
  **14.44 dB**
- Output gambar: `out/novel_view_{target,predicted,diff_x4}.ppm`; salinan PNG
  ada di `docs/figures/`.

### Gradien analitik vs finite difference (`tests.py`)

`nerf_toy.backward_grid` diturunkan manual (tanpa autograd). `tests.py`
membandingkan gradien analitik terhadap central finite difference
(`eps = 1e-4`) pada 6 voxel acak untuk `sigma_raw` dan warna:

```text
[ok] analytic vs finite-difference gradient, max|err| = 4.89e-11
```

Nilai ini jauh di bawah ambang `1e-6`.

### Eksperimen sweep inisialisasi `sigma_raw` (`python3 experiment_sigma_init.py`)

Script: `experiment_sigma_init.py`; grafik: `docs/figures/sigma_init_sweep.png`;
pembahasan: `docs/sigma_init_sweep.md`. Scene, data, seed, dan hyperparameter
sama dengan `fit_nerf_toy.py`; hanya nilai awal `sigma_raw` yang diubah.

| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | PSNR novel (`22.5°`) |
|---|---|---|---|---|---|
| `-5.0` | 0.10842 | 0.07704 | 0.05453 | 0.04797 | 9.73 dB |
| `-2.0` | 0.06948 | 0.02815 | 0.01518 | 0.00822 | 19.56 dB |
| `0.0` | 0.13714 | 0.02095 | 0.01390 | 0.00912 | 14.44 dB |
| `2.0` | 0.15274 | 0.02802 | 0.02267 | 0.01864 | 11.24 dB |

**Interpretasi.** Densitas diaktifkan lewat `sigma = softplus(sigma_raw)`,
sehingga gradien yang sampai ke `sigma_raw` dikali
`softplus'(x) = sigmoid(x)`:

- `sigma_raw = -5.0` → `sigmoid(-5) ≈ 0.0067`: gradien hampir mati
  (*crushed gradient*). MSE hanya turun `0.10842 → 0.04797` dan novel PSNR
  `9.73 dB`.
- `sigma_raw = +2.0` → densitas awal `softplus(2) ≈ 2.13`: terlalu pekat,
  transmittance cepat runtuh dan bagian dalam objek sulit menerima gradien;
  MSE akhir `0.01864`, novel PSNR `11.24 dB`.
- Pada scene ini `sigma_raw = -2.0` justru yang terbaik (`MSE 0.00822`,
  novel PSNR `19.56 dB`) karena sebagian besar volume kosong, sehingga nilai
  awal `softplus(-2) ≈ 0.127` sudah dekat dengan target `sigma ≈ 0` tanpa
  mematikan gradien (`sigmoid(-2) ≈ 0.119`).
- **Keterbatasan:** satu scene, satu seed (`0`), satu sudut novel view, dan
  grid `12^3`. Kesimpulan bukan klaim umum untuk semua NeRF.

---

## A3 — Diagnose-and-Fix: View Coverage (`nerf_bug.py`)

### Prediksi sebelum melihat angka novel-view

Dengan hanya 2 view berdekatan (`0°` dan `20°`), model hanya punya kendala
dari satu sisi objek. Model diprediksi dapat menghafal dua view latih
(*view overfitting*) dengan PSNR training tinggi, tetapi gagal
merekonstruksi sisi belakang pada sudut baru `190°`, sehingga novel-view
PSNR jauh lebih rendah daripada model yang dilatih pada 8 view melingkar
(`0°..315°`, langkah `45°`).

### Hasil aktual (`python3 nerf_bug.py`)

Konfigurasi sama untuk kedua kondisi: `12^3` voxel, `20x16 px`, 32
sampel/sinar, `lr = 100.0`, 500 iterasi, `seed = 0`. Evaluasi pada novel view
held-out yang sama, `190.0°`.

| Kondisi | Views | Iter 0 MSE | Iter 499 MSE | Mean Train PSNR | Novel View (`190°`) PSNR |
|---|---|---|---|---|---|
| BUGGY | 2 view `[0, 20]°` | 0.14053 | 0.00866 | 21.03 dB | 9.30 dB |
| FIXED | 8 view `[0, 45, ..., 315]°` | 0.13714 | 0.01214 | 19.49 dB | 12.02 dB |

- Selisih novel-view PSNR: **+2.71 dB** (`12.02 - 9.30`), lolos syarat
  `> 1.0 dB` di `tests.py`.
- Gambar: `docs/figures/bug_novel_{target,buggy,fixed}.png`.

### Mengapa PSNR training saja tidak cukup?

Model BUGGY punya mean PSNR training **lebih tinggi** (`21.03 dB`) daripada
FIXED (`19.49 dB`), tetapi novel-view PSNR-nya jauh lebih rendah
(`9.30 dB` vs `12.02 dB`). Dua sudut yang hanya terpisah `20°` tidak memaksa
konsistensi 3D dari sisi samping dan belakang; voxel bisa menempatkan
densitas di kedalaman yang salah untuk sekadar cocok dengan dua gambar
latih. Delapan view yang tersebar mengelilingi objek memberi kendala dari
banyak arah sehingga generalisasi ke `190°` membaik.

**Catatan iterasi desain (dari README):** percobaan pertama memakai sudut
novel `22.5°` untuk kedua model dan justru membuat model 2-view lebih unggul
karena `22.5°` hanya `2.5°` dari view latih `20°`. Sudut evaluasi lalu
dipindah ke `190°` yang jauh dari klaster 2-view. Ini contoh penting bahwa
pemilihan set uji bisa membalik kesimpulan.

---

## A4 — AR App, Hotspot, Oklusi, Limitasi, & Integrasi Capstone

### Model & konversi (Modul 3 → AR)

- Sumber: `ar_app/source_assets/pusaka_model.obj` (own work Modul 3, 15 balok:
  7 tingkat utama + 4 candi sudut × 2 balok; 120 vertex, 180 segitiga) dan
  `relief.ppm` (tekstur pasir prosedural `256×256`, own work, tanpa foto
  eksternal).
- `make_model_glb.py` mem-parse OBJ, memperbaiki *winding* yang terbalik
  (signed volume `-2.9764` → flip), menskalakan tinggi mentah `1.52` menjadi
  `0.45 m` (`scale_factor = 0.296053`), menaruh alas di `y = 0`,
  membalik `v` UV untuk glTF/USD, dan mengubah `relief.ppm` → `relief.png`
  (Pillow).
- Output: `ar_app/assets/pusaka_temple.glb` (51.5 KB; 1 mesh bertekstur,
  1 material, PNG tertanam) dan `ar_app/assets/pusaka_temple.usdz`
  (67.5 KB; ZIP, 1 mesh, `UsdUVTexture` + `UsdPreviewSurface`, PNG
  tertanam). Deterministik: sha256 GLB `764a8238…`, USDZ `28aa77bf…`.

### Hotspot (mesh-anchored) & atribusi sumber

Lima hotspot dihitung dari segitiga mesh hasil skala: pilih segitiga
terluar pada rentang fraksi-y tertentu yang normalnya searah preferensi,
lalu geser `0.004 m` sepanjang normal. `tests.py` memverifikasi jarak tiap
hotspot ke permukaan mesh = `0.00400 m` (`<= 0.01 m`) dan normal unit.

| id | Posisi (m) | Normal | Teks | Sumber |
|---|---|---|---|---|
| `base` | `(0, 0.05181, 0.30005)` | `+z` | Kaki candi, Bhurloka | 3 |
| `body` | `(0, 0.2176, 0.19939)` | `+z` | Tubuh candi, Bhuvarloka, garbhagriha | 3 |
| `roof` | `(0, 0.28125, 0.15203)` | `+z` | Atap bertingkat, Svarloka | 3 |
| `stupa` | `(0, 0.454, 0)` | `+y` | Puncak/stupa, Gunung Meru | 3 |
| `perwara` | `(0.25263, 0.05921, 0.28821)` | `+z` | Candi perwara sudut | 3 |

Tiap hotspot punya `sources` berisi 3 `{label, url}` https (total 8 URL unik:
Wikipedia Candi of Indonesia, Candi versi Indonesia, Garbhagriha, Mount Meru,
Stupa; Dinas Kebudayaan DIY; Encyclopaedia Britannica Candi; Kompas.com
Svarloka) dan `sources_accessed: 2026-12-18`. Di panel info, sumber tampil
sebagai link yang bisa diklik (`target="_blank"`,
`rel="noopener noreferrer"`) dengan judul `Sources` / `Sumber` sesuai bahasa.
Toggle EN/ID memperbarui panel yang sedang terbuka; jawaban kuis yang salah
menyembunyikan daftar sumber.

### Verifikasi otomatis

- `python3 ar_app/verify_ar_app.py http://localhost:8743`: **17 ok** di
  Chromium headless (`--use-gl=swiftshader`). Mencakup model load/render ke
  canvas WebGL, 5 hotspot terinjeksi, tombol AR, `ios-src` + fetch USDZ 200 +
  magic bytes ZIP, panel info + 3 link sumber, lokalisasi `Sources`/`Sumber`,
  refresh panel saat ganti bahasa, semua 5 hotspot punya ≥1 link https, mode
  kuis memilih target, dan 0 error JS.
- `python3 tests.py`: **67 ok**, termasuk verifikasi aset GLB/USDZ, jarak
  hotspot, sumber per hotspot, dan validator bagian Provenance README.
- Situs live: `https://farisalfarizi001.github.io/Grafkom-5/` (GitHub Pages
  dari folder `ar_app/`), `verify_ar_app.py` terhadap URL live: **17 ok**.

### Uji perangkat fisik

- **iPhone — sudah diuji 2026-12-18** oleh pengguna lewat Safari → AR Quick
  Look, memakai `ios-src` `.usdz` melalui URL HTTPS publik. Candi berhasil
  ditempatkan di lantai dengan skala tetap ~46 cm. Model iPhone dan versi
  iOS **tidak tercatat** di repo. Hotspot HTML tidak tampil di dalam Quick
  Look (batasan Apple).
- **Android (Scene Viewer/WebXR) — belum diuji** di perangkat fisik.
- **Halaman GitHub Pages final — belum diuji di perangkat fisik**; yang sudah
  diverifikasi adalah otomatisasi headless terhadap URL live.
- Pada desktop/headless, tombol AR memang tidak membuka AR; verifikasi
  berhenti di pengecekan keberadaan tombol dan atribut `ios-src`.

### Oklusi & limitasi teknis

- Untuk menentukan apakah sebuah hotspot terlihat, `<model-viewer>` memakai
  *normal-based culling* (kira-kira dot product normal hotspot terhadap arah
  kamera). `app.js` **tidak** menambahkan raycast oklusi terhadap mesh, jadi
  hotspot bisa tampil di atas/di depan geometri lain saat sudut kamera
  tertentu. Catatan detail ada di `docs/hotspot_notes.md`.
- Hotspot HTML hanya ada di viewer 3D dalam halaman; Scene Viewer dan AR Quick
  Look merender model native tanpa hotspot HTML.
- `index.html` di-`file://` tidak bisa `fetch("assets/hotspots.json")` karena
  CORS; harus lewat `serve.py` atau HTTPS (GitHub Pages).
- `<model-viewer>` dimuat dari jsDelivr CDN (`@google/model-viewer@3.5.0`),
  jadi halaman butuh koneksi internet saat pertama dibuka.

### Integrasi capstone

Aset AR memakai model dan tekstur buatan sendiri dari Modul 3 (bukan aset
marketplace). Pipeline NeRF di repo ini adalah *toy stand-in* deterministik
dari pipeline nyata (nerfstudio/COLMAP/GPU), sedangkan aplikasi AR-nya adalah
aplikasi web statis nyata yang ter-deploy dan sudah melewati verifikasi
end-to-end sampai tahap handoff AR.

---

## A5 — Reproducibility & Etika AI Graphics

### Reproducibility

| Pemeriksaan | Perintah | Hasil |
|---|---|---|
| Tes utama | `python3 tests.py` | `ALL CHECKS PASSED (67 ok)` |
| Verifikasi app (lokal) | `python3 ar_app/verify_ar_app.py` | `ALL CHECKS PASSED (17 ok)` |
| Verifikasi app (live) | `python3 ar_app/verify_ar_app.py https://farisalfarizi001.github.io/Grafkom-5` | `ALL CHECKS PASSED (17 ok)` |
| Build aset AR | `python3 ar_app/make_model_glb.py` | GLB + USDZ byte-identik tiap rebuild |
| Eksperimen sigma | `python3 experiment_sigma_init.py` | tabel + `docs/figures/sigma_init_sweep.png` |
| E1/E2 | `python3 ray_generator.py` / `volume_render.py` | output di `docs/lab2_e1_e2_output.txt` |

Detail lingkungan, versi paket, dan batasan ada di `docs/toolchain.md` dan
`docs/clean_clone_transcript.txt`.

### Refleksi etika (ArtStation 2022 & Nefertiti 2016/2019)

- **ArtStation (Desember 2022).** Gelombang protes seniman

  menolak gambar hasil AI yang membanjiri platform, dipicu logo "No to AI
  generated images". Epic Games/ArtStation menolak melarang karya AI, tetapi
  kemudian mengumumkan mekanisme tag `NoAI` (per karya atau seluruh portfolio)
  dan memperbarui Terms of Service untuk melarang pemakaian karya ber-tag
  tersebut oleh platform otomatis; kritik tetap ada karena penegakannya
  bergantung pada kepatuhan pihak ketiga. Sumber:
  [PC Gamer, 17 Des 2022](https://www.pcgamer.com/artstation-will-allow-artists-to-opt-out-of-ai-programs-using-their-creations-but-concerns-remain/),
  [The Verge, 23 Des 2022](https://www.theverge.com/2022/12/23/23523864/artstation-removing-anti-ai-protest-artwork-censorship).
  *Pelajaran untuk proyek ini:* status "boleh/tidak dipakai untuk training"
  tidak cukup ditulis di satu tempat; asal-usul tiap aset harus eksplisit dan
  bisa diaudit.

- **Nefertiti (2016 & 2019).** Februari 2016, Nora Al-Badri dan Jan Nikolai
  Nelles merilis model 3D *The Other Nefertiti* dengan klaim memindai diam-diam
  di Neues Museum, Berlin. Klaim itu diperdebatkan; Cosmo Wenman dan lainnya
  menunjukkan kemiripan dengan scan milik museum. Setelah perjuangan
  kebebasan informasi tiga tahun, pada November 2019 museum/Prussian Cultural
  Heritage Foundation merilis scan resmi yang dibuat tahun 2008 dan Wenman
  mempublikasikannya; lisensi CC BY-NC-SA terukir di bagian bawah model,
  sementara legalitas hak cipta atas scan objek domain publik masih
  diperdebatkan. Sumber:
  [Smithsonian Magazine, 22 Nov 2019](https://www.smithsonianmag.com/smart-news/3-d-scans-bust-nefertiti-are-now-available-online-180973628/),
  [Hyperallergic, 19 Feb 2016](https://hyperallergic.com/277005/artists-covertly-scan-bust-of-nefertiti-and-release-the-data-for-free-online/),
  [Slate, Nov 2019](https://slate.com/technology/2019/11/nefertiti-bust-neues-museum-3d-printing.html).
  *Pelajaran untuk proyek ini:* kebenaran asal-usul dan izin aset harus
  dicatat terbuka. Karena itu README punya tabel **Provenance & sources**
  (model & tekstur = own work Modul 3; tidak ada mesh/foto eksternal), setiap
  hotspot mencantumkan sumber yang bisa diklik, klaim yang tidak bersumber
  spesifik didaftar terpisah, dan `tests.py` gagal bila bagian Provenance
  hilang (termasuk *break-test*).

# Viva Cheatsheet (Module 5 — Pusaka3D AR Explainer)

Ringkasan fungsi kunci, rumus, dan alasan keberadaannya. Semua angka berasal
dari repo ini.

- **`ray_generator.py`** — mengubah koordinat piksel `(u, v)` menjadi sinar 3D
  `(origin, direction)` di ruang dunia (kebalikan proyeksi perspektif Modul 3).
  Rumus: `x = (u - cx)/fx`, `y = -(v - cy)/fy`, `z = -1`, lalu
  `d_cam` dinormalkan dan dirotasi ke dunia dengan `cam_to_world`; origin =
  posisi kamera. Contoh E1: piksel `(400, 240)`, `f=100`, principal
  `(320, 240)` → `d_cam = (0.800, 0, -1.000)`, `d_hat = (0.625, 0, -0.781)`.
  Jika dihapus, renderer tidak tahu arah sinar tiap piksel.

- **`volume_render.py`** — menggabungkan sampel sepanjang sinar dari depan ke
  belakang menjadi satu warna piksel. Rumus: `alpha_i = 1 - exp(-sigma_i *
  delta_i)`, `T_i = prod_{j<i} (1 - alpha_j)`, `w_i = T_i * alpha_i`,
  `C = sum(w_i * c_i) + w_bg * c_bg` dengan `w_bg = T_N`. Contoh E2: tiga
  sampel `alpha = (0.5, 0.5, 1.0)`, warna merah/hijau/biru → bobot
  `(0.5, 0.25, 0.25)`, `C = (0.5, 0.25, 0.25)`, total bobot + background = 1.
  Jika dihapus, sampel 3D tidak bisa digabung menjadi gambar kontinu.

- **`nerf_toy.backward_grid`** — menghitung gradien analitik
  `dLoss/dsigma_raw` dan `dLoss/dcolor_raw` tanpa autograd, lalu menyebarnya
  ke voxel via `np.add.at`. Rumus kunci per sinar:
  `dC/dc_i = w_i`;
  `dC/dalpha_i = T_i*(c_i·dI) - (suffix_i + w_bg*(c_bg·dI)) / (1 - alpha_i)`
  dengan `suffix_i = sum_{j>i} w_j*(c_j·dI)`, dan guard `alpha_i == 1`
  (suku kedua = 0); `d alpha/d sigma = delta*(1-alpha)`;
  `d sigma/d sigma_raw = sigmoid(sigma_raw)` (`softplus'`);
  `d color_raw = dcolor * c * (1-c)` (`sigmoid'`).
  Diverifikasi finite-difference: `max|err| = 4.89e-11` (ambang `1e-6`).
  Jika *suffix term* atau guard dihapus, gradien salah/meledak (`inf`).

- **`nerf_toy.train`** — loop gradient descent full-batch: untuk tiap view
  render `image, cache`, hitung `diff = image - target`, loss MSE total
  dibagi `n_pix = W*H*len(views)`, `d_image = 2*diff/n_pix`, panggil
  `backward_grid`, `grid.step(lr)`. Baseline: `12³` grid, 8 view, 800 iterasi,
  `lr=100`, `sigma_raw=0` → train MSE `0.13714 → 0.00912`, novel view `22.5°`
  PSNR `14.44 dB`. `sigma_raw` adalah pre-activation; `sigma =
  softplus(sigma_raw)`. Inisialisasi `-5` mematikan gradien
  (`sigmoid(-5) ≈ 0.0067`), lihat `docs/sigma_init_sweep.md`.

- **`ar_app/make_model_glb.py`** — mengonversi model Modul 3
  (`source_assets/pusaka_model.obj`, 15 balok, 180 segitiga, tinggi mentah
  `1.52` unit) + `relief.ppm` (256×256) menjadi `pusaka_temple.glb` (51.5 KB),
  `pusaka_temple.usdz` (67.5 KB), dan `hotspots.json`. Rumus/keputusan kunci:
  signed volume `-2.9764` → winding dibalik agar normal keluar; skala
  `k = 0.45 / 1.52 = 0.296053`; alas `y = 0`; UV `v_gltf = 1 - v_obj`; PNG
  tertanam di GLB dan USDZ (`UsdPreviewSurface` + `UsdUVTexture`); hotspot =
  centroid segitiga terluar di rentang fraksi-y yang dipilih + `0.004 m *
  normal`. Semua 5 hotspot berjarak `0.00400 m` dari mesh. Jika dihapus,
  aset Modul 3 tidak punya format glTF/USDZ berskala meter dan hotspot tidak
  terikat ke geometri. `make_temple_glb.py` hanya fallback prosedural.

- **`ar_app/app.js`** — mengambil `assets/hotspots.json` via `fetch`, membuat
  `<button slot="hotspot-<id>">` dengan `data-position`/`data-normal`,
  menampilkan panel info + daftar sumber (`renderSources`: link https,
  `target="_blank"`, `rel="noopener noreferrer"`, judul `Sources`/`Sumber`),
  toggle bahasa EN/ID yang juga me-refresh panel terbuka, dan mode kuis
  (target acak; jawaban salah menyembunyikan sumber). Jika dihapus, model 3D
  tetap tampil tetapi hotspot, dwibahasa, kuis, dan atribusi hilang.

- **`ar_app/verify_ar_app.py`** — verifikasi end-to-end Playwright/Chromium
  headless: 17 `ok`. Mencakup WebGL canvas, 5 hotspot, tombol AR, `ios-src`
  USDZ (HTTP 200 + magic ZIP), panel info + 3 link sumber, lokalisasi
  `Sumber`, refresh panel saat ganti bahasa, semua hotspot punya link https,
  kuis, 0 error JS. Tidak menguji handoff AR ke aplikasi native HP.

- **`experiment_sigma_init.py`** — sweep `sigma_raw ∈ {-5, -2, 0, 2}` dengan
  scene dan hyperparameter yang sama dengan baseline; menghasilkan tabel MSE
  iterasi 0/200/400/800 dan novel PSNR, plus grafik
  `docs/figures/sigma_init_sweep.png`. Temuan: `-5` crushed gradient
  (`9.73 dB`), `-2` terbaik pada scene ini (`19.56 dB`), `+2` terlalu pekat
  (`11.24 dB`).

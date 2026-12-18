# Toolchain & Lingkungan Verifikasi

Diverifikasi pada 2026-12-18.

| Komponen | Versi / Nilai terukur |
|---|---|
| OS | macOS (Apple Silicon) |
| Python | 3.11.0 (syarat minimal 3.10) |
| NumPy | 1.26.4 |
| pygltflib | 1.16.5 |
| usd-core | 26.11 |
| Pillow | 12.2.0 |
| matplotlib | 3.10.9 |
| Playwright | 1.62.0 |
| Browser verifikasi otomatis | Chromium 160.0.8195.19 (Playwright headless, `--use-gl=swiftshader`) |
| Server lokal | `ar_app/serve.py` (port default 8743, MIME `model/vnd.usdz+zip` + `model/gltf-binary`) |
| Deploy | GitHub Pages via `.github/workflows/pages.yml` (`actions/deploy-pages`), folder `ar_app/` |
| URL live | https://farisalfarizi001.github.io/Grafkom-5/ |

## Hasil verifikasi

| Pemeriksaan | Hasil |
|---|---|
| `python3 tests.py` | `ALL CHECKS PASSED (67 ok)` |
| `python3 ar_app/verify_ar_app.py http://localhost:8743` | `ALL CHECKS PASSED (17 ok)` |
| `python3 ar_app/verify_ar_app.py https://farisalfarizi001.github.io/Grafkom-5` | `ALL CHECKS PASSED (17 ok)` |
| `python3 ar_app/make_model_glb.py` | GLB 51.5 KB (sha256 `764a8238…`), USDZ 67.5 KB (sha256 `28aa77bf…`); byte-identik saat diulang |
| `python3 ray_generator.py` / `volume_render.py` | output di `docs/lab2_e1_e2_output.txt` |
| `python3 fit_nerf_toy.py` / `nerf_bug.py` | angka di `docs/baseline_starter.md` dan `docs/diagnose_and_fix.md` |
| `python3 experiment_sigma_init.py` | tabel di `docs/sigma_init_sweep.md`, grafik `docs/figures/sigma_init_sweep.png` |
| Clean clone + venv baru (commit `69f3b3e`) | `tests.py` 67 ok, GLB/USDZ byte-identik, `verify_ar_app.py` 17 ok; detail di `docs/clean_clone_transcript.txt` (NumPy 2.4.6, Pillow 13.0.0, matplotlib 3.11.2, Playwright 1.66.0) |

## Uji perangkat fisik

| Platform | Status | Catatan |
|---|---|---|
| iPhone — Safari → AR Quick Look | **Sudah diuji (2026-12-18)** oleh pengguna | Memakai `ios-src` `.usdz` 67.5 KB via URL HTTPS publik. Candi berhasil ditempatkan di lantai dengan skala tetap ~46 cm. **Model iPhone dan versi iOS tidak tercatat.** Hotspot HTML tidak tampil di Quick Look (batasan Apple). Belum diuji di URL GitHub Pages final. |
| Android — Chrome → Scene Viewer / WebXR | **Belum diuji** di perangkat fisik | Tombol AR dan atribut `.glb` sudah diverifikasi otomatis, tetapi handoff AR belum diuji di HP Android. |
| Desktop / headless Chromium | Terverifikasi otomatis | `verify_ar_app.py` memeriksa load/render WebGL, hotspot, panel info + sumber, toggle bahasa, kuis, `ios-src` USDZ, 0 error JS. Tombol AR tidak membuka AR di desktop. |

## Catatan dependency

- `requirements.txt`: numpy, pygltflib, usd-core, pillow, matplotlib.
- `requirements-dev.txt`: playwright (opsional untuk verifikasi browser).
- `@google/model-viewer@3.5.0` dimuat dari jsDelivr CDN saat runtime
  (Apache-2.0), tidak di-bundle ke repo.
- Tidak butuh GPU, COLMAP, nerfstudio, atau Blender untuk menjalankan repo
  ini. Pipeline NeRF adalah *toy from-scratch* NumPy (lihat batasan di
  README dan `docs/REPORT_DRAFT.md`).

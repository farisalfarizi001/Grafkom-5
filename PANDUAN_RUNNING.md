# Panduan Menjalankan Project — Modul 5 Grafika Komputer

Panduan ini menjelaskan cara menjalankan seluruh bagian project: **mini-NeRF
NumPy** (ray generator, volume rendering, training, diagnose-and-fix) dan
**Pusaka3D AR Explainer** (build model GLB/USDZ, server lokal, verifikasi
Playwright, deploy GitHub Pages, tes di HP). Ditulis untuk macOS, tetapi
bagian Python dan web juga berlaku di Linux/Windows dengan penyesuaian
perintah.

---

## 0. Demo langsung (paling gampang)

**Tidak perlu install atau terminal** — semua aset AR sudah ter-build dan
sudah live di GitHub Pages:

### **https://farisalfarizi001.github.io/Grafkom-5/**

Atau di laptop: scan QR di `~/Desktop/qr_ar_pages.png` (mengarah ke URL live
yang sama).

| Mau demo di | Langkah |
|---|---|
| **Laptop / desktop** | Buka URL di atas di Chrome/Safari. Putar model, klik hotspot `+` → panel info + daftar sumber muncul. Coba tombol **Quiz mode** dan **EN / ID**. |
| **iPhone** | Buka URL di atas di **Safari** (Chrome di iOS tidak bisa buka AR Quick Look) → tap **"View in your space (AR)"** → taruh candi di lantai/meja (skala tetap ±46 cm). Hotspot HTML tidak tampil di dalam mode AR (batasan Apple). |
| **Android** | Buka URL di atas di **Chrome** → tombol AR yang sama membuka Scene Viewer. *(belum diuji di HP Android)* |

**Yang bisa dicoba saat demo:** putar model 3D, klik tiap hotspot
(`Kaki Candi`, `Tubuh Candi`, `Atap Bertingkat`, `Puncak / Stupa`,
`Candi Perwara`), lihat panel info + 3 link sumber yang bisa diklik,
ganti bahasa `EN / ID` (panel yang terbuka ikut berubah), lalu nyalakan
**Quiz mode** dan pilih bagian yang diminta.

### Kalau mau running lokal di laptop

```bash
cd "/Users/hersanda/SEMESTER 5/GRAFIKA KOMPUTER/Module5/ar_app"
python3 serve.py
```

Lalu buka **http://localhost:8743/index.html**.

Kalau port `8743` sudah terpakai, pakai port lain: `python3 serve.py 8755`
lalu buka `http://localhost:8755/index.html`.

> **Jangan double-click `index.html`** (`file://`) — hotspot tidak akan muncul
> karena `fetch("assets/hotspots.json")` diblokir browser. Harus lewat
> `serve.py` atau GitHub Pages. Aset `.glb`, `.usdz`, dan `hotspots.json`
> sudah ter-commit, jadi **tidak perlu build ulang** untuk demo.

### Cek cepat dari terminal (opsional)

```bash
cd "/Users/hersanda/SEMESTER 5/GRAFIKA KOMPUTER/Module5"

python3 tests.py                        # -> ALL CHECKS PASSED (67 ok)

# verifikasi app via Playwright (server lokal harus jalan di 8743)
python3 ar_app/verify_ar_app.py http://localhost:8743   # -> 17 ok

python3 experiment_sigma_init.py        # eksperimen G (sigma_raw sweep)
python3 ar_app/make_model_glb.py        # rebuild GLB + USDZ + hotspots.json
```

Di mesin ini dependency sudah terpasang. Untuk mesin baru:
`python3 -m pip install -r requirements.txt` (tambahan
`requirements-dev.txt` + `python3 -m playwright install chromium` kalau mau
menjalankan `verify_ar_app.py`).

---

**Toolchain yang dipakai saat project ini diverifikasi:**

| Komponen | Versi |
|---|---|
| Python | 3.11.0 (3.10+ cukup) |
| NumPy | 1.26.4 |
| pygltflib | 1.16.5 |
| usd-core | 26.11 |
| Pillow | 12.2.0 |
| Playwright | 1.62.0 + Chromium headless shell |
| OS | macOS (Apple Silicon) |

---

## 1. Ringkasan cepat

Semua perintah Python dijalankan dari **root folder `Module5`**:

```bash
cd "/Users/hersanda/SEMESTER 5/GRAFIKA KOMPUTER/Module5"
```

| Yang ingin dijalankan | Perintah singkat | Hasil yang diharapkan |
|---|---|---|
| Semua tes (NeRF + aset AR) | `python3 tests.py` | `ALL CHECKS PASSED (67 ok)` (~6 dtk) |
| E1: pinhole ray | `python3 ray_generator.py` | arah `(0.625, 0.000, -0.781)` |
| E2: volume compositing | `python3 volume_render.py` | warna akhir `(0.500, 0.250, 0.250)` |
| Buat dataset 8 view | `python3 capture.py` | 8 × `view_*.ppm` + `poses.json` |
| Training voxel grid | `python3 fit_nerf_toy.py` | train **20.69 dB**, novel **14.44 dB** |
| Diagnose-and-fix view coverage | `python3 nerf_bug.py` | buggy 9.30 dB vs fixed 12.02 dB (**+2.71 dB**) |
| Eksperimen sigma_raw (G) | `python3 experiment_sigma_init.py` | tabel sweep + `docs/figures/sigma_init_sweep.png` (~29 dtk) |
| Build model AR (GLB + USDZ + hotspot) | `python3 ar_app/make_model_glb.py` | `.glb` 51.5 KB (bertekstur), `.usdz` 67.5 KB, 5 hotspot + 3 sumber masing-masing |
| Jalankan AR app lokal | `cd ar_app && python3 serve.py` | `http://localhost:8743/index.html` |
| Verifikasi otomatis (Playwright) | `python3 ar_app/verify_ar_app.py` | `ALL CHECKS PASSED (17 ok)` |
| Deploy publik (HTTPS) | push ke `main` | `https://farisalfarizi001.github.io/Grafkom-5/` |

> **Penting:** AR app **tidak bisa** dibuka lewat double-click `index.html`
> (`file://`). `fetch("assets/hotspots.json")` diblokir CORS, jadi harus lewat
> server HTTP (`serve.py`) atau GitHub Pages.

> **Laporan & bukti (F):** lihat `docs/REPORT_DRAFT.md` (A1–A5),
> `docs/baseline_starter.md`, `docs/diagnose_and_fix.md`,
> `docs/sigma_init_sweep.md`, `docs/toolchain.md`, `docs/viva_cheatsheet.md`,
> `docs/lab2_e1_e2_output.txt`, `docs/hotspot_notes.md`,
> `docs/clean_clone_transcript.txt`, dan gambar di `docs/figures/`.

---

## 2. Prasyarat

### 2.1 Python dan dependency

```bash
python3 --version                     # 3.10+ (diverifikasi di 3.11.0)
python3 -m pip install -r requirements.txt
```

Isi `requirements.txt`:

| Paket | Dipakai oleh |
|---|---|
| `numpy` | semua kode NeRF |
| `pygltflib` | `ar_app/make_model_glb.py` → `.glb` |
| `usd-core` | `ar_app/make_model_glb.py` → `.usdz` (iOS Quick Look) |
| `pillow` | `ar_app/make_model_glb.py` → konversi `relief.ppm` ke `relief.png` |
| `matplotlib` | `experiment_sigma_init.py` → grafik sigma sweep |

Untuk verifikasi browser (opsional, tidak perlu untuk menjalankan app):

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m playwright install chromium        # ~100 MB
```

### 2.2 Browser dan HP

- **Desktop**: Chrome/Edge/Firefox untuk melihat halaman dan hotspot.
- **iPhone**: **Safari** (Chrome di iOS tidak bisa membuka AR Quick Look).
  Butuh iOS 12+; sudah diuji di iPhone lewat Safari → AR Quick Look (model dan versi iOS belum tercatat di README).
- **Android**: Chrome → Scene Viewer (memakai `.glb`).

### 2.3 Git (khusus deploy)

Git + akses push ke `git@github.com:farisalfarizi001/Grafkom-5.git`
(SSH key sudah terpasang di mesin ini).

---

## 3. Struktur folder yang penting

```text
Module5/
├── ray_generator.py          # E1: pinhole camera -> ray
├── volume_render.py          # E2: alpha compositing 3 sampel
├── nerf_toy.py               # VoxelGrid + backward pass analitik + training
├── capture.py                # 8 view sintetik (poses.json + PPM)
├── fit_nerf_toy.py           # training + PSNR train/novel + PPM pembanding
├── nerf_bug.py               # 2 view vs 8 view (diagnose-and-fix)
├── experiment_sigma_init.py  # G: sweep sigma_raw init (-5, -2, 0, +2)
├── tests.py                  # 67 pemeriksaan (NeRF + aset AR + sumber + provenance)
├── requirements.txt          # dependency runtime
├── requirements-dev.txt      # dependency verifikasi (Playwright)
├── README.md                 # dokumentasi utama + tabel Verified
├── PANDUAN_RUNNING.md        # file ini
├── data/pusaka_capture/      # poses.json + view_000..315.ppm (8 file)
├── docs/                     # laporan A1–A5, baseline, eksperimen, toolchain, viva
│   └── figures/              # sigma_init_sweep.png + novel-view/bug comparisons
├── out/                      # hasil render (di-ignore Git)
├── .github/workflows/pages.yml   # deploy otomatis ke GitHub Pages
└── ar_app/
    ├── index.html            # <model-viewer> + hotspot + panel info
    ├── app.js                # hotspot, quiz, toggle EN/ID
    ├── style.css
    ├── serve.py              # HTTP server + MIME AR yang benar
    ├── verify_ar_app.py      # cek otomatis via Playwright (17 ok)
    ├── make_model_glb.py     # AKTIF: OBJ+PPM Modul 3 -> GLB + USDZ + hotspots.json (+ sumber)
    ├── make_temple_glb.py    # fallback prosedural 6 kotak (starter)
    ├── source_assets/        # pusaka_model.obj, relief.ppm, relief.png
    ├── assets/
    │   ├── pusaka_temple.glb   # Android / desktop
    │   ├── pusaka_temple.usdz  # iPhone AR Quick Look (ios-src)
    │   └── hotspots.json       # 5 hotspot dwibahasa + 3 sumber per hotspot
    └── screenshots/          # bukti render headless
```

---

## 4. Menjalankan bagian NeRF (NumPy only)

### 4.1 Tes cepat

```bash
python3 tests.py
```

Output akhir yang diharapkan:

```text
[ok] analytic vs finite-difference gradient, max|err| = 4.89e-11
[ok] 8-view vs 2-view novel-view PSNR gap = 2.71 dB (want > 1.0 dB)

ALL CHECKS PASSED (67 ok)
```

### 4.2 E1 — ray generator

```bash
python3 ray_generator.py
```

```text
pixel (400, 240), f=100, principal point (320, 240)
unnormalised camera-space direction = (0.800, -0.000, -1.000)
normalised direction                = (0.625, -0.000, -0.781)
```

### 4.3 E2 — volume rendering

```bash
python3 volume_render.py
```

```text
final pixel colour (R,G,B)    = (0.500, 0.250, 0.250)
sum of weights + background   = 1.000  (must be 1.0)
```

### 4.4 Capture + training

```bash
python3 capture.py          # tulis ulang data/pusaka_capture/ (deterministik)
python3 fit_nerf_toy.py     # ~15-30 dtk di CPU
```

```text
mean training-view PSNR = 20.69 dB
held-out novel view (22.5 deg, between two training views): PSNR = 14.44 dB
wrote out/novel_view_target.ppm, out/novel_view_predicted.ppm, out/novel_view_diff_x4.ppm
```

> Catatan: `capture.py` menulis ulang `poses.json`. Di NumPy 1.26 digit
> terakhir float bisa berbeda dari file yang di-commit (dibuat dengan NumPy
> 2.2); isinya identik secara matematis. Kalau mau repo tetap bersih:
> `git checkout -- data/pusaka_capture/poses.json` setelah capture.

### 4.5 Diagnose-and-fix — kenapa 2 view tidak cukup

```bash
python3 nerf_bug.py
```

```text
mean training-view PSNR = 19.49 dB
held-out novel view (190.0 deg) PSNR = 12.02 dB
novel-view PSNR improvement from spreading the views out: +2.71 dB
[ok] spreading the capture around the ring measurably fixes novel-view quality
```

### 4.6 Eksperimen `sigma_raw` (G)

```bash
python3 experiment_sigma_init.py     # ~29 dtk, butuh matplotlib
```

| `sigma_raw` init | iter 0 MSE | iter 200 MSE | iter 400 MSE | iter 800 MSE | novel PSNR (`22.5°`) |
|---|---|---|---|---|---|
| `-5.0` | 0.10842 | 0.07704 | 0.05453 | 0.04797 | 9.73 dB |
| `-2.0` | 0.06948 | 0.02815 | 0.01518 | 0.00822 | 19.56 dB |
| `0.0` | 0.13714 | 0.02095 | 0.01390 | 0.00912 | 14.44 dB |
| `2.0` | 0.15274 | 0.02802 | 0.02267 | 0.01864 | 11.24 dB |

Intinya: `sigma = softplus(sigma_raw)`, jadi gradiennya dikali
`sigmoid(sigma_raw)`. Nilai `-5.0` (`sigmoid ≈ 0.0067`) menyebabkan *crushed
gradient*; `+2.0` terlalu pekat sejak awal; pada scene ini `-2.0` terbaik.
Grafik: `docs/figures/sigma_init_sweep.png`; pembahasan:
`docs/sigma_init_sweep.md`.

---

## 5. Build model AR (GLB + USDZ + hotspot)

```bash
python3 ar_app/make_model_glb.py        # AKTIF: model Modul 3 + tekstur
# (fallback prosedural 6 kotak: python3 ar_app/make_temple_glb.py)
```

```text
source OBJ: 180 triangles, raw height 1.5200, signed volume -2.9764 (flipped inward winding)
scale_factor=0.296053, target_height_m=0.45
wrote .../ar_app/assets/pusaka_temple.glb (51.5 KB)
wrote .../ar_app/assets/pusaka_temple.usdz (67.5 KB)
wrote .../ar_app/assets/hotspots.json (5 hotspots)
```

Kenapa dua container:

| File | Dipakai siapa | Format |
|---|---|---|
| `pusaka_temple.glb` | Android Scene Viewer, WebXR, desktop | glTF binary, 1 mesh bertekstur (180 segitiga, 1 material + PNG tertanam) |
| `pusaka_temple.usdz` | iPhone AR Quick Look (`ios-src`) | USDZ (ZIP STORED, 64-byte aligned), 1 mesh + `UsdUVTexture` + `UsdPreviewSurface` (PNG tertanam) |

Keduanya dibangun dari geometri hasil parse `pusaka_model.obj` yang sama
oleh `make_model_glb.py`, jadi geometrinya tidak bisa berbeda. Build bersifat
deterministik: GLB byte-identik tiap kali (`764a8238…`), USDZ byte-stabil
(`28aa77bf…`).

### 5.1 Sumber per hotspot (E)

Setiap hotspot di `hotspots.json` punya array `sources` berisi `{label, url}`
(3 sumber per hotspot; 8 URL unik, diakses `2026-12-18`):
Wikipedia (Candi of Indonesia, Garbhagriha, Mount Meru, Stupa, Candi versi
Indonesia), Dinas Kebudayaan DIY, Encyclopaedia Britannica (Candi), dan
Kompas.com (Svarloka). Di app, daftar ini tampil di panel info sebagai link
yang bisa diklik (buka tab baru), dengan judul "Sources" / "Sumber".
`hotspots.json` juga mencatat `sources_accessed`. Klaim yang belum bersumber
spesifik (geometri model yang disederhanakan) didaftar di README bagian
"Claims not specifically sourced".

Cek cepat USDZ tanpa HP:

```bash
python3 - <<'PY'
import zipfile
from pxr import Usd, UsdGeom
p = "ar_app/assets/pusaka_temple.usdz"
print(zipfile.ZipFile(p).namelist())
st = Usd.Stage.Open(p)
print("up:", UsdGeom.GetStageUpAxis(st), "defaultPrim:", st.GetDefaultPrim().GetPath())
print("meshes:", len([x for x in st.Traverse() if x.IsA(UsdGeom.Mesh)]))
PY
```

---

## 6. Menjalankan AR app secara lokal

```bash
cd ar_app
python3 serve.py                 # default port 8743
```

Terminal menampilkan:

```text
Serving /Users/.../Module5/ar_app
  desktop : http://localhost:8743/index.html
  phone   : http://192.168.x.x:8743/index.html   <- same Wi-Fi, open in Safari/Chrome
Press Ctrl-C to stop.
```

- **Desktop**: buka `http://localhost:8743/index.html`.
- **HP satu Wi-Fi**: buka URL `phone` di atas (bisa juga dari scan QR yang
  kamu buat sendiri dari URL itu).

> Jangan pakai `python3 -m http.server` biasa untuk tes iPhone: dia menyajikan
> `.usdz` sebagai `application/octet-stream`, dan Quick Look menolaknya.
> `serve.py` mengirim `model/vnd.usdz+zip` dan `model/gltf-binary`.

### 6.1 Tes di iPhone (AR Quick Look)

1. Pastikan Mac dan iPhone satu jaringan Wi-Fi.
2. Buka URL `phone` di **Safari iPhone**.
3. Tekan **"View in your space (AR)"** → kamera terbuka, candi muncul,
   letakkan di meja/lantai (skala tetap ~46 cm).
4. Hotspot HTML **tidak tampil di dalam Quick Look** — itu batasan Apple.
   Hotspot hanya muncul di viewer 3D dalam halaman.

### 6.2 Tes di Android (Scene Viewer)

Sama seperti iPhone, tapi lewat Chrome; tombol AR memakai `.glb`.

### 6.3 Verifikasi otomatis (Playwright)

Jalankan `serve.py` di satu terminal, lalu di terminal lain:

```bash
cd ar_app
python3 verify_ar_app.py         # default http://localhost:8743
```

Output yang diharapkan (17 ok):

```text
[ok] model-viewer element exists
[ok] model reported loaded
[ok] model reported visible (rendered)
[ok] a real WebGL <canvas> was created inside model-viewer
[ok] 5 hotspots injected from hotspots.json (found 5)
[ok] AR launch button present
[ok] model-viewer has an ios-src for iPhone (AR Quick Look)
[ok] ios-src asset fetches successfully (assets/pusaka_temple.usdz -> 200)
[ok] ios-src asset is a real .usdz (ZIP magic bytes)
[ok] clicking a hotspot opens the info panel (title='Finial (puncak / stupa)')
[ok] info panel lists clickable sources (3 links, heading 'Sources')
[ok] sources heading is in English ('Sources') on first load
[ok] language toggle changes the open panel text ('Finial (puncak / stupa)' -> 'Puncak / Stupa')
[ok] sources heading is localised to Indonesian ('Sumber')
[ok] every hotspot shows >= 1 https source link (5/5)
[ok] quiz mode picks a target (...)
[ok] no uncaught JS errors on the page

ALL CHECKS PASSED (17 ok)
```

Script juga menimpa file di `ar_app/screenshots/`.

---

## 7. Deploy ke GitHub Pages (supaya bisa dibuka dari HP mana pun)

Repo: `git@github.com:farisalfarizi001/Grafkom-5.git`
Workflow: `.github/workflows/pages.yml` (otomatis saat push ke `main`,
meng-upload folder `ar_app/` sebagai root situs).

### 7.1 Sekali saja: aktifkan Pages

1. Buka https://github.com/farisalfarizi001/Grafkom-5/settings/pages
2. **Build and deployment → Source** → pilih **GitHub Actions**.
3. (Kalau muncul tombol **Save**, klik Save.)

Status sekarang: **AKTIF** (sejak 2026-12-18). Source sudah diset ke
GitHub Actions, workflow `2e418a4` sukses, dan situs live di
`https://farisalfarizi001.github.io/Grafkom-5/` (diverifikasi 17 ok).

### 7.2 Push perubahan

```bash
cd "/Users/hersanda/SEMESTER 5/GRAFIKA KOMPUTER/Module5"
git status
git add -A
git commit -m "pesan perubahan"
git push
```

### 7.3 Pantau deploy

https://github.com/farisalfarizi001/Grafkom-5/actions

- Workflow: **Deploy AR App to GitHub Pages**.
- Sukses = semua step hijau: `Setup Pages` → `Upload artifact` ≈ →
  `Deploy to GitHub Pages`.
- URL situs: **https://farisalfarizi001.github.io/Grafkom-5/**
  (juga tampil di banner Settings → Pages dan di job `deploy`).

Cek cepat dari terminal:

```bash
curl -sI https://farisalfarizi001.github.io/Grafkom-5/ | head -1
# HTTP/2 200
```

---

## 8. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `ModuleNotFoundError: pygltflib` | dependency belum di-install | `python3 -m pip install -r requirements.txt` |
| `usd-core is required to write the .usdz` | `usd-core` belum ada | `python3 -m pip install usd-core` |
| Halaman blank / hotspot tidak muncul, console `fetch` error | dibuka via `file://` | jalankan `serve.py` dan buka `http://localhost:8743` |
| Tombol AR tidak muncul di iPhone | buka lewat `http.server` biasa (MIME salah), atau tidak lewat Safari | pakai `serve.py` / GitHub Pages, buka di Safari |
| Tombol AR tidak muncul di desktop | normal — desktop tidak punya AR viewer | wajar; tes di HP |
| Hotspot tidak muncul saat kamera AR terbuka | batasan AR Quick Look / Scene Viewer (hanya render model native) | bukan bug; lihat README "Known limitations" |
| Halaman `.github.io` → 404 | Pages belum aktif atau deploy belum selesai | cek Settings → Pages dan tab Actions |
| Workflow gagal di `Setup Pages` | Pages belum di-set ke GitHub Actions | Settings → Pages → Source → GitHub Actions → push lagi |
| `compress_type` / USDZ ditolak Quick Look | file di-zip ulang manual | selalu generate lewat `python3 ar_app/make_model_glb.py` |
| `verify_ar_app.py`: `ModuleNotFoundError: playwright` | dev dependency belum ada | `python3 -m pip install -r requirements-dev.txt && python3 -m playwright install chromium` |

---

## 9. Urutan verifikasi penuh (dari nol)

```bash
cd "/Users/hersanda/SEMESTER 5/GRAFIKA KOMPUTER/Module5"
python3 -m pip install -r requirements.txt
python3 ray_generator.py
python3 volume_render.py
python3 capture.py
python3 fit_nerf_toy.py
python3 nerf_bug.py
python3 tests.py                       # -> ALL CHECKS PASSED (67 ok)
python3 ar_app/make_model_glb.py       # -> .glb + .usdz + hotspots.json (model Modul 3)
cd ar_app && python3 serve.py &        # server lokal
python3 verify_ar_app.py               # -> ALL CHECKS PASSED (17 ok)
```

Setelah itu: buka URL GitHub Pages di iPhone (Safari) / Android (Chrome) dan
tekan **"View in your space (AR)"**.

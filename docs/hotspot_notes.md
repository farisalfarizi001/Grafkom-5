# Catatan Hotspot: Penempatan, Culling, dan Oklusi

Dokumen ini merangkum fakta yang bisa diverifikasi dari repo tentang lima
hotspot di aplikasi AR. Tidak ada klaim pengukuran oklusi perangkat fisik di
sini.

## Penempatan (mesh-anchored)

Hotspot dihitung di `ar_app/make_model_glb.py` (`pick_surface_hotspot`) dari
segitiga mesh yang sudah diskalakan ke tinggi `0.45 m`:

- Filter segitiga pada rentang fraksi-y tertentu dan normal yang searah
  preferensi (`> 0.7` dot product).
- Ambil yang paling luar sepanjang arah preferensi; rata-rata segitiga
  kembar pada satu quad agar titik berada di tengah bidang.
- Geser `0.004 m` sepanjang normal.

| id | Rentang fraksi-y | Arah normal | Posisi (m) | Normal |
|---|---|---|---|---|
| `base` | `0.000–0.225` | `+z` | `(0, 0.05181, 0.30005)` | `(0, 0, 1)` |
| `body` | `0.400–0.555` | `+z` | `(0, 0.2176, 0.19939)` | `(0, 0, 1)` |
| `roof` | `0.565–0.890` | `+z` | `(0, 0.28125, 0.15203)` | `(0, 0, 1)` |
| `stupa` | `0.905–1.000` | `+y` | `(0, 0.454, 0)` | `(0, 1, 0)` |
| `perwara` | `0.000–0.285` | `(1, 0, 1)` | `(0.25263, 0.05921, 0.28821)` | `(0, 0, 1)` |

`tests.py` menghitung jarak titik ke permukaan mesh secara eksak untuk
semua hotspot: hasilnya `0.00400 m` (ambang `<= 0.01 m`), dan semua normal
memiliki panjang unit `1.0`.

## Culling dan oklusi

- `<model-viewer>` menentukan visibilitas hotspot berdasarkan arah normal
  terhadap kamera (*normal-based culling*, kurang lebih dot product). Ia
  tidak melakukan raycast ke mesh untuk setiap hotspot.
- `ar_app/app.js` **tidak** mengimplementasikan pengecekan oklusi tambahan;
  jadi pada sudut kamera tertentu sebuah hotspot bisa tampil walaupun secara
  geometris ada bagian mesh lain di depannya.
- Hotspot `stupa` berada di puncak dengan normal `+y`, sehingga paling aman
  dari oklusi struktur lain. Hotspot di badan (`base`, `body`, `roof`,
  `perwara`) memakai normal `+z` sehingga memudar saat kamera berada di
  belakang.
- Di dalam Scene Viewer (Android) dan AR Quick Look (iOS), hotspot HTML
  **tidak ditampilkan** — kedua viewer native hanya merender model. Hotspot
  hanya interaktif di viewer 3D dalam halaman.

## Batasan

- Belum ada pengukuran oklusi (raycast/sudut kamera) yang tercatat untuk
  model Modul 3 ini; jangan mengutip angka oklusi dari repo lain.
- Jika ingin menambah pengukuran, gunakan
  `modelViewer.queryHotspot(slot).facingCamera` dan
  `positionAndNormalFromPoint` di browser, catat sudut kamera, jarak, dan
  versi `<model-viewer>`.

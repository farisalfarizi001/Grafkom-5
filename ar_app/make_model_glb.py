"""Convert Module 3's own low-poly temple (source_assets/pusaka_model.obj +
source_assets/relief.ppm) into the AR app's assets:

  assets/pusaka_temple.glb   -- Android Scene Viewer / WebXR / desktop
  assets/pusaka_temple.usdz  -- iOS AR Quick Look (ios-src)
  assets/hotspots.json       -- 5 bilingual hotspots anchored to the mesh

Why this replaces make_temple_glb.py as the *active* build: the starter's
procedural candi had 6 flat-coloured primitives and hand-typed hotspot
coordinates. The Module 3 model is the student's own graded geometry (15
blocks: 7 main tiers + 4 corner shrines x2, 180 triangles) with UVs and a
procedural sandstone texture, so the AR subject is now real coursework
material rather than a stand-in. make_temple_glb.py stays in the repo as the
reference/fallback generator.

Pipeline, all deterministic (no RNG, no Blender):
  1. parse OBJ (v / vt / f v/vt), triangulate, unshare per corner (flat normals)
  2. fix winding: the Module 3 OBJ is wound inward (top face normal points -y);
     flip every triangle if the signed volume is negative
  3. scale to TARGET_HEIGHT_M = 0.45 m (tabletop AR, ar-scale="fixed"),
     base at y = 0, centred on XZ
  4. flip V for glTF/USD (v = 1 - v_obj) and embed the PNG texture
  5. hotspots come from actual scaled triangles: pick the outermost triangle
     within a y-fraction band facing a preferred direction, then offset
     0.004 m along its normal -> they cannot drift when the model changes

Run:  python ar_app/make_model_glb.py
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile

import numpy as np
import pygltflib as gltf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "source_assets")
OUT_DIR = os.path.join(HERE, "assets")

OBJ_PATH = os.path.join(SRC_DIR, "pusaka_model.obj")
PPM_PATH = os.path.join(SRC_DIR, "relief.ppm")
PNG_PATH = os.path.join(SRC_DIR, "relief.png")
GLB_PATH = os.path.join(OUT_DIR, "pusaka_temple.glb")
USDZ_PATH = os.path.join(OUT_DIR, "pusaka_temple.usdz")
HOTSPOTS_PATH = os.path.join(OUT_DIR, "hotspots.json")

TARGET_HEIGHT_M = 0.45
HOTSPOT_SURFACE_OFFSET_M = 0.004


# ---------------------------------------------------------------------------
# OBJ -> unshared triangles
# ---------------------------------------------------------------------------

def parse_obj(path):
    """Parse `v`, `vt`, `f` (v/vt) into per-corner arrays.

    Returns positions (N,3), uvs (N,2) in OBJ convention (v up), normals (N,3)
    flat per face, and indices arange(N). Every triangle corner gets its own
    vertex so flat normals stay crisp on the box edges.
    """
    raw_v, raw_vt, faces = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            tag = parts[0]
            if tag == "v":
                raw_v.append([float(x) for x in parts[1:4]])
            elif tag == "vt":
                raw_vt.append([float(x) for x in parts[1:3]])
            elif tag == "f":
                corners = []
                for tok in parts[1:]:
                    p = tok.split("/")
                    vi = int(p[0]) - 1
                    ti = int(p[1]) - 1 if len(p) > 1 and p[1] else -1
                    corners.append((vi, ti))
                for i in range(1, len(corners) - 1):       # fan triangulation
                    faces.append((corners[0], corners[i], corners[i + 1]))

    raw_v = np.array(raw_v, dtype=np.float64)
    raw_vt = np.array(raw_vt, dtype=np.float64) if raw_vt else np.zeros((1, 2))
    if len(raw_vt) < len(raw_v):
        raw_vt = np.zeros((len(raw_v), 2))

    pos, uv, nrm = [], [], []
    for tri in faces:
        a, b, c = (raw_v[vi] for vi, _ in tri)
        n = np.cross(b - a, c - a)
        n = n / (np.linalg.norm(n) + 1e-12)
        for vi, ti in tri:
            pos.append(raw_v[vi])
            uv.append(raw_vt[ti] if ti >= 0 else (0.0, 0.0))
            nrm.append(n)
    pos = np.array(pos, dtype=np.float64)
    uv = np.array(uv, dtype=np.float64)
    nrm = np.array(nrm, dtype=np.float64)
    idx = np.arange(len(pos), dtype=np.uint16)
    return pos, uv, nrm, idx, len(faces)


def signed_volume(pos, idx):
    """Signed volume of a closed triangle mesh via the divergence theorem.
    Positive = outward CCW winding, negative = inward winding."""
    tri = pos[idx].reshape(-1, 3, 3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def fix_winding(pos, uv, nrm, idx):
    """Flip every triangle (swap columns 1 and 2) if the mesh is inside-out."""
    vol = signed_volume(pos, idx)
    if vol < 0.0:
        # Swap the last two corners of every triangle in the per-corner
        # arrays (indices stay arange); then recompute normals from winding.
        p = pos.reshape(-1, 3, 3)[:, [0, 2, 1], :].reshape(-1, 3)
        t = uv.reshape(-1, 3, 2)[:, [0, 2, 1], :].reshape(-1, 2)
        pos, uv, nrm = p, t, _face_normals(p)
    return pos, uv, nrm, idx, vol


def _face_normals(pos):
    """Flat normal per triangle corner, recomputed from winding."""
    tri = pos.reshape(-1, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    return np.repeat(n, 3, axis=0)


def scale_and_center(pos, target_height=TARGET_HEIGHT_M):
    """Uniformly scale to `target_height` metres, base at y = 0, centred on XZ."""
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    raw_h = float(hi[1] - lo[1])
    k = target_height / raw_h
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    out = pos.copy()
    out[:, 0] = (out[:, 0] - cx) * k
    out[:, 1] = (out[:, 1] - lo[1]) * k
    out[:, 2] = (out[:, 2] - cz) * k
    return out, k, raw_h


# ---------------------------------------------------------------------------
# Texture: PPM -> PNG (glTF cannot carry PPM)
# ---------------------------------------------------------------------------

def ppm_to_png(ppm_path, png_path):
    if not os.path.exists(ppm_path):
        raise SystemExit(f"missing source texture: {ppm_path}")
    Image.open(ppm_path).convert("RGB").save(png_path, format="PNG", optimize=True)
    return png_path


# ---------------------------------------------------------------------------
# GLB writer (single textured mesh, embedded PNG)
# ---------------------------------------------------------------------------

def write_glb(path, pos, nrm, uv, idx, png_path):
    with open(png_path, "rb") as f:
        png_bytes = f.read()

    pos_bytes = pos.astype("<f4").tobytes()
    nrm_bytes = nrm.astype("<f4").tobytes()
    uv_bytes = uv.astype("<f4").tobytes()
    idx_bytes = idx.astype("<u2").tobytes()

    def pad4(b):
        return b + b"\x00" * ((4 - len(b) % 4) % 4)

    blob = b""
    pos_off = len(blob); blob += pos_bytes
    nrm_off = len(blob); blob += nrm_bytes
    uv_off = len(blob); blob += uv_bytes
    idx_off = len(blob); blob += pad4(idx_bytes)
    tex_off = len(blob); blob += pad4(png_bytes)

    doc = gltf.GLTF2()
    doc.asset = gltf.Asset(
        version="2.0",
        generator="Module5 make_model_glb.py (from Module 3 pusaka_model.obj + relief.ppm)",
    )
    doc.scenes = [gltf.Scene(nodes=[0])]
    doc.scene = 0
    doc.bufferViews = [
        gltf.BufferView(buffer=0, byteOffset=pos_off, byteLength=len(pos_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=nrm_off, byteLength=len(nrm_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=uv_off, byteLength=len(uv_bytes), target=gltf.ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=idx_off, byteLength=len(idx_bytes), target=gltf.ELEMENT_ARRAY_BUFFER),
        gltf.BufferView(buffer=0, byteOffset=tex_off, byteLength=len(png_bytes)),
    ]
    doc.accessors = [
        gltf.Accessor(bufferView=0, componentType=gltf.FLOAT, count=len(pos), type=gltf.VEC3,
                      min=pos.min(axis=0).tolist(), max=pos.max(axis=0).tolist()),
        gltf.Accessor(bufferView=1, componentType=gltf.FLOAT, count=len(nrm), type=gltf.VEC3),
        gltf.Accessor(bufferView=2, componentType=gltf.FLOAT, count=len(uv), type=gltf.VEC2),
        gltf.Accessor(bufferView=3, componentType=gltf.UNSIGNED_SHORT, count=len(idx), type=gltf.SCALAR),
    ]
    doc.images = [gltf.Image(bufferView=4, mimeType="image/png", name="relief")]
    doc.samplers = [gltf.Sampler(magFilter=gltf.LINEAR, minFilter=gltf.LINEAR_MIPMAP_LINEAR)]
    doc.textures = [gltf.Texture(sampler=0, source=0)]
    doc.materials = [gltf.Material(
        name="sandstone_relief",
        pbrMetallicRoughness=gltf.PbrMetallicRoughness(
            baseColorTexture=gltf.TextureInfo(index=0),
            metallicFactor=0.05,
            roughnessFactor=0.88,
        ),
    )]
    doc.meshes = [gltf.Mesh(
        name="pusaka_temple",
        primitives=[gltf.Primitive(
            attributes=gltf.Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2),
            indices=3, material=0)],
    )]
    doc.nodes = [gltf.Node(mesh=0, name="PusakaTemple")]
    doc.buffers = [gltf.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(blob)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc.save_binary(path)
    return doc


# ---------------------------------------------------------------------------
# USDZ writer (same mesh + texture, for iOS AR Quick Look)
# ---------------------------------------------------------------------------

def write_usdz(path, pos, nrm, uv, idx, png_path):
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("usd-core is required for the .usdz:\n  python -m pip install usd-core") from exc

    from make_temple_glb import _normalize_usdz_timestamps

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/Root/PusakaTemple")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pos]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in nrm]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(idx) // 3)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in idx]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray([
        Gf.Vec3f(*map(float, pos.min(axis=0))), Gf.Vec3f(*map(float, pos.max(axis=0)))]))
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, t)) for t in uv]))

    mat = UsdShade.Material.Define(stage, "/Root/Looks/sandstone_relief")
    pbr = UsdShade.Shader.Define(stage, "/Root/Looks/sandstone_relief/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)

    reader = UsdShade.Shader.Define(stage, "/Root/Looks/sandstone_relief/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")

    tex = UsdShade.Shader.Define(stage, "/Root/Looks/sandstone_relief/diffuseTexture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("relief.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")

    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Package the .usda together with its referenced relief.png (usdzip packs
    # relative asset dependencies), then zero the zip timestamps so the file
    # is byte-stable across rebuilds.
    tmp_dir = tempfile.mkdtemp()
    usda_path = os.path.join(tmp_dir, "pusaka_temple.usda")
    try:
        stage.GetRootLayer().Export(usda_path)
        shutil.copyfile(png_path, os.path.join(tmp_dir, "relief.png"))
        UsdUtils.CreateNewUsdzPackage(usda_path, path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    _normalize_usdz_timestamps(path)
    return path


# ---------------------------------------------------------------------------
# Hotspots computed from the scaled mesh
# ---------------------------------------------------------------------------

def pick_surface_hotspot(pos, nrm, y_frac_range, dir_pref, offset=HOTSPOT_SURFACE_OFFSET_M):
    """Outermost triangle in a y-band whose normal points along `dir_pref`.
    Returns (position, normal) as rounded Python lists in metres."""
    tri_pos = pos.reshape(-1, 3, 3)
    tri_norm = nrm.reshape(-1, 3, 3).mean(axis=1)
    tri_norm = tri_norm / np.clip(np.linalg.norm(tri_norm, axis=1, keepdims=True), 1e-12, None)
    cent = tri_pos.mean(axis=1)

    total_h = float(pos[:, 1].max() - pos[:, 1].min())
    y_lo, y_hi = y_frac_range[0] * total_h, y_frac_range[1] * total_h
    pref = np.array(dir_pref, dtype=float)
    pref = pref / np.linalg.norm(pref)

    mask = (cent[:, 1] >= y_lo) & (cent[:, 1] <= y_hi) & ((tri_norm @ pref) > 0.7)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        raise ValueError(f"no triangles in y_frac={y_frac_range} facing {dir_pref}")
    best = int(idxs[int(np.argmax(cent[idxs] @ pref))])
    # A quad face is two coplanar triangles with equal score; averaging all
    # tied winners centres the hotspot on the face instead of on one half.
    scores = cent[idxs] @ pref
    # A quad face is two coplanar triangles with equal score; average those
    # (same normal, equal score) so the hotspot sits centred on the face.
    tied = idxs[(scores >= scores.max() - 1e-6)
                & ((tri_norm[idxs] @ tri_norm[best]) > 0.999)]
    c = cent[tied].mean(axis=0)
    n = tri_norm[tied].mean(axis=0)
    n = n / (np.linalg.norm(n) + 1e-12)
    p = c + offset * n
    return [round(float(v), 5) for v in p], [round(float(v), 5) for v in n]


HOTSPOT_TEXT = {
    "base": dict(
        name_en="Base (kaki candi)", name_id="Kaki Candi",
        text_en="The wide stepped base represents Bhurloka, the world of ordinary "
                "human life, in the three-part cosmology of many Hindu-Buddhist "
                "candi in Java. It is also the structural foundation "
                "carrying the whole building's weight.",
        text_id="Kaki candi berundak yang lebar melambangkan Bhurloka, alam kehidupan "
                "manusia biasa, dalam kosmologi tiga tingkat yang dianut banyak candi "
                "Hindu-Buddha di Jawa. Bagian ini juga menjadi fondasi "
                "struktural yang menopang seluruh bangunan.",
        sources=["candi_en", "jogja", "britannica"]),
    "body": dict(
        name_en="Body (tubuh candi)", name_id="Tubuh Candi",
        text_en="The body represents Bhuvarloka, the middle realm. In a real candi "
                "this section usually holds the inner chamber (garbhagriha) where "
                "a statue of a deity was placed.",
        text_id="Tubuh candi melambangkan Bhuvarloka, alam pertengahan. Pada candi "
                "sesungguhnya, bagian ini biasanya menyimpan bilik utama (garbhagriha) "
                "tempat arca dewa diletakkan.",
        sources=["candi_en", "garbhagriha", "jogja"]),
    "roof": dict(
        name_en="Tiered roof (atap)", name_id="Atap Bertingkat",
        text_en="The receding tiers of the roof represent Svarloka, the heavens. "
                "Each smaller tier steps the building visually toward the sky and "
                "toward the finial at its peak.",
        text_id="Atap yang mengecil bertingkat melambangkan Svarloka, alam para dewa. "
                "Setiap tingkat yang makin kecil membawa bangunan secara visual naik "
                "menuju langit dan puncaknya.",
        sources=["candi_en", "jogja", "kompas"]),
    "stupa": dict(
        name_en="Finial (puncak / stupa)", name_id="Puncak / Stupa",
        text_en="The finial crowns the temple and, in Hindu-Buddhist cosmology, "
                "represents the peak of Mount Meru -- the mythical cosmic mountain "
                "the entire candi is a model of.",
        text_id="Puncak menahkotai candi dan, dalam kosmologi Hindu-Buddha, "
                "melambangkan puncak Gunung Meru -- gunung kosmis mitologis yang "
                "direpresentasikan oleh seluruh bangunan candi.",
        sources=["candi_en", "meru", "stupa"]),
    "perwara": dict(
        name_en="Corner shrine (candi perwara)", name_id="Candi Perwara",
        text_en="The four small shrines at the corners are ancillary temples "
                "(candi perwara). In Javanese temple compounds, these smaller "
                "companion shrines surround the main temple in regular rows.",
        text_id="Empat bangunan kecil di sudut adalah candi perwara. Dalam kompleks "
                "percandian di Jawa, candi pendamping yang lebih kecil ini "
                "mengelilingi candi utama dalam barisan yang rapi.",
        sources=["candi_en", "candi_id", "jogja"]),
}

# ---------------------------------------------------------------------------
# Per-hotspot sources / attribution (E)
# ---------------------------------------------------------------------------
# Every educational claim in HOTSPOT_TEXT is backed by public references,
# stored in hotspots.json under each hotspot's "sources" and rendered as
# clickable links in the info panel. "jogja" is the official cultural agency
# of the Yogyakarta Special Region; the rest are encyclopedic/news references.
SOURCES_ACCESSED = "2026-12-18"
SOURCES = {
    "candi_en": dict(
        label="Wikipedia - Candi of Indonesia",
        url="https://en.wikipedia.org/wiki/Candi_of_Indonesia"),
    "candi_id": dict(
        label="Wikipedia (Indonesia) - Candi",
        url="https://id.wikipedia.org/wiki/Candi"),
    "garbhagriha": dict(
        label="Wikipedia - Garbhagriha",
        url="https://en.wikipedia.org/wiki/Garbhagriha"),
    "meru": dict(
        label="Wikipedia - Mount Meru",
        url="https://en.wikipedia.org/wiki/Mount_Meru"),
    "stupa": dict(
        label="Wikipedia - Stupa",
        url="https://en.wikipedia.org/wiki/Stupa"),
    "jogja": dict(
        label="Dinas Kebudayaan DIY - Sekilas Mengenal Candi, Bagian dan Pembuatannya",
        url="https://budaya.jogjaprov.go.id/berita/detail/1754-sekilas-mengenal-candi-bagian-dan-pembuatannya"),
    "britannica": dict(
        label="Encyclopaedia Britannica - Candi",
        url="https://www.britannica.com/topic/candi"),
    "kompas": dict(
        label="Kompas.com - Svarloka, Atap Candi yang Mewakili Dunia Dewa",
        url="https://www.kompas.com/stori/read/2023/02/07/170000279/svarloka-atap-candi-yang-mewakili-dunia-dewa"),
}


def build_hotspots(pos, nrm, raw_height, scale_factor):
    # y-fractions come from the Module 3 tier heights / raw_height (1.52):
    #   base tier 0.00-0.35, body 0.35-0.85, roof 0.85-1.36, finial 1.36-1.52,
    #   corner shrines 0.00-0.44
    picks = {
        "base":    ((0.00, 0.225), (0.0, 0.0, 1.0)),
        # tier 3 only: tier-2's band would also catch the corner-shrine fronts
        "body":    ((0.400, 0.555), (0.0, 0.0, 1.0)),
        "roof":    ((0.565, 0.890), (0.0, 0.0, 1.0)),
        "stupa":   ((0.905, 1.000), (0.0, 1.0, 0.0)),
        "perwara": ((0.000, 0.285), (1.0, 0.0, 1.0)),
    }
    hotspots = []
    for hid, (yfrac, pref) in picks.items():
        p, n = pick_surface_hotspot(pos, nrm, yfrac, pref)
        meta = dict(HOTSPOT_TEXT[hid])
        meta["sources"] = [dict(SOURCES[key]) for key in meta["sources"]]
        hotspots.append(dict(id=hid, part=f"{hid} (mesh-anchored)", position=p, normal=n,
                             **meta))
    return hotspots


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ppm_to_png(PPM_PATH, PNG_PATH)

    pos, uv, nrm, idx, n_tris = parse_obj(OBJ_PATH)
    pos, uv, nrm, idx, vol = fix_winding(pos, uv, nrm, idx)
    pos_s, k, raw_h = scale_and_center(pos, TARGET_HEIGHT_M)
    uv[:, 1] = 1.0 - uv[:, 1]          # OBJ bottom-left -> glTF/USD top-left

    write_glb(GLB_PATH, pos_s, nrm, uv, idx, PNG_PATH)
    write_usdz(USDZ_PATH, pos_s, nrm, uv, idx, PNG_PATH)

    hotspots = build_hotspots(pos_s, nrm, raw_h, k)
    payload = {
        "model": "pusaka_temple.glb",
        "subject": "Pusaka3D temple -- Module 3 low-poly model (7 main tiers + 4 corner shrines)",
        "scale": {
            "target_height_m": TARGET_HEIGHT_M,
            "raw_height_units": round(raw_h, 6),
            "scale_factor": round(k, 6),
        },
        "sources_accessed": SOURCES_ACCESSED,
        "hotspots": hotspots,
    }
    with open(HOTSPOTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"source OBJ: {n_tris} triangles, raw height {raw_h:.4f}, signed volume {vol:+.4f}"
          f" ({'flipped inward winding' if vol < 0 else 'already outward'})")
    print(f"scale_factor={k:.6f}, target_height_m={TARGET_HEIGHT_M}")
    print(f"wrote {GLB_PATH} ({os.path.getsize(GLB_PATH) / 1024:.1f} KB)")
    print(f"wrote {USDZ_PATH} ({os.path.getsize(USDZ_PATH) / 1024:.1f} KB)")
    print(f"wrote {HOTSPOTS_PATH} ({len(hotspots)} hotspots)")
    for h in hotspots:
        print(f"  {h['id']:8s} pos={h['position']} n={h['normal']} "
              f"({len(h['sources'])} sources)")


if __name__ == "__main__":
    main()

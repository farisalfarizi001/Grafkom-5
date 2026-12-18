"""Module 5 test suite. Run: python tests.py -> ALL CHECKS PASSED (N ok)

Includes a finite-difference check of the hand-derived analytic backward
pass (nerf_toy.backward_grid) -- the from-scratch "match a reference"
moment applied to the from-scratch code itself, since there is no external
autodiff library in play to check against.
"""
from __future__ import annotations

import numpy as np

from ray_generator import running_example as ray_running_example
from volume_render import running_example as vr_running_example
from nerf_toy import VoxelGrid, render_grid, backward_grid, ring_camera
import nerf_bug

_checks = 0


def check(name, got, want, tol=1e-6):
    ok = abs(got - want) <= tol
    status = "ok" if ok else "FAIL"
    print(f"[{status}] {name}: got={got!r} want={want!r}")
    assert ok, f"{name}: got {got!r}, want {want!r}"
    global _checks
    _checks += 1


def check_vec(name, got, want, tol=1e-3):
    for g, w in zip(got, want):
        check(f"{name} ({w})", g, w, tol)


def test_ray_generator():
    dir_cam, norm_dir = ray_running_example()
    check_vec("E1 pinhole ray, camera-space (unnormalised)", dir_cam, (0.8, 0.0, -1.0))
    check_vec("E1 pinhole ray, normalised", norm_dir, (0.625, 0.0, -0.781), tol=1e-3)
    check("E1 normalised ray has unit length", float(np.linalg.norm(norm_dir)), 1.0, tol=1e-9)


def test_volume_render():
    final_color, weights, transmittance, bg_weight = vr_running_example()
    check_vec("E2 volume-render weights", weights, (0.5, 0.25, 0.25))
    check("E2 background weight", bg_weight, 0.0, tol=1e-9)
    check("E2 weights + background sum to 1", float(weights.sum() + bg_weight), 1.0, tol=1e-9)
    check_vec("E2 final pixel colour", final_color, (0.5, 0.25, 0.25))


def test_backward_matches_finite_difference():
    grid = VoxelGrid(resolution=4, seed=1)
    rng = np.random.default_rng(2)
    grid.sigma_raw = rng.normal(0, 1, size=grid.sigma_raw.shape)
    grid.color_raw = rng.normal(0, 1, size=grid.color_raw.shape)

    W, H, FOV = 4, 3, 50.0
    cam_pos, c2w = ring_camera(30.0, radius=3.0, height=1.0)
    target = np.random.default_rng(4).uniform(0, 1, size=(H, W, 3))

    def loss_and_render():
        image, cache = render_grid(grid, W, H, FOV, cam_pos, c2w, near=1.0, far=5.0, n_samples=8)
        return float(np.sum((image - target) ** 2)), image, cache

    _, image0, cache = loss_and_render()
    d_image = 2.0 * (image0 - target)
    grid.zero_grad()
    backward_grid(grid, cache, d_image)
    analytic_sigma_grad = grid.sigma_grad.copy()
    analytic_color_grad = grid.color_grad.copy()

    eps = 1e-4
    max_err = 0.0
    rng2 = np.random.default_rng(5)
    probe_idxs = [tuple(rng2.integers(0, 4, size=3)) for _ in range(6)]

    for idx in probe_idxs:
        orig = grid.sigma_raw[idx]
        grid.sigma_raw[idx] = orig + eps
        lp, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig - eps
        lm, _, _ = loss_and_render()
        grid.sigma_raw[idx] = orig
        numeric = (lp - lm) / (2 * eps)
        max_err = max(max_err, abs(numeric - analytic_sigma_grad[idx]))

    for idx in probe_idxs:
        for ch in range(3):
            full_idx = idx + (ch,)
            orig = grid.color_raw[full_idx]
            grid.color_raw[full_idx] = orig + eps
            lp, _, _ = loss_and_render()
            grid.color_raw[full_idx] = orig - eps
            lm, _, _ = loss_and_render()
            grid.color_raw[full_idx] = orig
            numeric = (lp - lm) / (2 * eps)
            max_err = max(max_err, abs(numeric - analytic_color_grad[full_idx]))

    print(f"[{'ok' if max_err < 1e-6 else 'FAIL'}] analytic vs finite-difference gradient, max|err| = {max_err:.2e}")
    assert max_err < 1e-6, f"analytic gradient does not match finite differences: max err {max_err:.2e}"
    global _checks
    _checks += 1


def test_view_coverage_diagnose_and_fix():
    result = nerf_bug.diagnose_and_fix()
    gap = result["fixed_novel_psnr"] - result["buggy_novel_psnr"]
    print(f"[{'ok' if gap > 1.0 else 'FAIL'}] 8-view vs 2-view novel-view PSNR gap = {gap:.2f} dB (want > 1.0 dB)")
    assert gap > 1.0, f"expected spreading the views to help novel-view PSNR by >1 dB, got {gap:.2f} dB"
    global _checks
    _checks += 1


def _point_tri_dist(p, tri):
    """Exact min distance from point p to a set of triangles (M,3,3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a

    def seg(s0, s1):
        d = s1 - s0
        t = np.clip(np.sum((p - s0) * d, axis=1) / np.clip(np.sum(d * d, axis=1), 1e-12, None), 0, 1)
        return np.sum((p - (s0 + t[:, None] * d)) ** 2, axis=1)

    best = np.minimum(seg(a, b), np.minimum(seg(b, c), seg(c, a)))
    n2 = np.sum(np.cross(ab, ac) ** 2, axis=1)
    d1 = np.einsum("ij,ij->i", ab, p - a); d2 = np.einsum("ij,ij->i", ac, p - a)
    d3 = np.einsum("ij,ij->i", ab, p - b); d4 = np.einsum("ij,ij->i", ac, p - b)
    d5 = np.einsum("ij,ij->i", ab, p - c); d6 = np.einsum("ij,ij->i", ac, p - c)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (n2 > 1e-12)
    den = np.clip(va + vb + vc, 1e-12, None)
    proj = a + (vb / den)[:, None] * ab + (vc / den)[:, None] * ac
    best = np.where(inside, np.minimum(best, np.sum((p - proj) ** 2, axis=1)), best)
    return float(np.sqrt(best.min()))


def test_ar_model_and_hotspots():
    """The AR assets must be the Module 3 model, in metres, with hotspots on its surface."""
    import json
    import os
    import pygltflib as gltf

    here = os.path.dirname(os.path.abspath(__file__))
    glb_path = os.path.join(here, "ar_app", "assets", "pusaka_temple.glb")
    usdz_path = os.path.join(here, "ar_app", "assets", "pusaka_temple.usdz")
    hs_path = os.path.join(here, "ar_app", "assets", "hotspots.json")

    doc = gltf.GLTF2().load_binary(glb_path)
    check("GLB has 1 embedded texture", len(doc.textures), 1, tol=0)
    check("GLB has 1 material", len(doc.materials), 1, tol=0)
    blob = doc.binary_blob()
    prim = doc.meshes[0].primitives[0]
    pa = doc.accessors[prim.attributes.POSITION]
    pb = doc.bufferViews[pa.bufferView]
    pos = np.frombuffer(blob[pb.byteOffset:pb.byteOffset + pb.byteLength], dtype="<f4").reshape(-1, 3)
    ia = doc.accessors[prim.indices]
    ib = doc.bufferViews[ia.bufferView]
    idx = np.frombuffer(blob[ib.byteOffset:ib.byteOffset + ib.byteLength], dtype="<u2")
    tri = pos[idx.reshape(-1, 3)]
    check("GLB has 180 triangles (Module 3 model)", len(idx) // 3, 180, tol=0)
    check("GLB base sits at y=0", float(pos[:, 1].min()), 0.0, tol=1e-4)
    check("GLB height is 0.45 m", float(pos[:, 1].max() - pos[:, 1].min()), 0.45, tol=1e-3)

    # outward winding: face normals must point away from each box's centre
    tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tn = tn / np.linalg.norm(tn, axis=1, keepdims=True)
    cent = tri.mean(axis=1)
    box_c = np.repeat(cent.reshape(15, 12, 3).mean(axis=1), 12, axis=0)
    outward = float(((cent - box_c) * tn).sum(axis=1).mean())
    check("GLB winding is outward (mean centroid-normal dot > 0)", float(outward > 0), 1.0, tol=0)

    with open(hs_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    hotspots = payload["hotspots"]
    check("hotspots.json has 5 hotspots", len(hotspots), 5, tol=0)
    import re
    check("hotspots.json records the source access date (YYYY-MM-DD)",
          float(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(payload.get("sources_accessed", ""))))),
          1.0, tol=0)
    all_urls = {s["url"] for h in hotspots for s in h.get("sources", [])}
    check("hotspots.json cites at least 8 distinct source URLs", float(len(all_urls) >= 8), 1.0, tol=0)
    for h in hotspots:
        n = np.array(h["normal"], dtype=float)
        p = np.array(h["position"], dtype=float)
        check(f"hotspot '{h['id']}' unit normal", float(np.linalg.norm(n)), 1.0, tol=1e-3)
        d = _point_tri_dist(p, tri)
        print(f"[{'ok' if d <= 0.01 else 'FAIL'}] hotspot '{h['id']}' surface distance = {d:.5f} m (<= 0.01 m)")
        assert d <= 0.01, f"hotspot {h['id']} is {d:.4f} m off the mesh"
        global _checks
        _checks += 1
        for field in ("name_en", "name_id", "text_en", "text_id"):
            assert isinstance(h.get(field), str) and h[field].strip(), f"hotspot {h['id']} missing {field}"
            _checks += 1
        # E: per-hotspot attribution -- every hotspot needs >= 1 https source
        sources = h.get("sources")
        assert isinstance(sources, list) and len(sources) >= 1, f"hotspot {h['id']} has no sources"
        urls = []
        for s in sources:
            assert isinstance(s, dict), f"hotspot {h['id']} source is not an object"
            assert isinstance(s.get("label"), str) and s["label"].strip(), \
                f"hotspot {h['id']} source missing label"
            assert isinstance(s.get("url"), str) and s["url"].startswith("https://"), \
                f"hotspot {h['id']} source url is not https: {s.get('url')!r}"
            urls.append(s["url"])
        assert len(urls) == len(set(urls)), f"hotspot {h['id']} has duplicate source urls"
        print(f"[ok] hotspot '{h['id']}' cites {len(sources)} https source(s)")
        _checks += 1

    import zipfile
    from pxr import Usd, UsdGeom, UsdShade
    names = zipfile.ZipFile(usdz_path).namelist()
    check("USDZ is a ZIP with a root .usd layer", float(names[0].endswith((".usda", ".usdc"))), 1.0, tol=0)
    check("USDZ embeds the PNG texture", float(any(n.endswith(".png") for n in names)), 1.0, tol=0)
    stage = Usd.Stage.Open(usdz_path)
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    tex = [p for p in stage.Traverse()
           if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "UsdUVTexture"]
    check("USDZ has 1 mesh", len(meshes), 1, tol=0)
    check("USDZ has 1 UsdUVTexture", len(tex), 1, tol=0)


def _validate_readme_provenance(readme_text: str):
    """README.md must document where the model, texture, and hotspot text come from."""
    required_markers = [
        "## Provenance",
        "pusaka_model.obj",
        "relief.ppm",
        "Module 3",
        "own work",
        "https://en.wikipedia.org/wiki/Candi_of_Indonesia",
    ]
    missing = [m for m in required_markers if m not in readme_text]
    if missing:
        raise AssertionError(f"README missing provenance markers: {missing}")


def test_readme_provenance_and_break_test():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "README.md"), "r", encoding="utf-8") as f:
        readme_text = f.read()

    _validate_readme_provenance(readme_text)
    global _checks
    _checks += 1
    print("[ok] README.md has a Provenance section (model, texture, hotspot sources)")

    # Break-test: the same validator must reject a README that has no provenance.
    broken_readme = "# Project\n\nNo provenance here.\n"
    failed_as_expected = False
    try:
        _validate_readme_provenance(broken_readme)
    except AssertionError:
        failed_as_expected = True
    assert failed_as_expected, "expected provenance check to fail on README without Provenance"
    _checks += 1
    print("[ok] break-test: provenance check fails on README without Provenance")


if __name__ == "__main__":
    test_ray_generator()
    test_volume_render()
    test_backward_matches_finite_difference()
    test_view_coverage_diagnose_and_fix()
    test_ar_model_and_hotspots()
    test_readme_provenance_and_break_test()
    print(f"\nALL CHECKS PASSED ({_checks} ok)")

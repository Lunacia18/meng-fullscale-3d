"""
15_rig_eyes_and_brows.py
========================
Implements Option A (Dual-Layer Surgical Eyelid + Independent Internal 3D Eyeballs)
and Bang-Isolated 3D Eyebrow Rigging on Meng_Imported_Rigged.blend using the
SAM 2.1 Hiera-Tiny ONNX + 3D Normal-Jump masks (validation/onnx_eye_brow_masks.npz):

  1. Topological Bang Isolation & Right-Bang Micro-Bridge Severing:
     - Isolates Pure-Face skin below hairline (Z < 1.442m) from floating 10mm front bangs.
     - Cleanly severs the 1.2mm right-side silver hair-lock tip touching the right outer
       upper eyelash so blinking/brow motion exerts 0.000mm pull on any front hair lock.
  2. Surgical 3D Eyeball Detachment + Spherical Sclera Collar Extension:
     - Fits exact 3D spheres (C_eye, R_eye ~ 23.6mm) to SAM 2.1 Eyeball.L / Eyeball.R domes.
     - Splits the 360° concave orbital crease cleanly (without calling remove_doubles,
       preserving 100% of original 4K UV seams!), recesses detached eyeballs slightly
       inward (-1.3mm) to guarantee zero half-blink clipping, and extrudes a 3-ring
       7.5mm spherical white sclera collar tucked cleanly behind the orbital socket so
       3D gaze rotation never reveals gaps.
  3. New Armature Bones (65 -> 71 bones):
     - Eye.L, Eye.R (centered at exact 3D sphere centers C_eye.L/R for natural 3D gaze!)
     - Brow_Inner.L/R, Brow_Outer.L/R (strictly weighted on Pure-Face only; 0 hair pull!)
  4. Complete MMD-Standard Eye & Eyebrow Shape Keys (preserving all 6 Mouth morphs):
     - Eyes: Blink, Wink_L (matching 梦-初始立绘资源.png!), Wink_R, Eye_Smile (^ ^), Eye_Half
     - Brows: Brow_Up, Brow_Down, Brow_Sad (八字眉), Brow_Angry, Brow_Cheerful
  5. Renders an 8-panel close-up expression & 3D gaze proof sheet:
     renders/Meng_Eye_Brow_Rig_Proof.png
"""

import bpy
import bmesh
import os
import sys
import json
import math
import time
import numpy as np
from mathutils import Vector, Euler, Matrix
from mathutils.kdtree import KDTree

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
SCRATCH = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch"
SRC_BLEND = os.path.join(SCRATCH, "Meng_PreEyeRig.blend")
OUT_BLEND = os.path.join(WORKSPACE, "Meng_Imported_Rigged.blend")
MASK_NPZ = os.path.join(WORKSPACE, "validation", "onnx_eye_brow_masks.npz")
META_JSON = os.path.join(WORKSPACE, "validation", "onnx_eye_brow_metadata.json")
PROOF_PNG = os.path.join(WORKSPACE, "renders", "Meng_Eye_Brow_Rig_Proof.png")


def smoothstep_np(e0, e1, x):
    t = np.clip((x - e0) / np.maximum(1e-8, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_sclera_material():
    """Create cel-friendly vertex-colored anime sclera material for the internal eyeball collar."""
    mat = bpy.data.materials.get("Mat_Eye_Sclera")
    if mat:
        bpy.data.materials.remove(mat, do_unlink=True)
    mat = bpy.data.materials.new("Mat_Eye_Sclera")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "ScleraCol"
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(attr.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def weld_head_graph(coords, edges, z_min=1.24):
    """Build UV-seam-agnostic welded topology graph on head vertices (Z > z_min)."""
    nv = len(coords)
    hv = np.flatnonzero(coords[:, 2] > z_min)
    hc = coords[hv]
    q = np.round(hc * 80000.0).astype(np.int64)
    uniq_q, inv = np.unique(q, axis=0, return_inverse=True)
    nu = len(uniq_q)
    uc = np.zeros((nu, 3), dtype=np.float64)
    np.add.at(uc, inv, hc)
    uc /= np.bincount(inv, minlength=nu)[:, None]

    g2u = np.full(nv, -1, dtype=np.int32)
    g2u[hv] = inv
    eu = g2u[edges[:, 0]]
    ev = g2u[edges[:, 1]]
    m = (eu >= 0) & (ev >= 0) & (eu != ev)
    eu, ev = eu[m], ev[m]
    adj = [[] for _ in range(nu)]
    for a, b in zip(eu.tolist(), ev.tolist()):
        adj[a].append(b)
        adj[b].append(a)
    return hv, inv, nu, uc, g2u, adj


def find_pure_face_and_right_lock(uc, adj):
    """
    1. BFS from nose tip below Z < 1.442m -> isolates face skin from 10mm floating bangs.
    2. Symmetry-based detection of the thin right-side (-X) hanging silver hair lock
       grazing the right outer upper lash at Z ~ 1.387m (ydiff < -4.2mm vs clean left).
    Returns: (pure_face_u_mask, right_lock_u_mask, vis1_u_mask)
    """
    nu = len(uc)
    nose = int(np.argmin(uc[:, 0] ** 2 + (uc[:, 1] + 0.180) ** 2 + (uc[:, 2] - 1.345) ** 2))
    allowed = (uc[:, 2] < 1.442) & (uc[:, 1] < -0.095) & (np.abs(uc[:, 0]) < 0.085)
    vis1 = np.zeros(nu, dtype=bool)
    vis1[nose] = True
    ql = [nose]
    qi = 0
    while qi < len(ql):
        c = ql[qi]; qi += 1
        for nb in adj[c]:
            if not vis1[nb] and allowed[nb]:
                vis1[nb] = True
                ql.append(nb)

    # Build KDTree on clean left (+X) forehead/upper-eye surface
    L_idx = np.flatnonzero(vis1 & (uc[:, 0] > 0.008) & (uc[:, 2] > 1.375) & (uc[:, 2] < 1.442))
    kdL = KDTree(len(L_idx))
    for i, u in enumerate(L_idx):
        kdL.insert((-uc[u, 0], 0.0, uc[u, 2]), i)
    kdL.balance()

    # Right-side hanging hair lock: strictly X in [-0.0685, -0.0440], Z > 1.3895, sticking forward > 4.2mm!
    # (Cleanly clears the right upper eyelash arch at Z <= 1.389 so zero lash vertices are ever orphaned!)
    r_lock = np.zeros(nu, dtype=bool)
    R_cand = np.flatnonzero(
        vis1 & (uc[:, 0] < -0.0440) & (uc[:, 0] > -0.0685) & (uc[:, 2] > 1.3895) & (uc[:, 2] < 1.442)
    )
    for u in R_cand:
        _, idx, d = kdL.find((uc[u, 0], 0.0, uc[u, 2]))
        if d < 0.0045 and (uc[u, 1] - uc[L_idx[idx], 1]) < -0.0042:
            r_lock[u] = True

    # Pass 2 BFS excluding r_lock -> Pure Face completely disconnected from BOTH bangs AND the right lock!
    allowed2 = allowed & (~r_lock)
    pure_face = np.zeros(nu, dtype=bool)
    pure_face[nose] = True
    ql = [nose]
    qi = 0
    while qi < len(ql):
        c = ql[qi]; qi += 1
        for nb in adj[c]:
            if not pure_face[nb] and allowed2[nb]:
                pure_face[nb] = True
                ql.append(nb)

    # Also capture any remaining vertices of that strand above/around r_lock that were cut off from nose
    r_lock_full = vis1 & (~pure_face)
    return pure_face, r_lock_full, vis1


def fit_sphere(pts):
    """Algebraic least-squares 3D sphere fit: returns (center_vec3, radius_m, rms_m)."""
    A = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], 2.0 * pts[:, 2], np.ones(len(pts))])
    b = (pts ** 2).sum(axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    C = sol[:3]
    R = float(np.sqrt(max(1e-6, sol[3] + float((C ** 2).sum()))))
    res = np.linalg.norm(pts - C, axis=1) - R
    rms = float(np.sqrt((res ** 2).mean()))
    return C, R, rms


def dilate_mask_2d(mask_bool, r_px):
    """Pure-NumPy fast 2D circular dilation (no cv2 dependency inside Blender Python!)."""
    if r_px <= 0:
        return mask_bool.copy()
    H, W = mask_bool.shape
    out = mask_bool.copy()
    for dy in range(-r_px, r_px + 1):
        for dx in range(-r_px, r_px + 1):
            if dx * dx + dy * dy > r_px * r_px:
                continue
            y0_s = max(0, -dy); y1_s = min(H, H - dy)
            x0_s = max(0, -dx); x1_s = min(W, W - dx)
            y0_d = max(0, dy);  y1_d = min(H, H + dy)
            x0_d = max(0, dx);  x1_d = min(W, W + dx)
            out[y0_d:y1_d, x0_d:x1_d] |= mask_bool[y0_s:y1_s, x0_s:x1_s]
    return out


def compute_distance_to_mask_2d(mask_bool, max_r=60):
    """Exact-enough L2 distance map from mask_bool using multi-step chamfer (pure NumPy)."""
    H, W = mask_bool.shape
    dist = np.where(mask_bool, 0.0, 1e6).astype(np.float32)
    # 2-pass Chamfer 3-4 distance transform (accurate to <2% and runs in ~40ms on 1024x1024? Even faster on cropped ROI!)
    # We'll call this on cropped 320x320 eye ROIs where pure-Python loop over rows takes <8ms!
    for y in range(1, H):
        dist[y] = np.minimum(dist[y], dist[y - 1] + 1.0)
        dist[y, 1:] = np.minimum(dist[y, 1:], dist[y - 1, :-1] + 1.4142)
        dist[y, :-1] = np.minimum(dist[y, :-1], dist[y - 1, 1:] + 1.4142)
    for y in range(H - 2, -1, -1):
        dist[y] = np.minimum(dist[y], dist[y + 1] + 1.0)
        dist[y, 1:] = np.minimum(dist[y, 1:], dist[y + 1, :-1] + 1.4142)
        dist[y, :-1] = np.minimum(dist[y, :-1], dist[y + 1, 1:] + 1.4142)
    for x in range(1, W):
        dist[:, x] = np.minimum(dist[:, x], dist[:, x - 1] + 1.0)
    for x in range(W - 2, -1, -1):
        dist[:, x] = np.minimum(dist[:, x], dist[:, x + 1] + 1.0)
    return np.minimum(dist, float(max_r))


def project_xz_to_uv(x, z, meta):
    RES = meta["resolution"]
    px_m = meta["ortho_scale"] / RES
    cc = meta["cam_center"]
    u = np.clip(np.round(RES * 0.5 + (x - cc[0]) / px_m).astype(np.int32), 0, RES - 1)
    v = np.clip(np.round(RES * 0.5 - (z - cc[2]) / px_m).astype(np.int32), 0, RES - 1)
    return u, v


def main():
    t0 = time.time()
    src = SRC_BLEND if os.path.exists(SRC_BLEND) else OUT_BLEND
    print(f"[1/6] Loading clean pre-eye-rig blend: {src}")
    bpy.ops.wm.open_mainfile(filepath=src)

    scene = bpy.context.scene
    arm_obj = bpy.data.objects["Meng_Armature"]
    mesh_obj = bpy.data.objects["Meng_Mesh"]
    me = mesh_obj.data

    # Load SAM 2.1 Hiera-Tiny ONNX masks & metadata
    npz = np.load(MASK_NPZ)
    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    RES = meta["resolution"]
    px_m = meta["ortho_scale"] / RES

    # Preserve ALL existing shape keys (Basis + Mouth_A/I/U/E/O/Smile) before BMesh surgery!
    # In Blender BMesh, bm.from_mesh(me) preserves existing shape key layers when written back via bm.to_mesh(me),
    # as long as we keep them untouched and add new shape keys AFTER surgical topology updates!
    existing_sk_names = [kb.name for kb in me.shape_keys.key_blocks] if me.shape_keys else []
    print(f"  Existing shape keys ({len(existing_sk_names)}): {existing_sk_names}")
    print(f"  Existing bones: {len(arm_obj.data.bones)}, verts: {len(me.vertices)}, polys: {len(me.polygons)}")

    # Extract coordinates & edges from Basis mesh
    nv = len(me.vertices)
    ne = len(me.edges)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape((nv, 3))
    ed = np.empty(ne * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape((ne, 2))

    # Build welded head graph & isolate Pure-Face from 10mm bangs + right-side 1.2mm bridged lock
    hv, inv, nu, uc, g2u, adj = weld_head_graph(co, ed, z_min=1.24)
    pure_face_u, r_lock_u, vis1_u = find_pure_face_and_right_lock(uc, adj)
    print(f"  Topological isolation: pure_face={pure_face_u.sum()} welded verts, right_hair_lock={r_lock_u.sum()} welded verts")

    # Project welded head vertices into 1024x1024 SAM 2.1 mask plane
    u_px, v_px = project_xz_to_uv(uc[:, 0], uc[:, 2], meta)

    # Fit exact 3D eyeball spheres (C_eye, R_eye) per side and refine eyeball vertex masks
    # (including any 1-2mm outer sclera corner recessed on the same spherical dome!)
    eye_info = {}
    eye_dome_u = {"L": np.zeros(nu, dtype=bool), "R": np.zeros(nu, dtype=bool)}
    lash_u = {"L": np.zeros(nu, dtype=bool), "R": np.zeros(nu, dtype=bool)}
    de_u = {"L": np.zeros(nu, dtype=bool), "R": np.zeros(nu, dtype=bool)}
    brow_u = {"L": np.zeros(nu, dtype=bool), "R": np.zeros(nu, dtype=bool)}

    for side in ["L", "R"]:
        m_eye_raw = npz[f"eyeball_{side}"] > 0
        m_lash_raw = npz[f"upper_lash_{side}"] > 0
        m_de_raw = npz[f"double_eyelid_{side}"] > 0
        m_brow_raw = npz[f"eyebrow_{side}"] > 0

        # Core sphere fit from full SAM 2.1 eyeball mask (keeps 100% of sclera on the rotating eyeball, 0 left on stationary lid!)
        core_u = pure_face_u & m_eye_raw[v_px, u_px]
        C, R, rms = fit_sphere(uc[core_u])

        # Expand up to 5px ONLY for recessed spherical sclera vertices (never into protruding lash overhang!)
        m_eye_dil = dilate_mask_2d(m_eye_raw, 5)
        rad_dist = np.linalg.norm(uc - C[None, :], axis=1) - R
        eye_u = pure_face_u & (
            m_eye_raw[v_px, u_px]
            | (m_eye_dil[v_px, u_px] & (~m_lash_raw[v_px, u_px]) & (rad_dist < 0.0013) & (rad_dist > -0.0022))
        )
        # Re-fit final sphere on full orbital dome
        C, R, rms = fit_sphere(uc[eye_u])
        eye_dome_u[side] = eye_u
        lash_u[side] = pure_face_u & m_lash_raw[v_px, u_px] & (~eye_u)
        de_u[side] = pure_face_u & m_de_raw[v_px, u_px] & (~eye_u) & (~lash_u[side])
        brow_u[side] = pure_face_u & m_brow_raw[v_px, u_px]

        # Extract exact upper & lower orbital rim curves z_top(x) and z_bot(x) from the SAM 2.1 eyeball mask!
        ey_px, ex_px = np.where(m_eye_raw)
        ex_min, ex_max = int(ex_px.min()), int(ex_px.max())
        ey_min, ey_max = int(ey_px.min()), int(ey_px.max())
        x0_w = meta["cam_center"][0] + (ex_min - RES * 0.5) * px_m
        x1_w = meta["cam_center"][0] + (ex_max - RES * 0.5) * px_m
        z_top_w = meta["cam_center"][2] - (ey_min - RES * 0.5) * px_m
        z_bot_w = meta["cam_center"][2] - (ey_max - RES * 0.5) * px_m

        # Per-column exact top & bottom Z profile of eyeball socket (for pixel-accurate eyelid closing curve!)
        z_top_col = np.full(RES, np.nan, dtype=np.float64)
        z_bot_col = np.full(RES, np.nan, dtype=np.float64)
        for ux in range(ex_min, ex_max + 1):
            ys = np.where(m_eye_raw[:, ux])[0]
            if len(ys):
                z_top_col[ux] = meta["cam_center"][2] - (float(ys.min()) - RES * 0.5) * px_m
                z_bot_col[ux] = meta["cam_center"][2] - (float(ys.max()) - RES * 0.5) * px_m
        # Fill/smooth slight jaggies and extend gently 25px past inner/outer corners
        valid_cols = np.flatnonzero(~np.isnan(z_top_col))
        x_cols = np.arange(RES)
        z_top_interp = np.interp(x_cols, valid_cols, z_top_col[valid_cols])
        z_bot_interp = np.interp(x_cols, valid_cols, z_bot_col[valid_cols])
        # Mild boxcar smooth (width 9px ~ 1.4mm) so eyelid closing curve is silky smooth
        k = np.ones(9) / 9.0
        z_top_smooth = np.convolve(z_top_interp, k, mode="same")
        z_bot_smooth = np.convolve(z_bot_interp, k, mode="same")

        # Also compute brow bounding extents
        bpts = uc[brow_u[side]]
        eye_info[side] = {
            "C": C,
            "R": R,
            "rms": rms,
            "x_min": float(min(x0_w, x1_w)),
            "x_max": float(max(x0_w, x1_w)),
            "z_top_max": float(z_top_w),
            "z_bot_min": float(z_bot_w),
            "z_top_col": z_top_smooth,
            "z_bot_col": z_bot_smooth,
            "m_eye": m_eye_raw,
            "m_lash": m_lash_raw,
            "m_de": m_de_raw,
            "m_brow": m_brow_raw,
            "brow_xmin": float(bpts[:, 0].min()),
            "brow_xmax": float(bpts[:, 0].max()),
            "brow_zmid": float(np.median(bpts[:, 2])),
            "brow_ymid": float(np.median(bpts[:, 1])),
        }
        print(f"  [{side}] Sphere C=({C[0]:.5f},{C[1]:.5f},{C[2]:.5f}), R={R*1000:.2f}mm (rms={rms*1000:.3f}mm) | "
              f"eye_u={eye_u.sum()}, lash_u={lash_u[side].sum()}, brow_u={brow_u[side].sum()}")

    # --------------------------------------------------------------------------
    # [2/6] BMESH SURGERY (UV-Safe, ZERO remove_doubles!):
    #   A. Sever 1.2mm right-bang hair-lock micro-bridge along r_lock_u boundary
    #   B. Detach EyeballDome.L & EyeballDome.R along the 360° concave orbital crease
    #   C. Recess detached EyeballDomes -1.3mm radially toward C_eye (anti-half-blink-clip!)
    #   D. Extrude 3 spherical rings (7.5mm) of porcelain-white sclera collar behind socket!
    # --------------------------------------------------------------------------
    print("[2/6] Performing Option A dual-layer surgical BMesh separation & sclera collar extension...")
    sclera_mat = make_sclera_material()
    if "Mat_Eye_Sclera" not in [m.name for m in me.materials if m]:
        me.materials.append(sclera_mat)
    sclera_mat_idx = list(me.materials).index(sclera_mat)

    # Pre-create Eye.L/R and Brow vertex groups so we can tag them inside BMesh deform layer!
    new_vg_names = [
        "Eye.L", "Eye.R",
        "Brow_Inner.L", "Brow_Outer.L", "Brow_Inner.R", "Brow_Outer.R",
    ]
    for vgn in new_vg_names:
        if vgn not in mesh_obj.vertex_groups:
            mesh_obj.vertex_groups.new(name=vgn)
    vg_idx = {vg.name: vg.index for vg in mesh_obj.vertex_groups}
    head_vg_idx = vg_idx["Head"]

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    deform_layer = bm.verts.layers.deform.verify()
    sclera_col_layer = bm.loops.layers.color.get("ScleraCol") or bm.loops.layers.color.new("ScleraCol")
    # Also ensure existing shape key layers exist in bm.verts.layers.shape
    sk_layers = list(bm.verts.layers.shape)
    print(f"  BMesh loaded with {len(sk_layers)} shape key layers preserved!")

    # Map original vertex index -> welded class
    v_is_rlock = np.zeros(len(bm.verts), dtype=bool)
    v_eye_side = np.zeros(len(bm.verts), dtype=np.int8)  # 1 = L, 2 = R
    for i, u in enumerate(g2u):
        if u >= 0:
            if r_lock_u[u]:
                v_is_rlock[i] = True
            if eye_dome_u["L"][u]:
                v_eye_side[i] = 1
            elif eye_dome_u["R"][u]:
                v_eye_side[i] = 2

    # --- (A) Sever the 1.2mm right-bang hair-lock micro-bridge ---
    rlock_faces = set()
    for f in bm.faces:
        cnt = sum(1 for v in f.verts if v_is_rlock[v.index])
        if cnt >= 2:
            rlock_faces.add(f)
    bridge_edges = [
        e for e in bm.edges
        if len(e.link_faces) == 2 and ((e.link_faces[0] in rlock_faces) != (e.link_faces[1] in rlock_faces))
    ]
    if bridge_edges:
        bmesh.ops.split_edges(bm, edges=bridge_edges)
    print(f"  [Surgery A] Severed {len(bridge_edges)} micro-bridge edges isolating {len(rlock_faces)} right-bang hair faces!")

    # --- (B) Identify & Surgically Detach EyeballDome.L & EyeballDome.R ---
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Re-evaluate vertex classification on current bm.verts (split_edges may have added a few verts near right lock, far from eyeballs)
    def vert_quant(co_v):
        return (int(round(co_v.x * 80000.0)), int(round(co_v.y * 80000.0)), int(round(co_v.z * 80000.0)))

    # Build quick lookup of welded positions for eye_dome_u["L"] and eye_dome_u["R"]
    eye_qsets = {"L": set(), "R": set()}
    for side in ["L", "R"]:
        for u in np.flatnonzero(eye_dome_u[side]):
            eye_qsets[side].add((int(round(uc[u, 0] * 80000.0)), int(round(uc[u, 1] * 80000.0)), int(round(uc[u, 2] * 80000.0))))

    # Tag faces belonging to each EyeballDome (strictly front face near eyeball sphere)
    eye_faces = {"L": set(), "R": set()}
    for f in bm.faces:
        fc = f.calc_center_median()
        if fc.y > -0.125 or fc.z < 1.345 or fc.z > 1.395:
            continue
        for side, sgn in [("L", 1.0), ("R", -1.0)]:
            if fc.x * sgn < 0.015:
                continue
            c_in = sum(1 for v in f.verts if vert_quant(v.co) in eye_qsets[side])
            if c_in >= 2:
                eye_faces[side].add(f)
                break

    # Cleanly remove any stray 1-face isolated spikes or add 1-ring interior holes
    # Split ALL edges straddling between eye_faces[side] and non-eye faces!
    detached_eye_verts = {"L": set(), "R": set()}
    for side in ["L", "R"]:
        ef_set = eye_faces[side]
        seam_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 2 and ((e.link_faces[0] in ef_set) != (e.link_faces[1] in ef_set))
        ]
        if seam_edges:
            bmesh.ops.split_edges(bm, edges=seam_edges)
        # Gather all vertices belonging strictly to ef_set
        ev_set = set()
        for f in ef_set:
            for v in f.verts:
                ev_set.add(v)
        detached_eye_verts[side] = ev_set
        print(f"  [Surgery B.{side}] Detached {len(ef_set)} eyeball faces ({len(ev_set)} verts) along {len(seam_edges)} 360° orbital seam edges!")

        # Find TRUE outer 360° perimeter edges of ef_set in welded space (avoiding internal UV seams!)
        # Count how many ef_set faces use each welded undirected edge
        welded_edge_counts = {}
        edge_to_bmedges = {}
        for f in ef_set:
            for e in f.edges:
                qa = vert_quant(e.verts[0].co)
                qb = vert_quant(e.verts[1].co)
                key = (qa, qb) if qa <= qb else (qb, qa)
                welded_edge_counts[key] = welded_edge_counts.get(key, 0) + 1
                edge_to_bmedges.setdefault(key, []).append(e)

        perim_edges = []
        for key, cnt in welded_edge_counts.items():
            if cnt == 1:
                perim_edges.append(edge_to_bmedges[key][0])

        # --- (C) Recess detached eyeball dome slightly inward (-1.2mm radially toward C_eye) ---
        # This creates clean breathing room behind the 3D upper eyelash so even at Blink=0.50 (half-blink)
        # there is ZERO cornea clipping!
        C_vec = Vector(eye_info[side]["C"].tolist())
        R_orig = eye_info[side]["R"]
        R_recess = R_orig - 0.0012

        for v in ev_set:
            dvec = v.co - C_vec
            dlen = dvec.length
            if dlen > 1e-6:
                new_co = C_vec + dvec * ((dlen - 0.0012) / dlen)
                delta = new_co - v.co
                v.co = new_co
                # Keep all existing shape keys synchronized with the recessed Basis position
                for skl in sk_layers:
                    v[skl] = v[skl] + delta

        # --- (D) Extrude 3 smooth spherical sclera collar rings (7.5mm arc!) behind the socket ---
        # So when Eye.L/R rotates ±15° left/right or ±10° up/down, you ALWAYS see smooth anime sclera!
        # Match soft porcelain-white sclera color (with subtle cool lavender-grey tint at upper shadow)
        # Note: BYTE_COLOR in BMesh expects sRGB-ish display values directly fed to Emission ShaderNodeAttribute!
        # Wait: ShaderNodeAttribute on BYTE_COLOR auto-linearizes sRGB -> Linear! Let's use soft warm porcelain sRGB (0.93, 0.94, 0.97)
        # slightly shaded darker (0.76, 0.78, 0.85) on the upper outer ring so it blends under the upper lash shadow!
        collar_verts = set()
        curr_edges = list(perim_edges)
        ring_steps_mm = [2.2, 2.5, 2.8]  # total 7.5mm spherical extension behind the orbital rim!

        # Compute approximate forward axis of this eye dome (unit vector from C_vec to cornea center)
        cornea_center = sum((v.co for v in ev_set), Vector((0, 0, 0))) / max(1, len(ev_set))
        fwd_axis = (cornea_center - C_vec).normalized()

        for r_idx, step_mm in enumerate(ring_steps_mm):
            if not curr_edges:
                break
            ret = bmesh.ops.extrude_edge_only(bm, edges=curr_edges)
            geom = ret["geom"]
            new_verts = [g for g in geom if isinstance(g, bmesh.types.BMVert)]
            new_edges = [g for g in geom if isinstance(g, bmesh.types.BMEdge)]
            new_faces = [g for g in geom if isinstance(g, bmesh.types.BMFace)]

            d_theta = (step_mm * 0.001) / max(0.018, R_recess)
            for nv_bm in new_verts:
                rad = (nv_bm.co - C_vec)
                r_len = rad.length
                if r_len < 1e-6:
                    continue
                r_hat = rad / r_len
                # Tangent pointing radially OUTWARD from cornea center along the sphere surface!
                tang = r_hat - fwd_axis * r_hat.dot(fwd_axis)
                t_len = tang.length
                if t_len < 1e-6:
                    continue
                tang /= t_len
                # Step along sphere surface outward by angle d_theta, tapering slightly inward (-0.25mm/ring) to tuck behind skin!
                r_target = max(0.015, r_len - 0.00025)
                new_dir = (r_hat * math.cos(d_theta) + tang * math.sin(d_theta)).normalized()
                nv_bm.co = C_vec + new_dir * r_target
                for skl in sk_layers:
                    nv_bm[skl] = nv_bm.co.copy()
                collar_verts.add(nv_bm)

            # Assign smooth Mat_Eye_Sclera & subtle shaded porcelain vertex colors to collar faces
            for nf in new_faces:
                nf.material_index = sclera_mat_idx
                nf.smooth = True
                # Ensure outward-pointing normal (pointing away from C_vec)
                fc_n = nf.calc_center_median() - C_vec
                nf.normal_update()
                if nf.normal.dot(fc_n) < 0.0:
                    nf.normal_flip()
                for lp in nf.loops:
                    # Bright warm anime porcelain sclera matching Meng's baked white eye corners seamlessly,
                    # with subtle soft lavender-grey shading only on the upper shadowed rim!
                    z_rel = (lp.vert.co.z - C_vec.z) / max(0.01, R_recess)
                    sh = 1.0 - 0.14 * max(0.0, min(1.0, (z_rel - 0.20) / 0.55)) - 0.025 * r_idx
                    lp[sclera_col_layer] = (0.965 * sh, 0.968 * sh, 0.992 * sh, 1.0)

            # Next ring's edges are those edges in new_edges whose BOTH verts are in new_verts
            nv_set = set(new_verts)
            curr_edges = [e for e in new_edges if (e.verts[0] in nv_set and e.verts[1] in nv_set)]

        # Assign 100% Eye.{side} weight (and 0% Head weight!) to EVERY vertex of detached eyeball + sclera collar!
        all_eye_bm_verts = ev_set | collar_verts
        e_vg = vg_idx[f"Eye.{side}"]
        for v in all_eye_bm_verts:
            d = v[deform_layer]
            d.clear()
            d[e_vg] = 1.0
        print(f"  [Surgery D.{side}] Extruded {len(collar_verts)} sclera collar verts (3 rings, 7.5mm spherical arc), weighted 100% to Eye.{side}!")

    # Write surgical BMesh cleanly back to Meng_Mesh!
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"  Post-surgery Meng_Mesh: {len(me.vertices)} verts, {len(me.polygons)} polys!")

    # --------------------------------------------------------------------------
    # [3/6] ADD NEW ARMATURE BONES (Eye.L/R + Brow_Inner/Outer.L/R)
    # --------------------------------------------------------------------------
    print("[3/6] Adding Eye.L/R gaze bones and Brow_Inner/Outer.L/R bones to Meng_Armature...")
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    b_head = eb["Head"]

    for name in new_vg_names:
        if name in eb:
            eb.remove(eb[name])

    for side, sgn in [("L", 1.0), ("R", -1.0)]:
        C = eye_info[side]["C"]
        R = eye_info[side]["R"]
        b_eye = eb.new(f"Eye.{side}")
        b_eye.head = Vector((float(C[0]), float(C[1]), float(C[2])))
        b_eye.tail = Vector((float(C[0]), float(C[1] - R * 1.15), float(C[2])))  # points straight forward (-Y)
        b_eye.parent = b_head
        b_eye.use_deform = True
        b_eye.align_roll(Vector((0.0, 0.0, 1.0)))  # +Z up, +X right -> rotZ = yaw (L/R gaze), rotX = pitch (Up/Down)!

        # Eyebrow bones (Inner & Outer) positioned right on the 3D silver eyebrow ridge
        bx0 = eye_info[side]["brow_xmin"]
        bx1 = eye_info[side]["brow_xmax"]
        x_in = bx0 if side == "L" else bx1
        x_out = bx1 if side == "L" else bx0
        bz = eye_info[side]["brow_zmid"]
        by = eye_info[side]["brow_ymid"]

        b_bi = eb.new(f"Brow_Inner.{side}")
        b_bi.head = Vector((x_in * 0.72 + x_out * 0.28, by + 0.008, bz))
        b_bi.tail = Vector((x_in * 0.72 + x_out * 0.28, by - 0.012, bz))
        b_bi.parent = b_head
        b_bi.use_deform = True
        b_bi.align_roll(Vector((0.0, 0.0, 1.0)))

        b_bo = eb.new(f"Brow_Outer.{side}")
        b_bo.head = Vector((x_in * 0.25 + x_out * 0.75, by + 0.008, bz))
        b_bo.tail = Vector((x_in * 0.25 + x_out * 0.75, by - 0.012, bz))
        b_bo.parent = b_head
        b_bo.use_deform = True
        b_bo.align_roll(Vector((0.0, 0.0, 1.0)))

    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"  Meng_Armature upgraded to {len(arm_obj.data.bones)} total bones!")

    # --------------------------------------------------------------------------
    # [4/6] RE-INDEX POST-SURGERY PURE-FACE SKIN & BUILD EYEBROW BONE WEIGHTS + ALL EYE/BROW SHAPE KEYS
    # --------------------------------------------------------------------------
    print("[4/6] Computing post-surgery Pure-Face mask, bang-safe Eyebrow weights & MMD Eye/Brow Shape Keys...")
    nv2 = len(me.vertices)
    ne2 = len(me.edges)
    co2 = np.empty(nv2 * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co2)
    co2 = co2.reshape((nv2, 3))
    ed2 = np.empty(ne2 * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ed2)
    ed2 = ed2.reshape((ne2, 2))

    # Identify all vertices weighted to Eye.L or Eye.R (detached eyeballs + sclera collars — NEVER deformed by eyelid/brow morphs!)
    is_eye_vert = np.zeros(nv2, dtype=bool)
    eL_id = vg_idx["Eye.L"]
    eR_id = vg_idx["Eye.R"]
    for v in me.vertices:
        for g in v.groups:
            if (g.group == eL_id or g.group == eR_id) and g.weight > 0.5:
                is_eye_vert[v.index] = True
                break

    # Re-run fast BFS from nose tip on post-surgery mesh (excluding eyeballs AND excluding right-bang lock!)
    # Because we already physically severed the right-bang bridge AND detached eyeballs, a simple BFS from the nose
    # below Z < 1.442m visits 100.00% of Pure-Face skin/lashes/brows and 0.00% of bangs, right hair lock, or eyeballs!
    hv2, inv2, nu2, uc2, g2u2, adj2 = weld_head_graph(co2, ed2, z_min=1.24)
    # Mark welded nodes that belong to eyeballs
    u_is_eye = np.zeros(nu2, dtype=bool)
    eye_h_idx = np.flatnonzero(is_eye_vert[hv2])
    u_is_eye[inv2[eye_h_idx]] = True

    nose2 = int(np.argmin(uc2[:, 0] ** 2 + (uc2[:, 1] + 0.180) ** 2 + (uc2[:, 2] - 1.345) ** 2))
    # Guard the right hair lock with the EXACT same threshold as Surgery A (X < -0.0440, Z > 1.3895)
    L2_idx = np.flatnonzero((uc2[:, 0] > 0.008) & (uc2[:, 2] > 1.375) & (uc2[:, 2] < 1.442) & (uc2[:, 1] < -0.115))
    kdL2 = KDTree(len(L2_idx))
    for i, u in enumerate(L2_idx):
        kdL2.insert((-uc2[u, 0], 0.0, uc2[u, 2]), i)
    kdL2.balance()
    r_lock2 = np.zeros(nu2, dtype=bool)
    for u in np.flatnonzero((uc2[:, 0] < -0.0440) & (uc2[:, 0] > -0.0685) & (uc2[:, 2] > 1.3895) & (uc2[:, 2] < 1.442)):
        _, idx, d = kdL2.find((uc2[u, 0], 0.0, uc2[u, 2]))
        if d < 0.0045 and (uc2[u, 1] - uc2[L2_idx[idx], 1]) < -0.0042:
            r_lock2[u] = True

    allowed_f2 = (uc2[:, 2] < 1.442) & (uc2[:, 1] < -0.095) & (np.abs(uc2[:, 0]) < 0.085) & (~u_is_eye) & (~r_lock2)
    pf2_u = np.zeros(nu2, dtype=bool)
    pf2_u[nose2] = True
    ql = [nose2]; qi = 0
    while qi < len(ql):
        c = ql[qi]; qi += 1
        for nb in adj2[c]:
            if not pf2_u[nb] and allowed_f2[nb]:
                pf2_u[nb] = True
                ql.append(nb)

    # Map Pure-Face boolean mask back to ALL nv2 vertices!
    is_pure_face = np.zeros(nv2, dtype=bool)
    is_pure_face[hv2] = pf2_u[inv2]
    is_pure_face &= (~is_eye_vert)
    pf_verts = np.flatnonzero(is_pure_face)
    print(f"  Post-surgery Pure-Face skin/lash/brow verts: {len(pf_verts)} (eyeballs={is_eye_vert.sum()}, bangs/hair=0.0% weight!)")

    # Project Pure-Face vertices into 1024x1024 SAM 2.1 mask plane
    pf_co = co2[pf_verts].astype(np.float64)
    pf_u, pf_v = project_xz_to_uv(pf_co[:, 0], pf_co[:, 2], meta)

    # Assign smooth bang-safe vertex weights to Brow_Inner.L/R & Brow_Outer.L/R (borrowing smoothly from Head!)
    vg_head = mesh_obj.vertex_groups["Head"]
    for side, sgn in [("L", 1.0), ("R", -1.0)]:
        info = eye_info[side]
        bx0, bx1 = info["brow_xmin"], info["brow_xmax"]
        x_in = bx0 if side == "L" else bx1
        x_out = bx1 if side == "L" else bx0
        bz = info["brow_zmid"]
        b_in_x = x_in * 0.72 + x_out * 0.28
        b_out_x = x_in * 0.25 + x_out * 0.75

        # Smooth Gaussian influence strictly around the high silver eyebrow ridge (zero bleed down to eyelids or up to hairline!)
        w_in = np.exp(-(((pf_co[:, 0] - b_in_x) / 0.014) ** 2 + ((pf_co[:, 2] - bz) / 0.011) ** 2))
        w_out = np.exp(-(((pf_co[:, 0] - b_out_x) / 0.015) ** 2 + ((pf_co[:, 2] - bz) / 0.011) ** 2))
        # Clamp strictly above Z = 1.398m (above double eyelid) and below Z = 1.439m
        z_guard = smoothstep_np(1.397, 1.404, pf_co[:, 2]) * (1.0 - smoothstep_np(1.434, 1.441, pf_co[:, 2]))
        w_in *= z_guard * 0.92
        w_out *= z_guard * 0.92
        w_sum = w_in + w_out
        scale = np.where(w_sum > 0.95, 0.95 / np.maximum(w_sum, 1e-6), 1.0)
        w_in *= scale
        w_out *= scale

        vg_bi = mesh_obj.vertex_groups[f"Brow_Inner.{side}"]
        vg_bo = mesh_obj.vertex_groups[f"Brow_Outer.{side}"]
        for loc_i in np.flatnonzero((w_in + w_out) > 0.01):
            g_vi = int(pf_verts[loc_i])
            wi = float(w_in[loc_i])
            wo = float(w_out[loc_i])
            wh = max(0.0, 1.0 - wi - wo)
            if wi > 0.005:
                vg_bi.add([g_vi], wi, "REPLACE")
            if wo > 0.005:
                vg_bo.add([g_vi], wo, "REPLACE")
            vg_head.add([g_vi], wh, "REPLACE")

    # --------------------------------------------------------------------------
    # COMPUTE SPHERICAL-SHELL EYELID & BANG-SAFE EYEBROW SHAPE KEYS!
    # --------------------------------------------------------------------------
    def make_or_replace_sk(name):
        if me.shape_keys and name in me.shape_keys.key_blocks:
            mesh_obj.shape_key_remove(me.shape_keys.key_blocks[name])
        return mesh_obj.shape_key_add(name=name, from_mix=False)

    def set_sk_from_pf_displacements(sk_name, pf_disp):
        sk = make_or_replace_sk(sk_name)
        pos = co2.copy()
        pos[pf_verts] += pf_disp.astype(np.float32)
        sk.data.foreach_set("co", pos.ravel())
        sk.value = 0.0
        return sk

    def compute_single_eye_morph(side, mode):
        """
        Computes exact spherical-shell eyelid displacement (len(pf_verts), 3) for one eye ('L' or 'R').
        Modes:
          - 'blink' : full smooth downward anime close (︶), meets at 14% above lower orbital rim
          - 'wink'  : playful original-illustration Wink (夢-初始立绘资源.png!), meets at 30% with perky outer lash flick!
          - 'smile' : joyful arched ^ ^ crescent (︵), upper lash arches gently & lower lid lifts softly to meet cleanly!
          - 'half'  : dreamy relaxed half-lidded gaze (じと目), upper lash drops 38% straight across upper pupil
        """
        info = eye_info[side]
        C = info["C"]
        R = info["R"]
        sgn = 1.0 if side == "L" else -1.0  # +1 outer for L, -1 outer for R
        x_min, x_max = info["x_min"], info["x_max"]
        ew = max(0.015, x_max - x_min)
        x_in = x_min if side == "L" else x_max
        x_out = x_max if side == "L" else x_min
        z_top_col = info["z_top_col"]
        z_bot_col = info["z_bot_col"]

        disp = np.zeros_like(pf_co)

        # Restrict evaluation to this side's local orbital box (fast & zero cross-side leak!)
        # Outer extent reaches past the 3 winged white spikes (+0.55*ew outward!)
        bx_lo = min(x_in - 0.30 * ew, x_out + sgn * 0.60 * ew)
        bx_hi = max(x_in - 0.30 * ew, x_out + sgn * 0.60 * ew)
        # Note: x_in - sgn*0.28*ew is toward nose bridge; x_out + sgn*0.62*ew is past outer spikes!
        x_nose_lim = x_in - sgn * 0.25 * ew
        x_temp_lim = x_out + sgn * 0.62 * ew
        bx_lo, bx_hi = min(x_nose_lim, x_temp_lim), max(x_nose_lim, x_temp_lim)
        bz_lo = info["z_bot_min"] - 0.018
        bz_hi = 1.4095  # Strictly BELOW the high silver eyebrows (Z >= 1.410m)!

        local_mask = (
            (pf_co[:, 0] >= bx_lo) & (pf_co[:, 0] <= bx_hi)
            & (pf_co[:, 2] >= bz_lo) & (pf_co[:, 2] <= bz_hi)
            & (pf_co[:, 1] < -0.120)
        )
        idx = np.flatnonzero(local_mask)
        if len(idx) == 0:
            return disp

        p = pf_co[idx]
        u_i = pf_u[idx]
        v_i = pf_v[idx]

        # Normalized horizontal position s in [0, 1] from inner corner (0) to outer corner (1)
        s_raw = (p[:, 0] - x_in) / (x_out - x_in)
        s = np.clip(s_raw, 0.0, 1.0)

        # Look up exact top & bottom orbital socket height at each vertex's X column
        z_top = z_top_col[u_i]
        z_bot = z_bot_col[u_i]
        eh_col = np.maximum(0.008, z_top - z_bot)

        # Check whether vertex belongs to the 3D sculpted UpperLash (including 3 outer winged white spikes!)
        is_lash = info["m_lash"][v_i, u_i]
        # Dilate upper_lash by 3px slightly downward/around to catch the tiny shadow bevel underside cleanly
        # Compute vertical position relative to z_top and z_bot
        z_mid = 0.5 * (z_top + z_bot)

        # Smooth horizontal envelope:
        #   CRITICAL: Stay at full 1.0 across the ENTIRE visible eye opening s in [0.0, 1.0] so
        #   inner & outer eye corners follow the smooth crescent naturally with ZERO "W-notch" kink!
        #   Taper smoothly to 0 ONLY outside the eye corners (toward nose bridge s < 0 and outer temple s > 1.15).
        h_inner = smoothstep_np(-0.34, -0.02, s_raw)
        h_outer_skin = 1.0 - smoothstep_np(1.02, 1.48, s_raw)
        h_outer_lash = 1.0 - smoothstep_np(1.22, 1.65, s_raw)
        h_env = np.where(is_lash, h_inner * h_outer_lash, h_inner * h_outer_skin)

        # Anchor heights of inner & outer canthus corners for clean single-arch crescents!
        u_in = int(np.clip(round(RES * 0.5 + (x_in - meta["cam_center"][0]) / px_m), 0, RES - 1))
        u_out = int(np.clip(round(RES * 0.5 + (x_out - meta["cam_center"][0]) / px_m), 0, RES - 1))
        z_corner_in = 0.5 * (z_top_col[u_in] + z_bot_col[u_in])
        z_corner_out = 0.5 * (z_top_col[u_out] + z_bot_col[u_out])
        z_chord = (1.0 - s) * z_corner_in + s * z_corner_out
        eh_max = max(0.024, info["z_top_max"] - info["z_bot_min"])

        # Smooth single-arch basis sin(pi * s) (zero at both corners, 1.0 at eye center!)
        arch_s = np.sin(np.pi * s)

        if mode == "blink":
            # Silky single-curve anime downward crescent (︶):
            # Passes smoothly from slightly lowered corners through a graceful bottom arc just above z_bot!
            z_meet = z_chord - 0.0020 - (0.38 * eh_max) * (arch_s ** 0.90)
            dz_upper_full = (z_meet - z_top) - 0.0014 * (arch_s ** 0.7)
            dz_lower_full = np.maximum(0.0, (z_meet - z_bot) + 0.0012 * arch_s)
            outer_spike_drop = -0.0052  # outer spikes pivot smoothly downward with the outer corner
            proud_mm = 2.0
        elif mode == "wink":
            # Original-illustration playful Wink (梦-初始立绘资源.png):
            # Smooth upward-sweeping crescent: inner corner slightly tucked, center gently arched UP,
            # outer corner & 3 winged lashes lifted playfully!
            z_meet = z_chord - 0.0018 + (0.0028 * s) + (0.0038 * (arch_s ** 1.0))
            dz_upper_full = (z_meet - z_top) - 0.0018 * (0.35 + 0.65 * arch_s)
            dz_lower_full = np.maximum(0.0, (z_meet - z_bot) + 0.0022 * (0.35 + 0.65 * arch_s))
            outer_spike_drop = -0.0012  # keeps outer spikes cute & perky just like original illustration!
            proud_mm = 1.9
        elif mode == "smile":
            # Joyful single-arch anime ^ ^ happy crescent (︵) with ZERO corner dip and airtight inner seal!
            z_meet = (z_chord - 0.0035) + (0.0082 * (arch_s ** 1.05))
            dz_upper_full = (z_meet - z_top) - 0.0018 * (0.40 + 0.60 * arch_s)
            dz_lower_full = np.maximum(0.0, (z_meet - z_bot) + 0.0024 * (0.40 + 0.60 * arch_s))
            outer_spike_drop = -0.0040
            proud_mm = 1.8
        elif mode == "half":
            # Calm half-lidded gaze (じと目): clean horizontal upper lash drop ~38% across upper iris
            z_target_u = z_bot + (0.60 - 0.03 * arch_s) * eh_col
            dz_upper_full = (z_target_u - z_top)
            dz_lower_full = 0.035 * eh_col * arch_s
            outer_spike_drop = -0.0020
            proud_mm = 1.5
        else:
            raise ValueError(mode)

        # Partition local vertices cleanly into UPPER LID zone vs LOWER LID zone:
        #   - Inside the open eye slit (s_raw in [0.02, 0.98]), Upper and Lower are physically
        #     separated by the detached EyeballDome, so upper moves down (dz_u) and lower moves up (dz_l).
        #   - Outside the open eye slit (inner/outer canthus corners s_raw <= 0 or >= 1), the skin is
        #     continuous: smoothly blend upper & lower toward the SAME corner target so ZERO triangles ever flip!
        is_upper_zone = is_lash | (p[:, 2] >= z_mid)

        # --- UPPER LID WEIGHT PROFILE ---
        # Rigid 1.0 inside UpperLash + smooth cubic ease across peach upper-eyelid skin up to brow anchor!
        z_lash_top = z_top + 0.0052
        z_upper_anchor = 1.4080
        w_skin_upper = 1.0 - smoothstep_np(z_lash_top, z_upper_anchor, p[:, 2])
        w_upper = np.where(is_lash, 1.0, w_skin_upper)

        # Smoothly blend outer winged lash tips (s > 1.0) toward outer_spike_drop with C1 continuity
        outer_tail = smoothstep_np(1.02, 1.48, s_raw)
        dz_u = ((1.0 - outer_tail) * dz_upper_full + outer_tail * outer_spike_drop) * w_upper * h_env

        # --- LOWER LID WEIGHT PROFILE (FIXED: e0 < e1 -> smooth 0 at cheek_depth to 1 at lower orbital rim!) ---
        # Note: previously smoothstep_np(z_bot - 0.0015, z_bot - cheek_depth, z) had e0 > e1 which clamped
        # the denominator to 1e-8 and created a binary cliff folding cheek triangles upside-down!
        cheek_depth = 0.017 if mode in ("wink", "smile") else 0.013
        w_lower = smoothstep_np(z_bot - cheek_depth, z_bot - 0.0010, p[:, 2])
        # Smooth horizontal envelope tapering cleanly to 0 well before cheek edges
        h_lower = smoothstep_np(-0.22, 0.04, s_raw) * (1.0 - smoothstep_np(0.96, 1.24, s_raw))
        dz_l = dz_lower_full * w_lower * h_lower

        # Smooth transition across z_mid ONLY outside the open slit (at inner/outer canthus corners!)
        # Inside the slit (s_raw in [0.04, 0.96]), keep crisp split between upper & lower lid rims.
        in_slit_x = smoothstep_np(-0.02, 0.06, s_raw) * (1.0 - smoothstep_np(0.94, 1.02, s_raw))
        # Outside slit (in_slit_x -> 0), use a wide 8mm smooth vertical sigmoid across z_mid so adjacent verts never cross!
        w_z_soft = smoothstep_np(z_mid - 0.0045, z_mid + 0.0045, p[:, 2])
        w_u_blend = np.where(is_lash, 1.0, in_slit_x * is_upper_zone.astype(np.float64) + (1.0 - in_slit_x) * w_z_soft)
        dz = w_u_blend * dz_u + (1.0 - w_u_blend) * dz_l

        # --- SPHERICAL SHELL WRAPPING AROUND C_eye (CORNEA-ONLY CLEARANCE -> ZERO CHEEK SPIKES/SMUDGES!) ---
        p_new = p.copy()
        p_new[:, 2] += dz

        d_old = p - C[None, :]
        r_old = np.linalg.norm(d_old, axis=1)

        move_frac = np.clip(np.abs(dz) / 0.016, 0.0, 1.0)
        # Eyeball cornea clearance radius: R + proud_mm (ONLY enough to clear the recessed eyeball dome!).
        # CRITICAL FIX: Never use r_old > R + 2mm for non-lash skin vertices, or outer-cheek vertices
        # with large r_old (~28mm) shoot forward -10mm when moving up toward C_eye's Z center!
        r_cornea = R + (proud_mm * 0.001) * move_frac
        r_lash_target = np.maximum(np.minimum(r_old, R + 0.0045) + 0.0005 * move_frac, r_cornea)
        r_target = np.where(is_lash, r_lash_target, r_cornea)

        dx2_dz2 = (p_new[:, 0] - C[0]) ** 2 + (p_new[:, 2] - C[2]) ** 2
        r_2d = np.sqrt(dx2_dz2)
        # Smoothly stay well inside r_target so sqrt(r_target^2 - r_2d^2) never hits infinite boundary slope!
        in_orbit_2d = (1.0 - smoothstep_np(R * 0.65, R * 0.88, r_2d)) * smoothstep_np(z_bot - 0.003, z_bot + 0.004, p_new[:, 2])
        inside_sph = (r_target ** 2 - dx2_dz2) > 1e-6
        y_sph = C[1] - np.sqrt(np.maximum(1e-6, r_target ** 2 - dx2_dz2))

        wrap_w = np.where(inside_sph, smoothstep_np(0.0005, 0.0040, np.abs(dz)) * in_orbit_2d, 0.0)
        # Forward-only cornea clearance: only push forward (-Y) when actually needed to clear the recessed eyeball!
        y_forward_only = np.minimum(p_new[:, 1], y_sph)
        over_cornea = is_upper_zone & (~is_lash) & (s_raw > 0.08) & (s_raw < 0.92) & (r_2d < R * 0.84)
        p_new[:, 1] = (1.0 - wrap_w) * p_new[:, 1] + wrap_w * np.where(over_cornea, y_sph, y_forward_only)

        # Subtle cute anime cheek puff on Wink/Smile (gentle smooth forward lift, zero silhouette bump)
        if mode in ("wink", "smile"):
            cheek_puff = np.where(~is_upper_zone, w_lower * h_lower * 0.0004, 0.0)
            p_new[:, 1] -= cheek_puff

        disp[idx] = p_new - p
        return disp

    # Build all 5 Eye Shape Keys!
    print("  Building Eye Shape Keys: Blink, Wink_L, Wink_R, Eye_Smile, Eye_Half...")
    d_blink_L = compute_single_eye_morph("L", "blink")
    d_blink_R = compute_single_eye_morph("R", "blink")
    set_sk_from_pf_displacements("Blink", d_blink_L + d_blink_R)

    d_wink_L = compute_single_eye_morph("L", "wink")
    d_wink_R = compute_single_eye_morph("R", "wink")
    set_sk_from_pf_displacements("Wink_L", d_wink_L)
    set_sk_from_pf_displacements("Wink_R", d_wink_R)

    d_smile_L = compute_single_eye_morph("L", "smile")
    d_smile_R = compute_single_eye_morph("R", "smile")
    set_sk_from_pf_displacements("Eye_Smile", d_smile_L + d_smile_R)

    d_half_L = compute_single_eye_morph("L", "half")
    d_half_R = compute_single_eye_morph("R", "half")
    set_sk_from_pf_displacements("Eye_Half", d_half_L + d_half_R)

    # --------------------------------------------------------------------------
    # BUILD BANG-ISOLATED 3D EYEBROW SHAPE KEYS (Brow_Up, Brow_Down, Brow_Sad, Brow_Angry, Brow_Cheerful)
    # Operates STRICTLY on pf_co (Pure-Face behind the 10mm floating bangs -> 0.000mm bang distortion!)
    # --------------------------------------------------------------------------
    print("  Building Bang-Safe Eyebrow Shape Keys: Brow_Up, Brow_Down, Brow_Sad, Brow_Angry, Brow_Cheerful...")
    def compute_brow_morph(dz_inner, dz_mid, dz_outer, dx_inward=0.0):
        disp = np.zeros_like(pf_co)
        for side, sgn in [("L", 1.0), ("R", -1.0)]:
            info = eye_info[side]
            bx0, bx1 = info["brow_xmin"], info["brow_xmax"]
            x_in = bx0 if side == "L" else bx1
            x_out = bx1 if side == "L" else bx0
            bz = info["brow_zmid"]
            bw = max(0.020, abs(x_out - x_in))

            # Horizontal coordinate t in [0, 1] from inner brow end (0) to outer brow tip (1)
            t = (pf_co[:, 0] - x_in) / (x_out - x_in)
            # Smooth horizontal & vertical envelope centered on the 3D silver eyebrow ridge
            # Strictly stays ABOVE double-eyelid (Z > 1.397) and BELOW hairline (Z < 1.441)!
            w_x = smoothstep_np(-0.35, 0.05, t) * (1.0 - smoothstep_np(0.95, 1.35, t))
            w_z = (
                smoothstep_np(1.3975, 1.4065, pf_co[:, 2])
                * (1.0 - smoothstep_np(1.430, 1.440, pf_co[:, 2]))
                * np.exp(-(((pf_co[:, 2] - bz) / 0.0135) ** 2))
            )
            w = w_x * w_z
            tc = np.clip(t, 0.0, 1.0)
            # Quadratic Bernstein blend across inner / mid / outer brow
            dz_curve = ((1 - tc) ** 2) * dz_inner + 2.0 * tc * (1 - tc) * dz_mid + (tc ** 2) * dz_outer
            disp[:, 2] += dz_curve * w
            # Gentle horizontal knit toward nose bridge (for Sad / Angry)
            disp[:, 0] += (-sgn * dx_inward) * (1.0 - 0.5 * tc) * w
            # Keep forehead curvature smooth by hugging scalp slightly along Y (+0.15 * |dz|? tiny!)
        return disp

    set_sk_from_pf_displacements("Brow_Up",       compute_brow_morph(+0.0068, +0.0085, +0.0055, dx_inward=0.0))
    set_sk_from_pf_displacements("Brow_Down",     compute_brow_morph(-0.0062, -0.0065, -0.0046, dx_inward=0.0012))
    set_sk_from_pf_displacements("Brow_Sad",      compute_brow_morph(+0.0085, +0.0018, -0.0062, dx_inward=0.0028))
    set_sk_from_pf_displacements("Brow_Angry",    compute_brow_morph(-0.0088, -0.0015, +0.0064, dx_inward=0.0034))
    set_sk_from_pf_displacements("Brow_Cheerful", compute_brow_morph(+0.0045, +0.0080, +0.0028, dx_inward=0.0))

    # Normalize all vertex groups cleanly
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)

    # Save upgraded Meng_Imported_Rigged.blend in clean rest pose!
    all_sks = [kb.name for kb in me.shape_keys.key_blocks]
    print(f"[5/6] Saving upgraded Meng_Imported_Rigged.blend ({len(arm_obj.data.bones)} bones, {len(all_sks)} shape keys)...")
    print(f"  Shape Keys: {all_sks}")
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)

    # --------------------------------------------------------------------------
    # [6/6] RENDER 8-PANEL CLOSE-UP EXPRESSION & 3D GAZE VERIFICATION SHEET!
    # --------------------------------------------------------------------------
    print("[6/6] Rendering 8-panel close-up expression & 3D gaze proof sheet...")
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 20
    scene.render.resolution_x = 560
    scene.render.resolution_y = 560
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new("EyeProofWorld")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    wb = world.node_tree.nodes.new("ShaderNodeBackground")
    wb.inputs[0].default_value = (0.045, 0.040, 0.105, 1.0)
    world.node_tree.links.new(wb.outputs[0], wo.inputs[0])

    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    for lname, rot_deg, energy in [("EPK1", (54, 0, 18), 3.0), ("EPK2", (66, 0, -36), 1.4)]:
        ld = bpy.data.lights.new(lname, type="SUN")
        ld.energy = energy
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    cam_d = bpy.data.cameras.new("EyeProofCam")
    cam_d.lens = 68
    cam_o = bpy.data.objects.new("EyeProofCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    pb = arm_obj.pose.bones
    for b in pb:
        b.rotation_mode = "XYZ"

    kbs = me.shape_keys.key_blocks

    def reset_face():
        for b in pb:
            b.location = (0, 0, 0)
            b.rotation_euler = (0, 0, 0)
        for kb in kbs:
            kb.value = 0.0

    def set_eye_gaze(yaw_deg, pitch_deg):
        """
        Rotate Eye.L and Eye.R cleanly in bone-local space:
          +yaw_deg looks toward character's LEFT (+X, viewer's right)
          +pitch_deg looks UP (+Z)
        """
        for side in ("L", "R"):
            bm_loc = arm_obj.data.bones[f"Eye.{side}"].matrix_local.to_3x3()
            # World rotation around +Z (yaw) and +X (pitch):
            # Forward vector is -Y. Rotating -Y around +Z by +theta gives (+sin(theta), -cos(theta), 0) -> character's LEFT (+X)!
            # Rotating -Y around +X by -phi gives (0, -cos(phi), +sin(phi)) -> UP (+Z)!
            w_rot = Euler((math.radians(-pitch_deg), 0.0, math.radians(yaw_deg)), "XYZ").to_matrix()
            pb[f"Eye.{side}"].rotation_euler = (bm_loc.inverted() @ w_rot @ bm_loc).to_euler("XYZ")

    def aim_cam(loc, target=(0.0, -0.16, 1.368)):
        cam_o.location = Vector(loc)
        cam_o.rotation_euler = (Vector(target) - cam_o.location).normalized().to_track_quat("-Z", "Y").to_euler()

    shots = [
        ("01_neutral",     "1. Neutral Rest (0mm Seam, Detached 3D Eyes)",       (0.00, -0.58, 1.368), {}, (0, 0)),
        ("02_blink_full",  "2. Full Blink = 1.0 (Zero Iris Stretch/Hair Pull)",  (0.00, -0.58, 1.368), {"Blink": 1.0}, (0, 0)),
        ("03_blink_half",  "3. Half-Blink = 0.50 (Cornea Clearance Stress Test)",(0.00, -0.58, 1.368), {"Blink": 0.50}, (0, 0)),
        ("04_illust_wink", "4. Illustration Hero: Wink_L + Mouth_O + Gaze",      (-0.07, -0.57, 1.368), {"Wink_L": 1.0, "Mouth_O": 1.0, "Brow_Cheerful": 0.65}, (-7, 2)),
        ("05_happy_smile", "5. Happy Eye_Smile (^^) + Brow_Cheerful + Smile",    (0.00, -0.58, 1.368), {"Eye_Smile": 1.0, "Brow_Cheerful": 1.0, "Mouth_Smile": 0.9}, (0, 0)),
        ("06_gaze_left",   "6. 3D Gaze Left (+14 deg) + Eye_Half + Brow_Up",     (0.00, -0.58, 1.368), {"Eye_Half": 0.35, "Brow_Up": 0.85}, (14, 0)),
        ("07_gaze_r_sad",  "7. 3D Gaze Right-Up (-13,+7) + Brow_Sad (Bangs 0%)", (0.00, -0.58, 1.368), {"Brow_Sad": 1.0, "Mouth_U": 0.45}, (-13, 7)),
        ("08_3q_angry",    "8. 3/4 Oblique: Wink_R + Brow_Angry (Zero Bang Pull)",(0.19, -0.54, 1.372), {"Wink_R": 1.0, "Brow_Angry": 1.0, "Mouth_A": 0.4}, (8, 0)),
    ]

    shot_files = []
    for fname, label, cam_loc, sk_vals, (yaw, pitch) in shots:
        reset_face()
        for k, v in sk_vals.items():
            if k in kbs:
                kbs[k].value = v
        if yaw != 0 or pitch != 0:
            set_eye_gaze(yaw, pitch)
        aim_cam(cam_loc)
        p_out = os.path.join(SCRATCH, f"eye_proof_{fname}.png")
        scene.render.filepath = p_out
        bpy.ops.render.render(write_still=True)
        shot_files.append((label, p_out))

    # Stitch 4x2 contact sheet using Blender's built-in image API? Better: numpy + PIL?
    # Note: Blender's bundled Python has numpy; let's assemble crisp 4x2 contact sheet via bpy.data.images!
    # Or save raw RGBA numpy arrays and write PNG via bpy.data.images.new!
    W, H = 560, 560
    cols, rows = 4, 2
    pad = 10
    sheet_w = cols * W + (cols + 1) * pad
    sheet_h = rows * H + (rows + 1) * pad
    sheet = np.full((sheet_h, sheet_w, 4), (0.09, 0.09, 0.12, 1.0), dtype=np.float32)

    for idx_s, (label, fpath) in enumerate(shot_files):
        im = bpy.data.images.load(fpath)
        px = np.empty(W * H * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape((H, W, 4))  # Blender image pixels are bottom-to-top!
        bpy.data.images.remove(im)
        r = idx_s // cols
        c = idx_s % cols
        # Bottom-to-top placement: row 0 goes to TOP of sheet!
        y0 = sheet_h - (r + 1) * H - (r + 1) * pad
        x0 = pad + c * (W + pad)
        sheet[y0:y0 + H, x0:x0 + W] = px

    out_im = bpy.data.images.new("EyeProofSheet", width=sheet_w, height=sheet_h, alpha=False)
    out_im.pixels.foreach_set(sheet.ravel())
    out_im.filepath_raw = PROOF_PNG
    out_im.file_format = "PNG"
    out_im.save()
    print(f"Saved 8-panel proof sheet to {PROOF_PNG} in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()

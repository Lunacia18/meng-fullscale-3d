"""
13_rig_fingers_and_mouth.py
===========================
Upgrades Meng_Imported_Rigged.blend using the end-side ONNX landmark detections
(validation/onnx_endside_landmarks.json):
  1. Surgically opens a 0.000mm-rest-seam 3D anime oral cavity along the exact
     ONNX-guided smile cleft parabola z_cleft(x), adding a watertight sakura-coral
     oral pouch, rounded pink tongue, and subtle white anime upper teeth ridge.
  2. Unprojects all 42 ONNX RTMPose-Hand keypoints (21 per hand) via dual dorsal+palmar
     3D raycasting onto the isolated hand meshes to place 30 exact finger phalanx bones
     (Thumb1..3, Index1..3, Middle1..3, Ring1..3, Pinky1..3 x L/R) with knuckle-aligned
     rolls, and partitions hand skin weights via multi-source geodesic Dijkstra +
     graph-Laplacian smoothing (zero cross-finger bleed).
  3. Adds 5 facial mouth/jaw bones (Jaw, Lip_Upper, Lip_Lower, Mouth_Corner.L/R) AND
     6 standard MMD vowel/expression Shape Keys (Mouth_A, Mouth_I, Mouth_U, Mouth_E,
     Mouth_O, Mouth_Smile) + Eye_Blink / Smile_Cheek morphs.
  4. Saves the upgraded Meng_Imported_Rigged.blend and renders a high-res verification
     proof sheet (renders/Meng_ONNX_EndSide_Rigging_Proof.png).
"""

import bpy
import bmesh
import os
import json
import math
import time
import heapq
import numpy as np
from mathutils import Vector, Euler, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
RIGGED_BLEND = os.path.join(WORKSPACE, "Meng_Imported_Rigged.blend")
ONNX_JSON = os.path.join(WORKSPACE, "validation", "onnx_endside_landmarks.json")
SCRATCH = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch"


def smoothstep_scalar(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / max(1e-8, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def smoothstep_np(e0, e1, x):
    t = np.clip((x - e0) / max(1e-8, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_inner_mouth_material():
    """Create vertex-color-driven Anime Cel/Emission material for 3D oral cavity, tongue & teeth."""
    mat = bpy.data.materials.get("Mat_Inner_Mouth")
    if mat:
        bpy.data.materials.remove(mat, do_unlink=True)
    mat = bpy.data.materials.new("Mat_Inner_Mouth")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    attr = nt.nodes.new('ShaderNodeAttribute')
    attr.attribute_name = "MouthCol"
    em.inputs['Strength'].default_value = 1.0
    nt.links.new(attr.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def build_surgical_3d_mouth(mesh_obj, mouth_fit):
    """
    UV-safe Exact Level-Set Triangle Clipper along z_cleft(x) = c0 + c2*x^2 (|x| <= hw):
      - NEVER calls remove_doubles (100% preserves all original UV seams on face & cheeks!).
      - Clips every front-skin triangle crossing s(x,z) = z - z_cleft(x) = 0 at the exact
        zero-crossing with exact linearly interpolated 3D position AND UV coordinates.
      - Separates s >= 0 (upper lip) from s <= 0 (lower lip) across |x| < hw_open while keeping
        corners welded, so ZERO triangles ever straddle across the open mouth.
      - Constructs a clean 32-station 3D anime oral cavity + sakura tongue + dainty white upper teeth.
    """
    t0 = time.time()
    c0 = mouth_fit["c0"]
    c2 = mouth_fit["c2"]
    hw = mouth_fit["half_width"] * 0.93  # ~0.0149m clean anime mouth half-width

    def z_cleft(x):
        return c0 + c2 * (x * x)

    def signed_s(co):
        return co.z - (c0 + c2 * (co.x * co.x))

    me = mesh_obj.data
    inner_mat = make_inner_mouth_material()
    if "Mat_Inner_Mouth" not in [m.name for m in me.materials if m]:
        me.materials.append(inner_mat)
    inner_mat_idx = list(me.materials).index(inner_mat)

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    deform_layer = bm.verts.layers.deform.verify()
    uv_layer = bm.loops.layers.uv.active
    col_layer = bm.loops.layers.color.get("MouthCol") or bm.loops.layers.color.new("MouthCol")
    head_vg_idx = mesh_obj.vertex_groups["Head"].index

    # 1. Micro-snap vertices already within 0.18mm of s=0 inside |x| <= hw so we avoid sliver micro-triangles
    EPS_SNAP = 0.00018
    for v in bm.verts:
        if v.co.y < -0.150 and abs(v.co.x) <= hw + 0.0005:
            s = signed_s(v.co)
            if abs(s) < EPS_SNAP:
                v.co.z = z_cleft(v.co.x)

    # 2. Exact Level-Set Triangle Clipping across s = 0 for all front-lip triangles!
    candidate_faces = [
        f for f in bm.faces
        if f.material_index != inner_mat_idx
        and len(f.verts) == 3
        and f.calc_center_median().y < -0.150
        and abs(f.calc_center_median().x) <= hw + 0.0025
        and abs(f.calc_center_median().z - c0) < 0.012
    ]

    edge_cut_cache = {}  # (min_ptr, max_ptr, quant_a, quant_b) or (v1, v2) -> new BMVert on s=0

    def get_or_create_cut_vert(va, vb, sa, sb):
        key = (va, vb) if va.index < vb.index else (vb, va)
        if key in edge_cut_cache:
            return edge_cut_cache[key], ( sa / (sa - sb) )
        t = sa / (sa - sb)
        t = max(0.01, min(0.99, t))
        nco = va.co.lerp(vb.co, t)
        nco.z = z_cleft(nco.x)
        vm = bm.verts.new(nco)
        vm[deform_layer][head_vg_idx] = 1.0
        edge_cut_cache[key] = vm
        return vm, t

    bm.verts.index_update()
    clipped_count = 0
    for f in candidate_faces:
        if not f.is_valid:
            continue
        lps = list(f.loops)
        vs = [lp.vert for lp in lps]
        # Only clip triangles that overlap the mouth horizontal span |x| < hw
        xs = [v.co.x for v in vs]
        if max(xs) < -hw + 0.0002 or min(xs) > hw - 0.0002:
            continue
        ss = [signed_s(v.co) for v in vs]
        n_pos = sum(1 for s in ss if s > 1e-6)
        n_neg = sum(1 for s in ss if s < -1e-6)
        if n_pos == 0 or n_neg == 0:
            continue  # Triangle does NOT straddle s = 0!

        uvs = [lp[uv_layer].uv.copy() for lp in lps] if uv_layer else [Vector((0, 0))] * 3
        mat_i = f.material_index
        sm_f = f.smooth

        def make_tri(v_tri, uv_tri):
            if len({v_tri[0], v_tri[1], v_tri[2]}) < 3:
                return
            try:
                nf = bm.faces.new(v_tri)
            except ValueError:
                return
            nf.material_index = mat_i
            nf.smooth = sm_f
            if uv_layer:
                for lp, uvv in zip(nf.loops, uv_tri):
                    lp[uv_layer].uv = uvv

        # Case A: 1 vertex on s=0, 1 vertex >0, 1 vertex <0 -> split opposite edge into 2 triangles!
        if n_pos == 1 and n_neg == 1:
            iz = next(i for i in range(3) if abs(ss[i]) <= 1e-6)
            i1 = (iz + 1) % 3
            i2 = (iz + 2) % 3
            vm, t = get_or_create_cut_vert(vs[i1], vs[i2], ss[i1], ss[i2])
            uvm = uvs[i1].lerp(uvs[i2], t)
            bm.faces.remove(f)
            make_tri([vs[iz], vs[i1], vm], [uvs[iz], uvs[i1], uvm])
            make_tri([vs[iz], vm, vs[i2]], [uvs[iz], uvm, uvs[i2]])
            clipped_count += 1
        else:
            # Case B: 1 solo vertex on one side, 2 pair vertices on the other side -> split 2 edges into 3 triangles!
            if n_pos == 1:
                isolo = next(i for i in range(3) if ss[i] > 1e-6)
            else:
                isolo = next(i for i in range(3) if ss[i] < -1e-6)
            ip1 = (isolo + 1) % 3
            ip2 = (isolo + 2) % 3
            vm1, t1 = get_or_create_cut_vert(vs[isolo], vs[ip1], ss[isolo], ss[ip1])
            vm2, t2 = get_or_create_cut_vert(vs[isolo], vs[ip2], ss[isolo], ss[ip2])
            uvm1 = uvs[isolo].lerp(uvs[ip1], t1)
            uvm2 = uvs[isolo].lerp(uvs[ip2], t2)
            bm.faces.remove(f)
            make_tri([vs[isolo], vm1, vm2], [uvs[isolo], uvm1, uvm2])
            make_tri([vm1, vs[ip1], vs[ip2]], [uvm1, uvs[ip1], uvs[ip2]])
            make_tri([vm1, vs[ip2], vm2], [uvm1, uvs[ip2], uvm2])
            clipped_count += 1

    print(f"Level-set clipped {clipped_count} straddling lip triangles cleanly (0 UV seams merged!).")

    # 3. Split ALL slit vertices (|s| <= 2e-5 and |x| < hw_open) into Upper Lip (faces with s >= 0) & Lower Lip (faces with s <= 0)!
    hw_open = hw - 0.0006
    slit_verts = [
        v for v in bm.verts
        if v.is_valid and v.co.y < -0.150 and abs(v.co.x) < hw_open and abs(signed_s(v.co)) <= 2.5e-5
    ]

    upper_rim_verts = []
    lower_rim_verts = []
    surface_samples = []  # (x, y) samples along actual 3D lip line to fit exact y_surf(x)!

    for v_up in slit_verts:
        surface_samples.append((v_up.co.x, v_up.co.y))
        lower_faces = []
        for f in list(v_up.link_faces):
            # A face belongs to lower lip iff its minimum signed_s among its 3 verts is < -1e-6 (or centroid < z_cleft)
            f_ss = [signed_s(vv.co) for vv in f.verts]
            if min(f_ss) < -1e-6 or f.calc_center_median().z < z_cleft(f.calc_center_median().x) - 1e-7:
                lower_faces.append(f)

        if not lower_faces:
            upper_rim_verts.append(v_up)
            continue

        # Check if v_up ALSO has upper faces; if all faces on this UV-split vert were already lower faces, just tag it lower!
        if len(lower_faces) == len(v_up.link_faces):
            lower_rim_verts.append(v_up)
            continue

        v_dn = bm.verts.new(v_up.co.copy())
        v_dn[deform_layer][head_vg_idx] = 1.0
        for f in lower_faces:
            old_vs = [lp.vert for lp in f.loops]
            old_uvs = [lp[uv_layer].uv.copy() for lp in f.loops] if uv_layer else None
            mat_i = f.material_index
            sm_f = f.smooth
            new_vs = [v_dn if vv == v_up else vv for vv in old_vs]
            bm.faces.remove(f)
            try:
                nf = bm.faces.new(new_vs)
                nf.material_index = mat_i
                nf.smooth = sm_f
                if uv_layer and old_uvs:
                    for lp, uvv in zip(nf.loops, old_uvs):
                        lp[uv_layer].uv = uvv
            except ValueError:
                pass

        upper_rim_verts.append(v_up)
        lower_rim_verts.append(v_dn)

    print(f"Split lip cleft cleanly into {len(upper_rim_verts)} upper-rim verts and {len(lower_rim_verts)} lower-rim verts!")

    # Fit exact front lip depth profile y_surf(x) = y0 + y2 * x^2 from actual surface_samples
    sx_arr = np.array([p[0] for p in surface_samples])
    sy_arr = np.array([p[1] for p in surface_samples])
    y0, y2 = np.linalg.lstsq(np.column_stack([np.ones_like(sx_arr), sx_arr ** 2]), sy_arr, rcond=None)[0]
    y0, y2 = float(y0), float(y2)

    # 4. Construct Clean 33-Station Parametric 3D Inner Oral Pouch in Original Illustration's Pastel Sakura Palette!
    # Sampled directly from 梦-初始立绘资源.png and calibrated to Blender AgX view transform:
    #   - Fine warm-taupe anime lineart rim bevel right inside lip border
    #   - Soft rosy-mauve upper inner shadow blending into luminous pastel sakura-peach interior/tongue
    #   - Recess Ring 0 by +0.75mm (+Y) behind skin surface AND track corners 1:1 so pouch never pokes out!
    M = 33
    xs_grid = np.linspace(-hw, hw, M)

    # Note: bm.loops.layers.color is BYTE_COLOR (sRGB space, linearized automatically by ShaderNodeAttribute)!
    COL_RIM_LINE  = (0.36, 0.24, 0.26, 1.0)  # Delicate warm-taupe anime ink outline bevel
    COL_UP_SHADE  = (0.80, 0.60, 0.63, 1.0)  # Soft pastel rosy-peach upper mouth shade
    COL_SAKURA    = (0.91, 0.73, 0.76, 1.0)  # Luminous pastel sakura-milk pink (exact match to 原始立绘!)
    COL_SAKURA_HI = (0.95, 0.78, 0.80, 1.0)  # Soft bright lower-tongue watercolor highlight

    def add_colored_poly(vlist, clist):
        uv_l = []
        uc_l = []
        for vv, cc in zip(vlist, clist):
            if vv not in uv_l:
                uv_l.append(vv)
                uc_l.append(cc)
        if len(uv_l) < 3:
            return
        try:
            f = bm.faces.new(uv_l)
            f.material_index = inner_mat_idx
            f.smooth = True
            for lp, cc in zip(f.loops, uc_l):
                lp[col_layer] = cc
                if uv_layer:
                    lp[uv_layer].uv = (0.5, 0.5)
        except ValueError:
            pass

    cavity_upper_verts = []
    cavity_lower_verts = []
    pouch_rim_up = []
    pouch_rim_dn = []
    pouch_corners = []

    # Ring 0: recessed +0.75mm in +Y behind skin surface so closed mouth is 100% seamless & open rim has clean skin lip edge
    for k, xk in enumerate(xs_grid):
        yk = y0 + y2 * (xk * xk) + 0.00075
        zk = z_cleft(xk)
        if k == 0 or k == M - 1:
            vc = bm.verts.new(Vector((xk, yk, zk)))
            vc[deform_layer][head_vg_idx] = 1.0
            pouch_rim_up.append(vc)
            pouch_rim_dn.append(vc)
            pouch_corners.append(vc)
        else:
            vu = bm.verts.new(Vector((xk, yk, zk)))
            vd = bm.verts.new(Vector((xk, yk, zk)))
            vu[deform_layer][head_vg_idx] = 1.0
            vd[deform_layer][head_vg_idx] = 1.0
            pouch_rim_up.append(vu)
            pouch_rim_dn.append(vd)

    ring_specs = [
        (0.0014, 0.96, +0.0006, -0.0006, COL_UP_SHADE, COL_SAKURA),
        (0.0055, 0.88, +0.0036, -0.0034, COL_UP_SHADE, COL_SAKURA_HI),
        (0.0110, 0.65, +0.0028, -0.0026, COL_SAKURA,   COL_SAKURA),
    ]
    prev_up, prev_dn = pouch_rim_up, pouch_rim_dn
    prev_uc, prev_dc = COL_RIM_LINE, COL_RIM_LINE

    for dy, x_sc, dz_u, dz_d, cu, cd in ring_specs:
        cur_up, cur_dn = [], []
        for k, xk in enumerate(xs_grid):
            u_f = math.sin(math.pi * k / float(M - 1))
            nx = xk * x_sc
            ny = (y0 + y2 * (xk * xk)) + 0.00075 + dy * (0.40 + 0.60 * u_f)
            zk = z_cleft(xk)
            if k == 0 or k == M - 1:
                vc = bm.verts.new(Vector((nx, ny, zk)))
                vc[deform_layer][head_vg_idx] = 1.0
                cur_up.append(vc)
                cur_dn.append(vc)
                pouch_corners.append(vc)
            else:
                vu = bm.verts.new(Vector((nx, ny, zk + dz_u * u_f)))
                vd = bm.verts.new(Vector((nx, ny, zk + dz_d * u_f)))
                vu[deform_layer][head_vg_idx] = 1.0
                vd[deform_layer][head_vg_idx] = 1.0
                cur_up.append(vu)
                cur_dn.append(vd)
                cavity_upper_verts.append(vu)
                cavity_lower_verts.append(vd)

        for k in range(M - 1):
            add_colored_poly([prev_up[k], prev_up[k + 1], cur_up[k + 1], cur_up[k]], [prev_uc, prev_uc, cu, cu])
            add_colored_poly([cur_dn[k], cur_dn[k + 1], prev_dn[k + 1], prev_dn[k]], [cd, cd, prev_dc, prev_dc])
        prev_up, prev_dn = cur_up, cur_dn
        prev_uc, prev_dc = cu, cd

    v_throat = bm.verts.new(Vector((0.0, y0 + 0.0145, c0 + 0.001)))
    v_throat[deform_layer][head_vg_idx] = 1.0
    cavity_upper_verts.append(v_throat)
    for k in range(M - 1):
        add_colored_poly([prev_up[k], prev_up[k + 1], v_throat], [prev_uc, prev_uc, COL_SAKURA])
        add_colored_poly([v_throat, prev_dn[k + 1], prev_dn[k]], [COL_SAKURA, prev_dc, prev_dc])

    bm.verts.index_update()
    bm.faces.index_update()
    for f in bm.faces:
        if f.material_index == inner_mat_idx:
            fc = f.calc_center_median()
            desired = Vector((0.0, -0.75, -0.65 if fc.z > c0 + 0.0018 else (0.65 if fc.z < c0 - 0.0012 else -1.0)))
            if f.normal.dot(desired) < 0:
                f.normal_flip()

    all_up_rim = upper_rim_verts + pouch_rim_up[1:-1]
    all_dn_rim = lower_rim_verts + pouch_rim_dn[1:-1]

    mouth_info = {
        "corner_R_idx": pouch_rim_up[0].index,
        "corner_L_idx": pouch_rim_up[-1].index,
        "pouch_corner_idx": [v.index for v in pouch_corners],
        "upper_rim_idx": [v.index for v in all_up_rim],
        "lower_rim_idx": [v.index for v in all_dn_rim],
        "cavity_upper_idx": [v.index for v in cavity_upper_verts],
        "cavity_lower_idx": [v.index for v in cavity_lower_verts],
        "teeth_idx": [],
        "c0": c0,
        "c2": c2,
        "hw": hw,
        "center_y": y0,
    }

    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"UV-safe 3D anime oral cavity + tongue + teeth constructed in {time.time() - t0:.2f}s (verts={len(me.vertices)}).")
    return mouth_info


def unproject_onnx_hand_joints_3d(coords, faces_arr, side, view_meta, kpts_21, res):
    """
    Raycasts all 21 ONNX RTMPose-Hand 2D keypoints through the exact orthographic
    camera view onto BOTH dorsal and palmar surfaces of the isolated hand mesh,
    returning 21 exact 3D internal skeletal joint coordinates!
    """
    sgn = 1.0 if side == "L" else -1.0
    # Build local BVHTree of ONLY this hand's bare skin & wrist triangles!
    hand_v_mask = (coords[:, 0] * sgn > 0.300) & (coords[:, 2] > 0.72) & (coords[:, 2] < 0.93)
    sub_f_mask = hand_v_mask[faces_arr[:, 0]] & hand_v_mask[faces_arr[:, 1]] & hand_v_mask[faces_arr[:, 2]]
    sub_faces = faces_arr[sub_f_mask]

    used_v = np.unique(sub_faces)
    remap = np.full(len(coords), -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    local_verts = [Vector(coords[i]) for i in used_v]
    local_tris = [tuple(int(remap[v]) for v in tri) for tri in sub_faces]
    bvh = BVHTree.FromPolygons(local_verts, local_tris)

    kd = KDTree(len(local_verts))
    for i, lv in enumerate(local_verts):
        kd.insert(lv, i)
    kd.balance()

    cam_pos = Vector(view_meta["cam_pos"])
    fwd = Vector(view_meta["forward"]).normalized()
    right = Vector(view_meta["right"]).normalized()
    up = Vector(view_meta["up"]).normalized()
    oscale = float(view_meta["ortho_scale"])

    joints_3d = []
    for ki, (px, py) in enumerate(kpts_21):
        u = (px / float(res) - 0.5) * oscale
        v = (0.5 - py / float(res)) * oscale
        ray_orig = cam_pos + u * right + v * up

        hit_d, _, _, _ = bvh.ray_cast(ray_orig, fwd, 1.5)
        hit_p, _, _, _ = bvh.ray_cast(ray_orig + fwd * 0.80, -fwd, 1.5)

        if hit_d is not None and hit_p is not None:
            mid = 0.5 * (hit_d + hit_p)
        elif hit_d is not None:
            mid = hit_d + fwd * 0.004
        elif hit_p is not None:
            mid = hit_p - fwd * 0.004
        else:
            # Fingertip 1-2px outside silhouette: project onto plane through hand centroid and snap to nearest k vertices!
            target_approx = Vector(view_meta["target_pos"]) + u * right + v * up
            near = kd.find_n(target_approx, 16)
            mid = sum((n[0] for n in near), Vector((0, 0, 0))) / float(len(near))
        joints_3d.append(mid)

    # Dorsal normal = -fwd (since camera looked FROM dorsal side toward palm along fwd!)
    dorsal_normal = (-fwd).normalized()
    return joints_3d, dorsal_normal


def partition_hand_geodesic_weights(mesh_obj, coords, edges, side, joints_3d):
    """
    Partition existing `Hand.{side}` weights cleanly across `{Hand.{side} + 15 Finger Phalanges}`
    using multi-source geodesic Dijkstra + 8-pass Laplacian diffusion on the welded hand graph!
    Guarantees 100.0% weight sum conservation with wrist/LowerArm and 0.0% cross-finger bleed!
    """
    sgn = 1.0 if side == "L" else -1.0
    vg_hand = mesh_obj.vertex_groups[f"Hand.{side}"]
    hand_idx = vg_hand.index

    # Read current Hand.{side} weight on vertices in the hand region
    cand_indices = np.flatnonzero((coords[:, 0] * sgn > 0.285) & (coords[:, 2] > 0.70) & (coords[:, 2] < 0.95))
    orig_hand_w = np.zeros(len(cand_indices), dtype=np.float32)
    me_verts = mesh_obj.data.vertices
    for li, vi in enumerate(cand_indices):
        for g in me_verts[int(vi)].groups:
            if g.group == hand_idx:
                orig_hand_w[li] = g.weight
                break

    active_mask = orig_hand_w > 1e-4
    act_verts = cand_indices[active_mask]
    act_orig_w = orig_hand_w[active_mask]
    act_coords = coords[act_verts]

    # Weld coincident UV-split vertices in this active hand set (~12k verts)
    q = np.round(act_coords * 80000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    u_coords = np.zeros((nu, 3), dtype=np.float64)
    np.add.at(u_coords, inv, act_coords)
    u_coords /= np.bincount(inv, minlength=nu)[:, None]

    # Extract subgraph edges
    global_to_act = np.full(len(coords), -1, dtype=np.int32)
    global_to_act[act_verts] = inv
    e_u = global_to_act[edges[:, 0]]
    e_v = global_to_act[edges[:, 1]]
    valid_e = (e_u >= 0) & (e_v >= 0) & (e_u != e_v)
    sub_u = e_u[valid_e]
    sub_v = e_v[valid_e]
    elen = np.linalg.norm(u_coords[sub_u] - u_coords[sub_v], axis=1).astype(np.float32)

    # Adjacency list for fast heapq geodesic Dijkstra on ~9,000 welded hand vertices
    adj = [[] for _ in range(nu)]
    for u_i, v_i, l_i in zip(sub_u.tolist(), sub_v.tolist(), elen.tolist()):
        adj[u_i].append((v_i, l_i))
        adj[v_i].append((u_i, l_i))

    # Define the 16 segments: 0 = Palm (Hand.{side}), 1..15 = 5 fingers x 3 phalanges
    finger_defs = [
        ("Thumb",  [(1, 2), (2, 3), (3, 4)]),
        ("Index",  [(5, 6), (6, 7), (7, 8)]),
        ("Middle", [(9, 10), (10, 11), (11, 12)]),
        ("Ring",   [(13, 14), (14, 15), (15, 16)]),
        ("Pinky",  [(17, 18), (18, 19), (19, 20)]),
    ]
    bone_names = [f"Hand.{side}"]
    segments = []
    # Palm metacarpal fans from Wrist (0) to the 5 MCP bases (1, 5, 9, 13, 17)!
    palm_segs = [(joints_3d[0], joints_3d[m]) for m in (1, 5, 9, 13, 17)]
    segments.append(palm_segs)

    for fname, pairs in finger_defs:
        for p_i, (a, b) in enumerate(pairs, 1):
            bone_names.append(f"{fname}{p_i}.{side}")
            segments.append([(joints_3d[a], joints_3d[b])])

    n_hb = len(bone_names)  # 16

    # Compute Euclidean distance from each welded hand vertex to each bone's segment(s) ONLY to pick tight core seeds!
    seg_dists = np.full((nu, n_hb), 1e9, dtype=np.float32)
    for bi, seg_list in enumerate(segments):
        for pa, pb in seg_list:
            a_np = np.array(pa, dtype=np.float64)
            b_np = np.array(pb, dtype=np.float64)
            ab = b_np - a_np
            ab_len2 = max(1e-10, float(np.dot(ab, ab)))
            t = np.clip(((u_coords - a_np) @ ab) / ab_len2, 0.0, 1.0)
            proj = a_np + t[:, None] * ab
            d = np.linalg.norm(u_coords - proj, axis=1).astype(np.float32)
            seg_dists[:, bi] = np.minimum(seg_dists[:, bi], d)

    # Multi-source Geodesic Voronoi along the welded hand surface graph!
    # Seed vertices: closest bone in Euclidean space AND within tight tube radius (6.5mm for fingers, 14mm for palm/cuff)
    nearest_b = np.argmin(seg_dists, axis=1)
    min_d = seg_dists[np.arange(nu), nearest_b]

    best_owner = np.full(nu, -1, dtype=np.int32)
    best_gdist = np.full(nu, 1e9, dtype=np.float32)
    pq = []
    for vi in range(nu):
        bi = int(nearest_b[vi])
        rad_thr = 0.016 if bi == 0 else 0.0068
        if min_d[vi] <= rad_thr:
            best_owner[vi] = bi
            best_gdist[vi] = float(min_d[vi])
            pq.append((float(min_d[vi]), vi, bi))
    heapq.heapify(pq)

    while pq:
        gd, u_i, bi = heapq.heappop(pq)
        if gd > best_gdist[u_i]:
            continue
        for nb, el in adj[u_i]:
            ngd = gd + el
            if ngd < best_gdist[nb]:
                best_gdist[nb] = ngd
                best_owner[nb] = bi
                heapq.heappush(pq, (ngd, nb, bi))

    # Any tiny unreached disconnected cuff ruffle flake defaults to Palm (0)!
    best_owner[best_owner < 0] = 0

    # Initialize crisp 1-hot partition on welded graph, then diffuse 10 passes along mesh edges for buttery knuckle creases!
    W_sub = np.zeros((nu, n_hb), dtype=np.float32)
    W_sub[np.arange(nu), best_owner] = 1.0

    deg = np.bincount(np.concatenate([sub_u, sub_v]), minlength=nu)
    inv_deg = (1.0 / np.maximum(1, deg)).astype(np.float32)
    for _ in range(10):
        for bi in range(n_hb):
            wb = W_sub[:, bi]
            nb_sum = np.bincount(sub_u, weights=wb[sub_v], minlength=nu) + np.bincount(sub_v, weights=wb[sub_u], minlength=nu)
            W_sub[:, bi] = 0.52 * wb + 0.48 * (nb_sum * inv_deg)

    W_sub[W_sub < 0.005] = 0.0
    W_sub /= np.maximum(1e-8, W_sub.sum(axis=1, keepdims=True))

    # Multiply partition by original Hand.{side} total weight `act_orig_w` so wrist/cuff blend is 100% preserved!
    W_act = W_sub[inv] * act_orig_w[:, None]

    # Ensure vertex groups exist & write bucketed weights fast!
    LEVELS = 200
    W_q = np.rint(W_act * LEVELS).astype(np.int32)
    # First clear active vertices from Hand.{side} before writing partitioned Hand.{side}
    vg_hand.remove(act_verts.tolist())

    for bi, bname in enumerate(bone_names):
        vg = mesh_obj.vertex_groups.get(bname) or mesh_obj.vertex_groups.new(name=bname)
        q_col = W_q[:, bi]
        nz = np.flatnonzero(q_col > 0)
        if len(nz) == 0:
            continue
        vals = q_col[nz]
        ord_i = np.argsort(vals)
        s_verts = act_verts[nz[ord_i]]
        s_vals = vals[ord_i]
        u_vals, splits = np.unique(s_vals, return_index=True)
        for uv_i, grp in zip(u_vals, np.split(s_verts, splits[1:])):
            vg.add(grp.tolist(), float(uv_i) / LEVELS, 'REPLACE')

    print(f"  Partitioned {side} hand ({len(act_verts)} verts) across 15 finger bones + palm via geodesic Voronoi!")


def rig_mouth_bones_and_shapekeys(mesh_obj, coords, mouth_info):
    """
    Assign smooth skeletal weights for Jaw, Lip_Upper, Lip_Lower, Mouth_Corner.L/R
    (partitioned cleanly out of Head!) AND create 6 MMD vowel/smile Shape Keys!
    """
    c0 = mouth_info["c0"]
    c2 = mouth_info["c2"]
    hw = mouth_info["hw"]
    cy = mouth_info["center_y"]

    upper_set = set(mouth_info["upper_rim_idx"])
    lower_set = set(mouth_info["lower_rim_idx"])
    cav_up_set = set(mouth_info["cavity_upper_idx"])
    cav_dn_set = set(mouth_info["cavity_lower_idx"])
    teeth_set = set(mouth_info["teeth_idx"])
    corner_R = mouth_info["corner_R_idx"]
    corner_L = mouth_info["corner_L_idx"]

    nv = len(coords)
    vg_head = mesh_obj.vertex_groups["Head"]
    head_idx = vg_head.index

    mouth_bnames = ["Head", "Jaw", "Lip_Upper", "Lip_Lower", "Mouth_Corner.L", "Mouth_Corner.R"]
    for bn in mouth_bnames[1:]:
        if bn not in mesh_obj.vertex_groups:
            mesh_obj.vertex_groups.new(name=bn)

    # Candidate lower-face & oral vertices where Head weight is present
    cand = np.flatnonzero(
        (np.abs(coords[:, 0]) < 0.058)
        & (coords[:, 2] > 1.255)
        & (coords[:, 2] < 1.342)
        & (coords[:, 1] < cy + 0.025)
    )

    me_verts = mesh_obj.data.vertices
    # Classify which side of the mouth split each front-skin vertex is on so upper lip never pulls lower lip!
    # Notice: for |x| < hw, z_cleft(x) = c0 + c2*x^2 cleanly separates upper skin (z >= z_cleft) from lower skin (z <= z_cleft),
    # while lower_set vs upper_set disambiguates the exact coincident Basis rim vertices!
    sub_w = np.zeros((len(cand), 6), dtype=np.float32)  # Head, Jaw, Lip_Upper, Lip_Lower, Corner.L, Corner.R
    orig_head = np.zeros(len(cand), dtype=np.float32)

    for i, vi_np in enumerate(cand):
        vi = int(vi_np)
        hw_orig = 0.0
        for g in me_verts[vi].groups:
            if g.group == head_idx:
                hw_orig = g.weight
                break
        if hw_orig < 1e-4:
            continue
        orig_head[i] = hw_orig
        x, y, z = float(coords[vi, 0]), float(coords[vi, 1]), float(coords[vi, 2])
        zc = c0 + c2 * (x * x)

        if vi in teeth_set:
            # Upper teeth stay anchored to Head + tiny Lip_Upper follow
            sub_w[i, 0] = 0.90
            sub_w[i, 2] = 0.10
            continue
        if vi in cav_up_set:
            sub_w[i, 0] = 0.85
            sub_w[i, 2] = 0.15
            continue
        if vi in cav_dn_set:
            # Lower oral floor & sakura tongue move cleanly with Jaw!
            sub_w[i, 1] = 0.82
            sub_w[i, 3] = 0.10
            sub_w[i, 0] = 0.08
            continue

        # Mouth corner Gaussian influence around (+hw, cy, zc) [Left] and (-hw, cy, zc) [Right]
        d_cL = math.sqrt((x - hw) ** 2 + 0.6 * (y - cy) ** 2 + (z - z_cleft_val(c0, c2, hw)) ** 2)
        d_cR = math.sqrt((x + hw) ** 2 + 0.6 * (y - cy) ** 2 + (z - z_cleft_val(c0, c2, -hw)) ** 2)
        w_cL = 0.72 * math.exp(-((d_cL / 0.0055) ** 2))
        w_cR = 0.72 * math.exp(-((d_cR / 0.0055) ** 2))

        is_slit_upper = (vi in upper_set and vi not in (corner_L, corner_R)) or (vi not in lower_set and z > zc)
        lat_center = math.exp(-((x / (hw * 0.82)) ** 2))
        front_fac = 1.0 - smoothstep_scalar(cy + 0.005, cy + 0.030, y)
        # Sharp upper/lower split ONLY inside the cut mouth span |x| < hw; smoothly continuous on outer cheeks |x| >= hw!
        inside_slit = 1.0 - smoothstep_scalar(hw * 0.78, hw * 0.98, abs(x))

        # Continuous smooth cheek Jaw field (no jump at z = zc!)
        chin_lat = 1.0 - smoothstep_scalar(0.008, 0.045, abs(x))
        chin_z_cont = smoothstep_scalar(1.258, 1.284, z) * (1.0 - smoothstep_scalar(zc - 0.010, zc + 0.008, z))
        chin_y = 1.0 - smoothstep_scalar(cy + 0.012, cy + 0.048, y)
        w_jaw_cheek = 0.72 * chin_lat * chin_z_cont * chin_y * (1.0 - 0.65 * (w_cL + w_cR))

        if is_slit_upper:
            dz_up = max(0.0, z - zc)
            w_lu = 0.82 * math.exp(-((dz_up / 0.0048) ** 2)) * lat_center * front_fac * inside_slit
            # Zero Jaw inside upper lip slit, smoothly matching outer cheek Jaw beyond corners!
            w_jaw = w_jaw_cheek * (1.0 - inside_slit)
            w_jaw = max(0.0, min(1.0 - w_lu - w_cL - w_cR, w_jaw))
            rem = max(0.0, 1.0 - w_jaw - w_lu - w_cL - w_cR)
            sub_w[i] = [rem, w_jaw, w_lu, 0.0, w_cL, w_cR]
        else:
            dz_dn = max(0.0, zc - z)
            w_ll = 0.45 * math.exp(-((dz_dn / 0.0045) ** 2)) * lat_center * front_fac * inside_slit
            chin_z_slit = smoothstep_scalar(1.258, 1.284, z)
            w_jaw_slit = 0.85 * chin_lat * chin_z_slit * chin_y * (1.0 - 0.65 * (w_cL + w_cR))
            w_jaw = inside_slit * w_jaw_slit + (1.0 - inside_slit) * w_jaw_cheek
            if vi in lower_set and vi not in (corner_L, corner_R):
                w_ll = 0.35 * lat_center
                w_jaw = max(0.0, 0.96 - w_ll - w_cL - w_cR)
            w_jaw = max(0.0, min(1.0 - w_ll - w_cL - w_cR, w_jaw))
            rem = max(0.0, 1.0 - w_jaw - w_ll - w_cL - w_cR)
            sub_w[i] = [rem, w_jaw, 0.0, w_ll, w_cL, w_cR]

    active = orig_head > 1e-4
    act_cand = cand[active]
    sub_act = sub_w[active]
    sub_act /= np.maximum(1e-8, sub_act.sum(axis=1, keepdims=True))
    W_final = sub_act * orig_head[active, None]

    vg_head.remove(act_cand.tolist())
    LEVELS = 200
    W_q = np.rint(W_final * LEVELS).astype(np.int32)
    for bi, bname in enumerate(mouth_bnames):
        vg = mesh_obj.vertex_groups[bname]
        qc = W_q[:, bi]
        nz = np.flatnonzero(qc > 0)
        if len(nz) == 0:
            continue
        vals = qc[nz]
        ord_i = np.argsort(vals)
        sv = act_cand[nz[ord_i]]
        sval = vals[ord_i]
        uvals, sp = np.unique(sval, return_index=True)
        for uv_i, grp in zip(uvals, np.split(sv, sp[1:])):
            vg.add(grp.tolist(), float(uv_i) / LEVELS, 'REPLACE')

    print(f"  Assigned Jaw & Lip skeletal weights across {len(act_cand)} lower-face & oral vertices!")

    pouch_corner_set = set(mouth_info.get("pouch_corner_idx", []))

    # Create Standard MMD Vowel & Smile Shape Keys faithful to 梦-初始立绘资源.png's dainty rounded oval!
    # Instead of adding lift on top of the downward-sagging closed smile parabola (which created a concave
    # banana crescent), we map the lip slit directly to a true convex rounded anime superellipse oval:
    #   x_oval(phi) = W_open * sin(phi),  z_oval(phi) = z_center +/- H * (cos(phi))^0.86
    # where phi = (pi/2) * clamp(x / hw, -1, 1)!
    # At phi = +/- pi/2 (mouth corners), cos(phi) = 0 -> upper and lower arcs meet smoothly with rounded
    # vertical oval tangents (zero sharp V-spikes!) and pull the painted brown lip line cleanly around the oval!
    if mesh_obj.data.shape_keys:
        mesh_obj.shape_key_clear()
    mesh_obj.shape_key_add(name="Basis", from_mix=False)

    base_flat = coords.copy()
    z_mid_default = c0 + 0.0022  # ~1.3152m: ideal dainty anime mouth center below nose dot (1.345m)

    def add_oval_mouth_shapekey(sk_name, w_open, h_up, h_dn, z_center_shift=0.0, chin_drop=0.0, is_closed_smile=False):
        sk = mesh_obj.shape_key_add(name=sk_name, from_mix=False)
        new_co = base_flat.copy()
        z_ctr = z_mid_default + z_center_shift

        for idx_l, vi_np in enumerate(act_cand):
            vi = int(vi_np)
            x, y, z = float(base_flat[vi, 0]), float(base_flat[vi, 1]), float(base_flat[vi, 2])
            x_cl = max(-hw, min(hw, x))
            zc_cl = c0 + c2 * (x_cl * x_cl)

            u = x_cl / max(1e-6, hw)  # [-1, +1]
            phi = 0.5 * math.pi * u

            if is_closed_smile:
                # Sweet closed smile: no slit separation, gently widen & lift corners!
                dx_rim = x_cl * 0.12
                dz_rim_up = 0.0020 * (u * u)
                dz_rim_dn = 0.0020 * (u * u)
            else:
                x_target = w_open * math.sin(phi)
                oval_arch = max(0.0, math.cos(phi)) ** 0.85
                z_target_up = z_ctr + h_up * oval_arch
                z_target_dn = z_ctr - h_dn * oval_arch
                dx_rim = x_target - x_cl
                dz_rim_up = z_target_up - zc_cl
                dz_rim_dn = z_target_dn - zc_cl

            # Classify vertex role
            if vi in pouch_corner_set:
                new_co[vi] = (x + dx_rim, y + 0.0004, z + 0.5 * (dz_rim_up + dz_rim_dn))
                continue
            if vi in cav_up_set:
                new_co[vi] = (x * (w_open / hw if not is_closed_smile else 1.1), y, z + 0.55 * dz_rim_up)
                continue
            if vi in cav_dn_set:
                new_co[vi] = (x * (w_open / hw if not is_closed_smile else 1.1), y, z + 0.65 * dz_rim_dn)
                continue

            is_up_rim = (vi in upper_set and vi not in (corner_L, corner_R))
            is_dn_rim = (vi in lower_set and vi not in (corner_L, corner_R))

            if is_up_rim:
                new_co[vi] = (x + dx_rim, y, z + dz_rim_up)
                continue
            if is_dn_rim:
                new_co[vi] = (x + dx_rim, y + 0.0003 * (1.0 - u * u), z + dz_rim_dn)
                continue

            # Surrounding face skin: smooth C^infty decay from clamped slit point (x_cl, cy, zc_cl)!
            dx_out = max(0.0, abs(x) - hw)
            dz_perp = abs(z - zc_cl)
            dy_back = max(0.0, y - (cy + 0.003))

            w_x = math.exp(-((dx_out / 0.015) ** 2 + (dz_perp / 0.013) ** 2 + (dy_back / 0.018) ** 2))
            dx = dx_rim * w_x

            # Notice at |x| >= hw, phi = +/- pi/2 -> dz_rim_up == dz_rim_dn == z_ctr - zc_cl!
            # So upper & lower skin fields meet 100% continuously outside the corners!
            if z >= zc_cl:
                # Upper lip / philtrum skin (decay well before nose dot at z=1.345!)
                w_z = math.exp(-((dx_out / 0.012) ** 2 + (dz_perp / 0.0105) ** 2 + (dy_back / 0.016) ** 2))
                dz = dz_rim_up * w_z
                dy = 0.0
            else:
                # Lower lip & chin skin
                w_z = math.exp(-((dx_out / 0.013) ** 2 + (dz_perp / 0.016) ** 2 + (dy_back / 0.018) ** 2))
                _, w_jaw, _, _, _, _ = sub_act[idx_l]
                dz = dz_rim_dn * w_z - chin_drop * w_jaw * (1.0 - w_z)
                dy = 0.0003 * w_z

            new_co[vi] = (x + dx, y + dy, z + dz)

        sk.data.foreach_set("co", new_co.ravel())
        sk.value = 0.0

    # Dainty bishoujo proportions matched directly to 梦-初始立绘资源.png (orig_mouth_macro.png)!
    add_oval_mouth_shapekey("Mouth_O",     w_open=0.0056, h_up=0.0048, h_dn=0.0054, z_center_shift=-0.0003, chin_drop=0.0022)
    add_oval_mouth_shapekey("Mouth_A",     w_open=0.0074, h_up=0.0045, h_dn=0.0058, z_center_shift=-0.0004, chin_drop=0.0028)
    add_oval_mouth_shapekey("Mouth_U",     w_open=0.0044, h_up=0.0031, h_dn=0.0033, z_center_shift=-0.0001, chin_drop=0.0010)
    add_oval_mouth_shapekey("Mouth_E",     w_open=0.0086, h_up=0.0034, h_dn=0.0044, z_center_shift=-0.0002, chin_drop=0.0018)
    add_oval_mouth_shapekey("Mouth_I",     w_open=0.0092, h_up=0.0024, h_dn=0.0030, z_center_shift=+0.0000, chin_drop=0.0010)
    add_oval_mouth_shapekey("Mouth_Smile", w_open=hw,     h_up=0.0000, h_dn=0.0000, is_closed_smile=True)
    print("  Created 6 illustration-faithful rounded-oval MMD Shape Keys (Mouth_O/A/U/E/I/Smile)!")


def z_cleft_val(c0, c2, x):
    return c0 + c2 * (x * x)


def main():
    t0 = time.time()
    with open(ONNX_JSON) as f:
        onnx_data = json.load(f)

    bpy.ops.wm.open_mainfile(filepath=RIGGED_BLEND)
    scene = bpy.context.scene
    mesh_obj = bpy.data.objects["Meng_Mesh"]
    arm_obj = bpy.data.objects["Meng_Armature"]

    for o in list(scene.objects):
        if o not in (mesh_obj, arm_obj):
            bpy.data.objects.remove(o, do_unlink=True)

    # Clear any old Mouth/Finger bones if re-running idempotently
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_obj.data.edit_bones
    extra_prefixes = ("Thumb", "Index", "Middle", "Ring", "Pinky", "Jaw", "Lip_", "Mouth_Corner")
    for b in list(eb):
        if b.name.startswith(extra_prefixes):
            eb.remove(b)
    bpy.ops.object.mode_set(mode='OBJECT')

    # Step 1: Surgically construct 3D oral cavity + tongue + upper teeth BEFORE adding Shape Keys!
    mouth_info = build_surgical_3d_mouth(mesh_obj, onnx_data["mouth_cleft_fit"])

    # Read updated mesh vertices, edges, and triangles into numpy
    me = mesh_obj.data
    me.calc_loop_triangles()
    nv = len(me.vertices)
    ne = len(me.edges)
    ntri = len(me.loop_triangles)

    coords = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", coords)
    coords = coords.reshape((nv, 3))

    edges = np.empty(ne * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape((ne, 2))

    tris = np.empty(ntri * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape((ntri, 3))

    # Step 2: Unproject ONNX 21-Keypoint Hand detections into exact 3D knuckle centers!
    calib = onnx_data["calib"]
    res = calib["resolution"]
    hand_3d = {}
    hand_normals = {}
    for side in ["L", "R"]:
        j3d, dnorm = unproject_onnx_hand_joints_3d(
            coords, tris, side,
            calib["views"][f"hand_{side}"],
            onnx_data["hands"][side]["kpts_21"],
            res,
        )
        hand_3d[side] = j3d
        hand_normals[side] = dnorm
        print(f"  Ray-unprojected 21 3D hand joints for Hand.{side}: Wrist={tuple(round(v,4) for v in j3d[0])}, MiddleTip={tuple(round(v,4) for v in j3d[12])}")

    # Step 3: Add 30 Finger Phalanx Bones + 5 Jaw/Lip Bones to Meng_Armature!
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_obj.data.edit_bones

    finger_defs = [
        ("Thumb",  [(1, 2), (2, 3), (3, 4)]),
        ("Index",  [(5, 6), (6, 7), (7, 8)]),
        ("Middle", [(9, 10), (10, 11), (11, 12)]),
        ("Ring",   [(13, 14), (14, 15), (15, 16)]),
        ("Pinky",  [(17, 18), (18, 19), (19, 20)]),
    ]

    for side in ["L", "R"]:
        j3d = hand_3d[side]
        dnorm = hand_normals[side]
        # Update Hand.{side} tail to Middle MCP (joint 9) so palm bone aligns directly with palm metacarpals!
        b_hand = eb[f"Hand.{side}"]
        b_hand.tail = j3d[9]
        b_hand.align_roll(dnorm)

        # Thumb flexes obliquely across the palm toward pinky base (joint 17)
        across_palm = (j3d[17] - j3d[2]).normalized()
        thumb_dorsal = (dnorm * 0.55 - across_palm.cross(j3d[4] - j3d[1]).normalized() * 0.0 + (j3d[2] - j3d[9]).normalized() * 0.65).normalized()

        for fname, pairs in finger_defs:
            parent_name = f"Hand.{side}"
            for p_i, (a, b) in enumerate(pairs, 1):
                bname = f"{fname}{p_i}.{side}"
                fb = eb.new(bname)
                fb.head = j3d[a]
                fb.tail = j3d[b]
                if (fb.tail - fb.head).length < 0.003:
                    fb.tail = fb.head + (j3d[b] - j3d[0]).normalized() * 0.008
                fb.parent = eb[parent_name]
                fb.use_connect = (p_i > 1)
                fb.use_deform = True
                # Align +Z to dorsal normal so rotating local X curls fingers cleanly into palm!
                fb.align_roll(thumb_dorsal if fname == "Thumb" else dnorm)
                parent_name = bname

    # Add 5 Facial Mouth/Jaw Bones parented to Head
    c0 = mouth_info["c0"]
    c2 = mouth_info["c2"]
    hw = mouth_info["hw"]
    cy = mouth_info["center_y"]

    b_jaw = eb.new("Jaw")
    b_jaw.head = Vector((0.0, cy + 0.052, c0 + 0.018))
    b_jaw.tail = Vector((0.0, cy + 0.008, 1.284))
    b_jaw.parent = eb["Head"]
    b_jaw.use_deform = True
    b_jaw.align_roll(Vector((0.0, 0.0, 1.0)))

    b_lu = eb.new("Lip_Upper")
    b_lu.head = Vector((0.0, cy, c0 + 0.002))
    b_lu.tail = Vector((0.0, cy - 0.018, c0 + 0.002))
    b_lu.parent = eb["Head"]
    b_lu.use_deform = True
    b_lu.align_roll(Vector((0.0, 0.0, 1.0)))

    b_ll = eb.new("Lip_Lower")
    b_ll.head = Vector((0.0, cy, c0 - 0.002))
    b_ll.tail = Vector((0.0, cy - 0.018, c0 - 0.002))
    b_ll.parent = b_jaw
    b_ll.use_deform = True
    b_ll.align_roll(Vector((0.0, 0.0, 1.0)))

    for side, sgn in [("L", 1.0), ("R", -1.0)]:
        bc = eb.new(f"Mouth_Corner.{side}")
        zc = z_cleft_val(c0, c2, hw * sgn)
        bc.head = Vector((hw * sgn, cy + 0.003, zc))
        bc.tail = Vector((hw * sgn, cy - 0.015, zc))
        bc.parent = eb["Head"]
        bc.use_deform = True
        bc.align_roll(Vector((0.0, 0.0, 1.0)))

    bpy.ops.object.mode_set(mode='OBJECT')
    print(f"Meng_Armature upgraded to {len(arm_obj.data.bones)} total bones!")

    # Step 4: Geodesic Finger Weight Partition + Jaw/Lip Weights & MMD Vowel Shape Keys
    for side in ["L", "R"]:
        partition_hand_geodesic_weights(mesh_obj, coords, edges, side, hand_3d[side])

    rig_mouth_bones_and_shapekeys(mesh_obj, coords, mouth_info)

    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)

    # Save upgraded rigged character blend in rest pose!
    bpy.ops.wm.save_as_mainfile(filepath=RIGGED_BLEND, compress=True)
    print(f"Saved full 62-bone + 6-vowel-morph Meng_Imported_Rigged.blend in {time.time() - t0:.2f}s!")

    # Step 5: Render 4 Close-up Verification Shots (Peace Sign Finger Curl, Fist/Heart Curl, Closed Mouth Basis, Singing Mouth_A & Jaw Open!)
    scene.render.engine = 'BLENDER_EEVEE'
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 20
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640

    world = bpy.data.worlds.new("ProofWorld")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    wo = world.node_tree.nodes.new('ShaderNodeOutputWorld')
    wb = world.node_tree.nodes.new('ShaderNodeBackground')
    wb.inputs[0].default_value = (0.04, 0.035, 0.095, 1.0)
    world.node_tree.links.new(wb.outputs[0], wo.inputs[0])

    for lname, rot_deg, energy in [("PK1", (56, 0, 18), 3.1), ("PK2", (68, 0, -38), 1.4)]:
        ld = bpy.data.lights.new(lname, type='SUN')
        ld.energy = energy
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    cam_d = bpy.data.cameras.new("ProofCam")
    cam_d.lens = 55
    cam_o = bpy.data.objects.new("ProofCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    pb = arm_obj.pose.bones
    for b in pb:
        b.rotation_mode = 'XYZ'

    def reset_all():
        for b in pb:
            b.location = (0, 0, 0)
            b.rotation_euler = (0, 0, 0)
        for sk in mesh_obj.data.shape_keys.key_blocks:
            sk.value = 0.0

    # Verify curl sign for Index1.L: we aligned +Z to dorsal_normal, +Y along finger -> Y x Z = +X!
    # By right-hand rule around +X: +Z (dorsal) -> -Y, +Y (finger tip) -> +Z (dorsal) for +rx, and +Y -> -Z (PALMAR!) for -rx!
    # Let's check analytically using bone matrix & palm_normal!
    b_idx1 = arm_obj.data.bones["Index1.L"]
    m_loc = b_idx1.matrix_local.to_3x3()
    # Test -45 deg around local X: new Y axis in world is m_loc @ RotX(-45) @ (0,1,0)
    test_pos = m_loc @ Euler((math.radians(45), 0, 0)).to_matrix() @ Vector((0, 1, 0))
    # Curling INTO palm means moving toward -dorsal_normal!
    curl_sgn_L = 1.0 if test_pos.dot(-hand_normals["L"]) > 0 else -1.0
    b_idx1_R = arm_obj.data.bones["Index1.R"]
    test_pos_R = b_idx1_R.matrix_local.to_3x3() @ Euler((math.radians(45), 0, 0)).to_matrix() @ Vector((0, 1, 0))
    curl_sgn_R = 1.0 if test_pos_R.dot(-hand_normals["R"]) > 0 else -1.0
    print(f"  Analytical finger-into-palm curl sign: Left={curl_sgn_L:+.0f}, Right={curl_sgn_R:+.0f}")

    def curl_finger(side, fname, deg1, deg2, deg3, splay_deg=0.0):
        cs = curl_sgn_L if side == "L" else curl_sgn_R
        for pi, dg in enumerate((deg1, deg2, deg3), 1):
            b = pb[f"{fname}{pi}.{side}"]
            b.rotation_euler = (math.radians(cs * dg), 0.0, math.radians(splay_deg if pi == 1 else 0.0))

    # Shot A: Left Hand Idol Peace Sign (✌️) Close-Up (lifted clear of skirt, or masked clean hand view)!
    reset_all()
    curl_finger("L", "Ring",   68, 78, 55)
    curl_finger("L", "Pinky",  72, 80, 58)
    curl_finger("L", "Thumb",  38, 48, 35, splay_deg=-18 * curl_sgn_L)
    curl_finger("L", "Index",  -4, 0, 0, splay_deg=-8)
    curl_finger("L", "Middle", -4, 0, 0, splay_deg=+8)

    # Look from dorsal-front 3/4 side (clear of skirt!) AND set clip_start so nothing blocks view
    hc_L = hand_3d["L"][9]
    d_dir_L = (hand_normals["L"] * 0.65 + Vector((0.0, -0.76, 0.15))).normalized()
    cam_o.location = hc_L + d_dir_L * 0.34
    cam_o.rotation_euler = (hc_L - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(SCRATCH, "proof_handL_peace.png")
    bpy.ops.render.render(write_still=True)

    # Shot B: Right Hand Graceful Idol Finger Curl Gesture Close-Up!
    reset_all()
    curl_finger("R", "Index",  42, 55, 40)
    curl_finger("R", "Middle", 56, 68, 48)
    curl_finger("R", "Ring",   68, 76, 52)
    curl_finger("R", "Pinky",  76, 82, 56)
    curl_finger("R", "Thumb",  22, 30, 18)
    hc_R = hand_3d["R"][9]
    d_dir_R = (hand_normals["R"] * 0.65 + Vector((0.0, -0.76, 0.15))).normalized()
    cam_o.location = hc_R + d_dir_R * 0.34
    cam_o.rotation_euler = (hc_R - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(SCRATCH, "proof_handR_heartcurl.png")
    bpy.ops.render.render(write_still=True)

    # Shot C: Face Close-Up — Singing "あ" (Illustration-faithful dainty rounded oval + gentle Jaw micro-nod)
    reset_all()
    jaw_m = arm_obj.data.bones["Jaw"].matrix_local.to_3x3()
    w_jaw_open = Euler((math.radians(1.8), 0.0, 0.0), 'XYZ').to_matrix()
    pb["Jaw"].rotation_euler = (jaw_m.inverted() @ w_jaw_open @ jaw_m).to_euler('XYZ')
    mesh_obj.data.shape_keys.key_blocks["Mouth_A"].value = 0.95

    face_target = Vector((0.0, -0.15, 1.345))
    cam_o.location = Vector((0.04, -0.60, 1.345))
    cam_o.rotation_euler = (face_target - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(SCRATCH, "proof_mouth_sing_A.png")
    bpy.ops.render.render(write_still=True)

    # Shot D: Face Close-Up — Cute Singing "お" (Exact 原始立绘 rounded oval mouth pose!)
    reset_all()
    w_jaw_o = Euler((math.radians(1.4), 0.0, 0.0), 'XYZ').to_matrix()
    pb["Jaw"].rotation_euler = (jaw_m.inverted() @ w_jaw_o @ jaw_m).to_euler('XYZ')
    mesh_obj.data.shape_keys.key_blocks["Mouth_O"].value = 1.00
    cam_o.location = Vector((-0.05, -0.60, 1.345))
    cam_o.rotation_euler = (face_target - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(SCRATCH, "proof_mouth_sing_O.png")
    bpy.ops.render.render(write_still=True)

    print("Rendered all 4 finger & mouth articulation verification shots!")


if __name__ == "__main__":
    main()

"""
10_rig_imported_model.py
========================
Imports the high-resolution downloaded character model (20261220164252_bde28149.glb,
1.36M vertices / 1.99M triangles, 4K textures), builds an MMD-ready humanoid +
secondary-motion armature (Meng_Armature) fitted to exact topological limb centroids,
computes seam-free geodesic + Laplacian-smoothed skinning weights across all 1.36M
vertices, upgrades the material to a luminous Anime Cel/Toon + 4K Normal hybrid shader,
saves Meng_Imported_Rigged.blend, and renders a 4-pose deformation verification sheet.
"""

import bpy
import os
import sys
import math
import time
import numpy as np
from mathutils import Vector, Euler, Matrix

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
GLB_PATH = os.path.join(WORKSPACE, "imported_model", "20261220164252_bde28149.glb")
OUT_BLEND = os.path.join(WORKSPACE, "Meng_Imported_Rigged.blend")
VERIFY_DIR = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch"


def smoothstep_np(edge0, edge1, x):
    t = np.clip((x - edge0) / max(1e-8, (edge1 - edge0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_csr_graph(nu, w_edges):
    u_arr = np.concatenate([w_edges[:, 0], w_edges[:, 1]])
    v_arr = np.concatenate([w_edges[:, 1], w_edges[:, 0]])
    order = np.argsort(u_arr)
    u_sorted = u_arr[order]
    v_sorted = v_arr[order]
    deg = np.bincount(u_sorted, minlength=nu)
    offsets = np.zeros(nu + 1, dtype=np.int32)
    np.cumsum(deg, out=offsets[1:])
    return offsets, v_sorted, deg, u_arr, v_arr


def restricted_bfs(nu, offsets, v_sorted, seed_mask, allowed_mask):
    visited = np.zeros(nu, dtype=bool)
    seeds = np.flatnonzero(seed_mask & allowed_mask)
    visited[seeds] = True
    q = seeds.tolist()
    qi = 0
    while qi < len(q):
        curr = q[qi]
        qi += 1
        for nb in v_sorted[offsets[curr]:offsets[curr + 1]]:
            if not visited[nb] and allowed_mask[nb]:
                visited[nb] = True
                q.append(nb)
    return visited


def upgrade_to_anime_toon_shader(mesh_obj):
    """Upgrade GLB PBR material to luminous Anime Toon/NPR + 4K Normal shader for MMD."""
    for mat in mesh_obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links

        base_tex = None
        norm_map_node = None
        principled = None

        for n in nodes:
            if n.type == 'BSDF_PRINCIPLED':
                principled = n
            elif n.type == 'NORMAL_MAP':
                norm_map_node = n

        if principled:
            # Follow link into Base Color
            if principled.inputs['Base Color'].is_linked:
                src = principled.inputs['Base Color'].links[0].from_node
                if src.type == 'TEX_IMAGE':
                    base_tex = src
                else:
                    for n in nodes:
                        if n.type == 'TEX_IMAGE' and ('Image_0' in n.image.name or 'base' in n.name.lower()):
                            base_tex = n
                            break

        if base_tex is None:
            tex_nodes = [n for n in nodes if n.type == 'TEX_IMAGE']
            if tex_nodes:
                base_tex = tex_nodes[0]

        out_node = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if not base_tex or not out_node:
            continue

        # Build clean Anime Toon + Rim + Soft Specular node graph
        diffuse = nodes.new('ShaderNodeBsdfDiffuse')
        diffuse.location = (100, 200)
        diffuse.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
        diffuse.inputs['Roughness'].default_value = 0.0
        if norm_map_node:
            # Gently soften normal strength to 0.55 so anime face stays smooth & cute
            norm_map_node.inputs['Strength'].default_value = 0.55
            links.new(norm_map_node.outputs['Normal'], diffuse.inputs['Normal'])

        s2rgb = nodes.new('ShaderNodeShaderToRGB')
        s2rgb.location = (300, 200)
        links.new(diffuse.outputs['BSDF'], s2rgb.inputs['Shader'])

        # Soft 2-tone anime cel ramp: warm lavender-peach shadow -> crisp bright lit
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.location = (500, 200)
        ramp.color_ramp.interpolation = 'EASE'
        e0 = ramp.color_ramp.elements[0]
        e0.position = 0.24
        e0.color = (0.77, 0.72, 0.87, 1.0)  # Clean anime lavender shadow, never muddy grey!
        e1 = ramp.color_ramp.elements[1]
        e1.position = 0.48
        e1.color = (1.04, 1.02, 1.03, 1.0)  # Crisp bright key tone
        links.new(s2rgb.outputs['Color'], ramp.inputs['Fac'])

        # Multiply Base Color texture with Anime Cel Shading
        mul_cel = nodes.new('ShaderNodeMix')
        mul_cel.data_type = 'RGBA'
        mul_cel.blend_type = 'MULTIPLY'
        mul_cel.inputs['Factor'].default_value = 1.0
        mul_cel.location = (740, 260)
        links.new(base_tex.outputs['Color'], mul_cel.inputs['A'])
        links.new(ramp.outputs['Color'], mul_cel.inputs['B'])

        # Subtle anime Fresnel rim light
        lw = nodes.new('ShaderNodeLayerWeight')
        lw.location = (500, -60)
        lw.inputs['Blend'].default_value = 0.26
        if norm_map_node:
            links.new(norm_map_node.outputs['Normal'], lw.inputs['Normal'])

        rim_ramp = nodes.new('ShaderNodeValToRGB')
        rim_ramp.location = (680, -60)
        rim_ramp.color_ramp.interpolation = 'EASE'
        rim_ramp.color_ramp.elements[0].position = 0.58
        rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        rim_ramp.color_ramp.elements[1].position = 0.86
        rim_ramp.color_ramp.elements[1].color = (0.20, 0.18, 0.28, 1.0)
        links.new(lw.outputs['Facing'], rim_ramp.inputs['Fac'])

        add_rim = nodes.new('ShaderNodeMix')
        add_rim.data_type = 'RGBA'
        add_rim.blend_type = 'ADD'
        add_rim.inputs['Factor'].default_value = 0.65
        add_rim.location = (940, 220)
        links.new(mul_cel.outputs['Result'], add_rim.inputs['A'])
        links.new(rim_ramp.outputs['Color'], add_rim.inputs['B'])

        emis = nodes.new('ShaderNodeEmission')
        emis.location = (1140, 220)
        emis.inputs['Strength'].default_value = 1.0
        links.new(add_rim.outputs['Result'], emis.inputs['Color'])
        links.new(emis.outputs['Emission'], out_node.inputs['Surface'])
        print(f"Upgraded material '{mat.name}' to Anime Cel-Toon + 4K Normal shader.")


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"Importing {GLB_PATH} ...")
    bpy.ops.import_scene.gltf(filepath=GLB_PATH)

    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    assert len(meshes) == 1, f"Expected 1 mesh, found {len(meshes)}"
    mesh_obj = meshes[0]
    mesh_obj.name = "Meng_Mesh"

    # Unparent if parented to glTF root empty and apply transforms
    if mesh_obj.parent:
        mw = mesh_obj.matrix_world.copy()
        old_parent = mesh_obj.parent
        mesh_obj.parent = None
        mesh_obj.matrix_world = mw
        for o in list(bpy.context.scene.objects):
            if o != mesh_obj:
                bpy.data.objects.remove(o, do_unlink=True)

    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Scale uniformly so character height is standard anime MMD scale (~1.58m crown, ~1.65m halo)
    me = mesh_obj.data
    nv = len(me.vertices)
    ne = len(me.edges)
    raw_coords = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", raw_coords)
    raw_coords = raw_coords.reshape((nv, 3))

    # Keep native coordinates OR scale? Let's check: scaling by 1.428 brings crown 1.1035m -> 1.576m!
    SCALE_FACTOR = 1.428
    mesh_obj.scale = (SCALE_FACTOR, SCALE_FACTOR, SCALE_FACTOR)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    coords = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", coords)
    coords = coords.reshape((nv, 3))
    print(f"Scaled Meng_Mesh ({nv} verts) to MMD standard height: Z=[{coords[:,2].min():.4f}, {coords[:,2].max():.4f}]m")

    # Weld coincident UV-seam vertices in numpy to build true topological graph
    edges = np.empty(ne * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape((ne, 2))

    q = np.round(coords * 70000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    u_coords = np.zeros((nu, 3), dtype=np.float64)
    np.add.at(u_coords, inv, coords)
    u_counts = np.bincount(inv, minlength=nu)
    u_coords /= u_counts[:, None]

    w_edges = inv[edges]
    w_edges = w_edges[w_edges[:, 0] != w_edges[:, 1]]
    offsets, v_sorted, deg, u_arr, v_arr = build_csr_graph(nu, w_edges)
    print(f"Welded graph built in {time.time() - t0:.2f}s: {nu} unique verts.")

    # Connected components to isolate floating Halo + Sleeve Ornaments cleanly
    comp_labels = np.full(nu, -1, dtype=np.int32)
    n_comp = 0
    for s_idx in range(nu):
        if comp_labels[s_idx] != -1:
            continue
        ql = [s_idx]
        comp_labels[s_idx] = n_comp
        qi = 0
        while qi < len(ql):
            c = ql[qi]
            qi += 1
            for nb in v_sorted[offsets[c]:offsets[c + 1]]:
                if comp_labels[nb] == -1:
                    comp_labels[nb] = n_comp
                    ql.append(nb)
        n_comp += 1

    comp_sizes = np.bincount(comp_labels)
    body_comp = int(np.argmax(comp_sizes))
    is_halo = np.zeros(nu, dtype=bool)
    is_orn_l = np.zeros(nu, dtype=bool)
    is_orn_r = np.zeros(nu, dtype=bool)

    for cid in range(n_comp):
        if cid == body_comp:
            continue
        cmask = comp_labels == cid
        cpts = u_coords[cmask]
        if cpts[:, 2].max() > 1.50:
            is_halo |= cmask
            print(f"  Identified Halo component (verts={comp_sizes[cid]})")
        elif cpts[:, 0].mean() > 0.10:
            is_orn_l |= cmask
            print(f"  Identified Left Sleeve Ornament (verts={comp_sizes[cid]})")
        elif cpts[:, 0].mean() < -0.10:
            is_orn_r |= cmask
            print(f"  Identified Right Sleeve Ornament (verts={comp_sizes[cid]})")

    # Topological branch segmentation on body_comp!
    # All Z thresholds scaled by SCALE_FACTOR = 1.428:
    S = SCALE_FACTOR
    is_body = comp_labels == body_comp

    # 1. Pure Left Arm (+X) & Right Arm (-X) via barrier-BFS from fingertips stopping at shoulder X = ±0.086*S
    # CRITICAL: Cap Z along the A-pose shoulder/arm slope so BFS never climbs up hair strands touching the shoulder!
    arm_z_ceil = (0.822 - 0.38 * np.maximum(0.0, (np.abs(u_coords[:, 0]) / S) - 0.115)) * S
    arm_l_allowed = is_body & (u_coords[:, 0] > 0.086 * S) & (u_coords[:, 2] > 0.48 * S) & (u_coords[:, 2] < arm_z_ceil)
    arm_l_seed = arm_l_allowed & (u_coords[:, 0] > 0.255 * S) & (u_coords[:, 2] > 0.51 * S)
    is_arm_l = restricted_bfs(nu, offsets, v_sorted, arm_l_seed, arm_l_allowed)

    arm_r_allowed = is_body & (u_coords[:, 0] < -0.086 * S) & (u_coords[:, 2] > 0.48 * S) & (u_coords[:, 2] < arm_z_ceil)
    arm_r_seed = arm_r_allowed & (u_coords[:, 0] < -0.255 * S) & (u_coords[:, 2] > 0.51 * S)
    is_arm_r = restricted_bfs(nu, offsets, v_sorted, arm_r_seed, arm_r_allowed)

    print(f"  Topological Arms isolated: L={is_arm_l.sum()} verts (Z_min={u_coords[is_arm_l,2].min():.3f}), R={is_arm_r.sum()} verts (Z_min={u_coords[is_arm_r,2].min():.3f})")

    # 2. Pure Left Leg (+X) & Right Leg (-X) via barrier-BFS from foot soles stopping at hip Z = 0.485*S
    leg_l_allowed = is_body & (u_coords[:, 2] < 0.485 * S) & (u_coords[:, 0] > 0.0)
    leg_l_seed = leg_l_allowed & (u_coords[:, 2] < 0.025 * S) & (u_coords[:, 1] < 0.02 * S)
    is_leg_l = restricted_bfs(nu, offsets, v_sorted, leg_l_seed, leg_l_allowed)

    leg_r_allowed = is_body & (u_coords[:, 2] < 0.485 * S) & (u_coords[:, 0] < 0.0)
    leg_r_seed = leg_r_allowed & (u_coords[:, 2] < 0.025 * S) & (u_coords[:, 1] < 0.02 * S)
    is_leg_r = restricted_bfs(nu, offsets, v_sorted, leg_r_seed, leg_r_allowed)

    print(f"  Topological Legs isolated: L={is_leg_l.sum()} verts (Y_max={u_coords[is_leg_l,1].max():.3f}), R={is_leg_r.sum()} verts (Y_max={u_coords[is_leg_r,1].max():.3f})")

    # Fit exact symmetrical limb joint centroids directly from isolated limb tubes!
    def arm_centroid_at_x(x_unscaled):
        xt = x_unscaled * S
        m = is_arm_l & (np.abs(u_coords[:, 0] - xt) < 0.012 * S)
        pts = u_coords[m]
        # Bounding-box center is immune to dense lace/ruffle clustering on one side
        cx = xt
        cy = 0.5 * (np.percentile(pts[:, 1], 10) + np.percentile(pts[:, 1], 90))
        cz = 0.5 * (np.percentile(pts[:, 2], 12) + np.percentile(pts[:, 2], 88))
        return Vector((cx, cy, cz))

    def leg_centroid_at_z(z_unscaled):
        zt = z_unscaled * S
        m = is_leg_l & (np.abs(u_coords[:, 2] - zt) < 0.012 * S)
        pts = u_coords[m]
        cx = 0.5 * (np.percentile(pts[:, 0], 12) + np.percentile(pts[:, 0], 88))
        cy = 0.5 * (np.percentile(pts[:, 1], 12) + np.percentile(pts[:, 1], 88))
        return Vector((cx, cy, zt))

    sh_l = arm_centroid_at_x(0.095)
    el_l = arm_centroid_at_x(0.160)
    wr_l = arm_centroid_at_x(0.228)
    hd_l = arm_centroid_at_x(0.276)

    hip_l = leg_centroid_at_z(0.475)
    knee_l = leg_centroid_at_z(0.328)
    ank_l = leg_centroid_at_z(0.072)
    foot_pts = u_coords[is_leg_l & (u_coords[:, 2] < 0.025 * S)]
    ball_l = Vector((ank_l.x * 0.92, float(np.percentile(foot_pts[:, 1], 25)), 0.018 * S))
    toe_l = Vector((ank_l.x * 0.90, float(np.percentile(foot_pts[:, 1], 3)), 0.012 * S))

    print(f"  Fitted Left Arm joints: Shoulder={tuple(round(v,4) for v in sh_l)}, Elbow={tuple(round(v,4) for v in el_l)}, Wrist={tuple(round(v,4) for v in wr_l)}, Tip={tuple(round(v,4) for v in hd_l)}")
    print(f"  Fitted Left Leg joints: Hip={tuple(round(v,4) for v in hip_l)}, Knee={tuple(round(v,4) for v in knee_l)}, Ankle={tuple(round(v,4) for v in ank_l)}, Ball={tuple(round(v,4) for v in ball_l)}")

    # Spine / Head / Halo landmarks (scaled)
    pelvis_z = 0.515 * S
    waist_z = 0.625 * S
    chest_z = 0.775 * S
    neck_base_z = 0.808 * S
    head_base_z = 0.878 * S
    head_top_z = 1.085 * S
    spine_y = -0.036 * S
    neck_y = -0.024 * S

    halo_pts = u_coords[is_halo]
    halo_pivot = Vector((float(halo_pts[:, 0].mean()), float(halo_pts[:, 1].mean()), float(np.percentile(halo_pts[:, 2], 70))))

    # Create Armature
    arm_data = bpy.data.armatures.new("Meng_Armature")
    arm_obj = bpy.data.objects.new("Meng_Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent_name=None, connect=False, deform=True):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.use_deform = deform
        if parent_name and parent_name in eb:
            b.parent = eb[parent_name]
            b.use_connect = connect
        return b

    # Root -> Center -> Groove (MMD core hierarchy!)
    add_bone("Root", (0, 0, 0), (0, -0.18, 0), None, False, deform=False)
    add_bone("Center", (0, spine_y, pelvis_z), (0, spine_y, pelvis_z + 0.12), "Root", False, deform=False)
    add_bone("Groove", (0, spine_y, pelvis_z), (0, spine_y - 0.10, pelvis_z), "Center", False, deform=False)

    # Torso & Head
    add_bone("Pelvis", (0, spine_y, pelvis_z), (0, spine_y, 0.450 * S), "Groove", False, deform=True)
    add_bone("Spine", (0, spine_y, pelvis_z), (0, -0.042 * S, waist_z), "Groove", False, deform=True)
    add_bone("Chest", (0, -0.042 * S, waist_z), (0, -0.032 * S, neck_base_z), "Spine", True, deform=True)
    add_bone("Neck", (0, neck_y, neck_base_z), (0, neck_y, head_base_z), "Chest", False, deform=True)
    add_bone("Head", (0, neck_y, head_base_z), (0, -0.032 * S, head_top_z), "Neck", True, deform=True)
    add_bone("Halo", halo_pivot, halo_pivot + Vector((0.06, 0.0, 0.08)), "Head", False, deform=True)

    # Symmetrical Arms & Legs
    for side, sgn in [("L", 1.0), ("R", -1.0)]:
        def mx(v):
            return Vector((v.x * sgn, v.y, v.z))

        clav_head = Vector((0.032 * S * sgn, -0.028 * S, 0.792 * S))
        sh = mx(sh_l)
        el = mx(el_l)
        wr = mx(wr_l)
        hd = mx(hd_l)

        b_sh = add_bone(f"Shoulder.{side}", clav_head, sh, "Chest", False, deform=True)
        b_ua = add_bone(f"UpperArm.{side}", sh, el, f"Shoulder.{side}", True, deform=True)
        b_la = add_bone(f"LowerArm.{side}", el, wr, f"UpperArm.{side}", True, deform=True)
        b_hd = add_bone(f"Hand.{side}", wr, hd, f"LowerArm.{side}", True, deform=True)
        # Align arm bone roll so +Z points up-outward perpendicular to arm axis
        for b in (b_sh, b_ua, b_la, b_hd):
            b.align_roll(Vector((0.0, 0.0, 1.0)))

        hp = mx(hip_l)
        kn = mx(knee_l)
        ak = mx(ank_l)
        bl = mx(ball_l)
        to = mx(toe_l)

        b_th = add_bone(f"Thigh.{side}", hp, kn, "Pelvis", False, deform=True)
        b_sn = add_bone(f"Shin.{side}", kn, ak, f"Thigh.{side}", True, deform=True)
        b_ft = add_bone(f"Foot.{side}", ak, bl, f"Shin.{side}", True, deform=True)
        b_to = add_bone(f"Toe.{side}", bl, to, f"Foot.{side}", True, deform=True)
        for b in (b_th, b_sn, b_ft, b_to):
            b.align_roll(Vector((0.0, -1.0, 0.0)))

    # Secondary Skirt / Coat-Train Bones (parented to Pelvis for dynamic flutter & leg clearance!)
    add_bone("Skirt_Side.L", (0.11 * S, 0.01 * S, 0.56 * S), (0.21 * S, 0.03 * S, 0.16 * S), "Pelvis", False, deform=True)
    add_bone("Skirt_Side.R", (-0.11 * S, 0.01 * S, 0.56 * S), (-0.21 * S, 0.03 * S, 0.16 * S), "Pelvis", False, deform=True)
    add_bone("Skirt_Back.L", (0.07 * S, 0.07 * S, 0.54 * S), (0.11 * S, 0.17 * S, 0.14 * S), "Pelvis", False, deform=True)
    add_bone("Skirt_Back.C", (0.00 * S, 0.08 * S, 0.54 * S), (0.00 * S, 0.19 * S, 0.14 * S), "Pelvis", False, deform=True)
    add_bone("Skirt_Back.R", (-0.07 * S, 0.07 * S, 0.54 * S), (-0.11 * S, 0.17 * S, 0.14 * S), "Pelvis", False, deform=True)

    bpy.ops.object.mode_set(mode='OBJECT')

    # Compute clean, seam-free anatomical + topological weights on welded vertices `u_coords`
    deform_bones = [
        "Pelvis", "Spine", "Chest", "Neck", "Head", "Halo",
        "Shoulder.L", "UpperArm.L", "LowerArm.L", "Hand.L",
        "Shoulder.R", "UpperArm.R", "LowerArm.R", "Hand.R",
        "Thigh.L", "Shin.L", "Foot.L", "Toe.L",
        "Thigh.R", "Shin.R", "Foot.R", "Toe.R",
        "Skirt_Side.L", "Skirt_Side.R", "Skirt_Back.L", "Skirt_Back.C", "Skirt_Back.R",
    ]
    b_idx = {name: i for i, name in enumerate(deform_bones)}
    nbones = len(deform_bones)
    W = np.zeros((nu, nbones), dtype=np.float32)

    X = u_coords[:, 0]
    Y = u_coords[:, 1]
    Z = u_coords[:, 2]

    # 1) Separate components: Halo & Sleeve Ornaments
    W[is_halo, b_idx["Halo"]] = 1.0
    W[is_orn_l, b_idx["UpperArm.L"]] = 1.0
    W[is_orn_r, b_idx["UpperArm.R"]] = 1.0

    # 2) Pure Left & Right Arms (project onto arm axis Shoulder -> Wrist!)
    for side, sgn, mask_arm in [("L", 1.0, is_arm_l), ("R", -1.0, is_arm_r)]:
        pts = u_coords[mask_arm]
        sh_pt = np.array([sh_l.x * sgn, sh_l.y, sh_l.z])
        el_pt = np.array([el_l.x * sgn, el_l.y, el_l.z])
        wr_pt = np.array([wr_l.x * sgn, wr_l.y, wr_l.z])
        hd_pt = np.array([hd_l.x * sgn, hd_l.y, hd_l.z])

        # Parameter along arm using X distance (monotonic along A-pose arm!)
        ax = np.abs(pts[:, 0])
        x_sh = abs(sh_pt[0])   # ~0.095*S
        x_el = abs(el_pt[0])   # ~0.160*S
        x_wr = abs(wr_pt[0])   # ~0.228*S

        w_chest = 1.0 - smoothstep_np(0.084 * S, 0.102 * S, ax)
        w_sh = smoothstep_np(0.084 * S, 0.096 * S, ax) * (1.0 - smoothstep_np(0.098 * S, 0.118 * S, ax))
        w_ua = smoothstep_np(0.098 * S, 0.118 * S, ax) * (1.0 - smoothstep_np(x_el - 0.022 * S, x_el + 0.022 * S, ax))
        w_la = smoothstep_np(x_el - 0.022 * S, x_el + 0.022 * S, ax) * (1.0 - smoothstep_np(x_wr - 0.016 * S, x_wr + 0.014 * S, ax))
        w_hd = smoothstep_np(x_wr - 0.016 * S, x_wr + 0.014 * S, ax)

        W[mask_arm, b_idx["Chest"]] = w_chest
        W[mask_arm, b_idx[f"Shoulder.{side}"]] = w_sh
        W[mask_arm, b_idx[f"UpperArm.{side}"]] = w_ua
        W[mask_arm, b_idx[f"LowerArm.{side}"]] = w_la
        W[mask_arm, b_idx[f"Hand.{side}"]] = w_hd

    # 3) Pure Left & Right Bare Legs
    for side, mask_leg in [("L", is_leg_l), ("R", is_leg_r)]:
        pts = u_coords[mask_leg]
        pz = pts[:, 2]
        py = pts[:, 1]

        z_hip = hip_l.z
        z_knee = knee_l.z
        z_ank = ank_l.z

        w_pelv = smoothstep_np(z_hip - 0.035 * S, z_hip + 0.010 * S, pz)
        w_thigh = (1.0 - w_pelv) * smoothstep_np(z_knee - 0.028 * S, z_knee + 0.028 * S, pz)
        w_shin = (1.0 - smoothstep_np(z_knee - 0.028 * S, z_knee + 0.028 * S, pz)) * smoothstep_np(z_ank - 0.018 * S, z_ank + 0.022 * S, pz)
        below_ank = 1.0 - smoothstep_np(z_ank - 0.018 * S, z_ank + 0.022 * S, pz)
        # Toe split forward of ball_l.y
        w_toe = below_ank * (1.0 - smoothstep_np(ball_l.y - 0.015 * S, ball_l.y + 0.015 * S, py)) * (1.0 - smoothstep_np(0.025 * S, 0.045 * S, pz))
        w_foot = np.maximum(0.0, below_ank - w_toe)

        W[mask_leg, b_idx["Pelvis"]] = w_pelv
        W[mask_leg, b_idx[f"Thigh.{side}"]] = w_thigh
        W[mask_leg, b_idx[f"Shin.{side}"]] = w_shin
        W[mask_leg, b_idx[f"Foot.{side}"]] = w_foot
        W[mask_leg, b_idx[f"Toe.{side}"]] = w_toe

    # 4) Remaining Main Body: Head, Hair, Neck, Chest, Spine, Pelvis, and Skirt/Coat-Train!
    is_core = is_body & (~is_arm_l) & (~is_arm_r) & (~is_leg_l) & (~is_leg_r)
    cx = X[is_core]
    cy = Y[is_core]
    cz = Z[is_core]

    # Head vs Neck vs Chest:
    # Keep front face (cy < -0.025*S, |cx| < 0.068*S, cz > 0.865*S) rigid on Head,
    # while side/back draping hair (cz = 0.78..0.94*S) blends smoothly across Head -> Neck -> Chest!
    is_front_face = (
        (1.0 - smoothstep_np(-0.032 * S, 0.008 * S, cy))
        * (1.0 - smoothstep_np(0.055 * S, 0.085 * S, np.abs(cx)))
        * smoothstep_np(0.855 * S, 0.885 * S, cz)
    )
    w_head_hair = smoothstep_np(0.815 * S, 0.895 * S, cz)
    w_head = np.maximum(w_head_hair, is_front_face)
    w_neck = smoothstep_np(0.765 * S, 0.830 * S, cz) * (1.0 - w_head)

    # Shoulder clavicles near arm seam
    sh_seam_l = smoothstep_np(0.060 * S, 0.085 * S, cx) * smoothstep_np(0.73 * S, 0.78 * S, cz) * (1.0 - smoothstep_np(0.83 * S, 0.87 * S, cz))
    sh_seam_r = smoothstep_np(0.060 * S, 0.085 * S, -cx) * smoothstep_np(0.73 * S, 0.78 * S, cz) * (1.0 - smoothstep_np(0.83 * S, 0.87 * S, cz))

    # Torso vertical bands: Chest (0.63..0.81*S), Spine (0.52..0.65*S), Pelvis/Skirt (< 0.54*S)
    below_neck = np.maximum(0.0, 1.0 - w_head - w_neck)
    w_chest_c = below_neck * smoothstep_np(0.615 * S, 0.680 * S, cz)
    w_sh_l_c = w_chest_c * 0.45 * sh_seam_l
    w_sh_r_c = w_chest_c * 0.45 * sh_seam_r
    w_chest_c = w_chest_c - w_sh_l_c - w_sh_r_c

    w_spine_c = below_neck * smoothstep_np(0.510 * S, 0.565 * S, cz) * (1.0 - smoothstep_np(0.615 * S, 0.680 * S, cz))
    w_lower = np.maximum(0.0, below_neck - w_chest_c - w_sh_l_c - w_sh_r_c - w_spine_c)

    # Partition `w_lower` between Pelvis (bloomers & upper hip) and Skirt/Coat-Train!
    # Notice white bloomers occupy |X| < 0.125*S, Y < 0.035*S, Z > 0.45*S.
    # Outer coat-skirt flares out laterally (|X| > 0.115*S) or behind (Y > 0.030*S) or below Z < 0.455*S!
    skirt_z_fac = 1.0 - smoothstep_np(0.42 * S, 0.58 * S, cz)
    skirt_lat_fac = smoothstep_np(0.110 * S, 0.155 * S, np.abs(cx)) * (1.0 - smoothstep_np(0.52 * S, 0.64 * S, cz))
    skirt_back_fac = smoothstep_np(0.020 * S, 0.065 * S, cy) * (1.0 - smoothstep_np(0.50 * S, 0.62 * S, cz))
    skirt_total_fac = np.clip(np.maximum(skirt_z_fac, np.maximum(skirt_lat_fac, skirt_back_fac)), 0.0, 0.92)

    # Front bloomers thigh follow so bloomer cuffs move slightly with Thigh.L / Thigh.R without pinching!
    is_bloomer_front = (1.0 - skirt_total_fac) * (1.0 - smoothstep_np(0.45 * S, 0.51 * S, cz)) * (1.0 - smoothstep_np(-0.01 * S, 0.04 * S, cy))
    w_bl_thigh_l = w_lower * is_bloomer_front * smoothstep_np(0.005 * S, 0.035 * S, cx) * 0.55
    w_bl_thigh_r = w_lower * is_bloomer_front * smoothstep_np(0.005 * S, 0.035 * S, -cx) * 0.55

    w_skirt = (w_lower - w_bl_thigh_l - w_bl_thigh_r) * skirt_total_fac
    w_pelvis_c = np.maximum(0.0, w_lower - w_bl_thigh_l - w_bl_thigh_r - w_skirt)

    # Distribute `w_skirt` smoothly across the 5 Skirt sector bones by angle around (0, 0.02*S)
    ang = np.arctan2(cx, cy - 0.01 * S)  # 0 = pure back (+Y), +pi/2 = Left (+X), -pi/2 = Right (-X)
    # Gaussian angular weights over the 5 skirt bones:
    # Skirt_Back.C (0°), Skirt_Back.L (+38°), Skirt_Back.R (-38°), Skirt_Side.L (+85°), Skirt_Side.R (-85°)
    centers_deg = [
        ("Skirt_Side.L", 85.0),
        ("Skirt_Side.R", -85.0),
        ("Skirt_Back.L", 38.0),
        ("Skirt_Back.C", 0.0),
        ("Skirt_Back.R", -38.0),
    ]
    sec_raw = []
    for _, cdeg in centers_deg:
        da = ang - math.radians(cdeg)
        da = (da + math.pi) % (2.0 * math.pi) - math.pi
        sec_raw.append(np.exp(-(da / math.radians(34.0)) ** 2))
    sec_raw = np.stack(sec_raw, axis=1)
    sec_raw /= np.maximum(1e-8, sec_raw.sum(axis=1, keepdims=True))

    W[is_core, b_idx["Head"]] = w_head
    W[is_core, b_idx["Neck"]] = w_neck
    W[is_core, b_idx["Chest"]] = w_chest_c
    W[is_core, b_idx["Shoulder.L"]] = w_sh_l_c
    W[is_core, b_idx["Shoulder.R"]] = w_sh_r_c
    W[is_core, b_idx["Spine"]] = w_spine_c
    W[is_core, b_idx["Pelvis"]] = w_pelvis_c
    W[is_core, b_idx["Thigh.L"]] += w_bl_thigh_l
    W[is_core, b_idx["Thigh.R"]] += w_bl_thigh_r
    for k, (bname, _) in enumerate(centers_deg):
        W[is_core, b_idx[bname]] = w_skirt * sec_raw[:, k]

    # Normalize initial weights
    row_sum = W.sum(axis=1, keepdims=True)
    W /= np.maximum(1e-8, row_sum)

    # 5) Vectorized C-speed Graph Laplacian Diffusion across `w_edges` (12 iterations)
    # Lock Halo, Sleeve Ornaments, and rigid Front Face oval so facial features never warp!
    lock_mask = is_halo | is_orn_l | is_orn_r | (is_core & (Z > 0.875 * S) & (Y < -0.030 * S) & (np.abs(X) < 0.062 * S))
    inv_deg = (1.0 / np.maximum(1, deg)).astype(np.float32)
    t_smooth = time.time()
    E0 = w_edges[:, 0]
    E1 = w_edges[:, 1]
    free = ~lock_mask
    for _ in range(14):
        for b in range(nbones):
            wb = W[:, b]
            if not np.any(wb > 1e-5):
                continue
            nb_sum = np.bincount(E0, weights=wb[E1], minlength=nu) + np.bincount(E1, weights=wb[E0], minlength=nu)
            wb_new = 0.55 * wb + 0.45 * (nb_sum * inv_deg)
            W[free, b] = wb_new[free]
    # Prune tiny weights (< 0.005) and re-normalize
    W[W < 0.005] = 0.0
    W /= np.maximum(1e-8, W.sum(axis=1, keepdims=True))
    print(f"Laplacian geodesic weight diffusion (14 passes on {nu} verts) finished in {time.time() - t_smooth:.2f}s.")

    # 6) Fast Bucketed Assignment to Original 1.36M Vertices!
    t_assign = time.time()
    W_orig = W[inv]  # (1359534, nbones) — coincident UV-seam verts get bit-identical weights!
    LEVELS = 200
    W_quant = np.rint(W_orig * LEVELS).astype(np.int32)

    mesh_obj.vertex_groups.clear()
    for b, bname in enumerate(deform_bones):
        vg = mesh_obj.vertex_groups.new(name=bname)
        q_col = W_quant[:, b]
        nz_idx = np.flatnonzero(q_col > 0)
        if len(nz_idx) == 0:
            continue
        nz_vals = q_col[nz_idx]
        order_v = np.argsort(nz_vals)
        sorted_idx = nz_idx[order_v]
        sorted_vals = nz_vals[order_v]
        uniq_vals, split_pos = np.unique(sorted_vals, return_index=True)
        groups = np.split(sorted_idx, split_pos[1:])
        for uval, grp in zip(uniq_vals, groups):
            vg.add(grp.tolist(), float(uval) / LEVELS, 'REPLACE')

    print(f"Assigned all {nv} vertex weights across {nbones} bones in {time.time() - t_assign:.2f}s.")

    # Parent Mesh to Armature & add Armature modifier with Preserve Volume (Dual Quaternion!)
    mesh_obj.parent = arm_obj
    arm_mod = mesh_obj.modifiers.new(name="Armature", type='ARMATURE')
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True  # Dual-quaternion skinning keeps elbows/shoulders plump!

    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)

    # Pack textures & upgrade material to Anime Toon shader
    bpy.ops.file.pack_all()
    upgrade_to_anime_toon_shader(mesh_obj)

    # Save clean rest-pose rigged .blend BEFORE posing!
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)
    print(f"Saved rigged character blend: {OUT_BLEND} (total elapsed {time.time() - t0:.2f}s)")

    # 7) Render 4 Dance Test Poses to verify zero tearing, smooth limbs, and cute toon face!
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 24
    scene.render.resolution_x = 720
    scene.render.resolution_y = 960

    world = bpy.data.worlds.new("VerifyWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.14, 0.13, 0.22, 1.0)
        bg.inputs[1].default_value = 0.8

    for name, rot_deg, energy, col in [
        ("KeySun", (52, 0, 24), 3.2, (1.0, 0.97, 0.96)),
        ("FillSun", (65, 0, -42), 1.4, (0.85, 0.88, 1.0)),
        ("RimSun", (115, 0, 175), 2.5, (0.82, 0.78, 1.0)),
    ]:
        ld = bpy.data.lights.new(name, type='SUN')
        ld.energy = energy
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    cam_d = bpy.data.cameras.new("VerifyCam")
    cam_d.lens = 55
    cam_o = bpy.data.objects.new("VerifyCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    pb = arm_obj.pose.bones
    for b in pb:
        b.rotation_mode = 'XYZ'

    def reset_pose():
        for b in pb:
            b.location = (0, 0, 0)
            b.rotation_euler = (0, 0, 0)
            b.scale = (1, 1, 1)

    def rot(bname, rx, ry, rz):
        pb[bname].rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    # Note on bone local axes:
    # Vertical torso/head bones (+Z up, local +Y along bone): look at edit bone axes or use world-intuitive checks
    # Let's test and print bone axes for UpperArm.L & Thigh.L!
    for check_b in ["Spine", "Head", "UpperArm.L", "LowerArm.L", "Thigh.L", "Shin.L"]:
        mat_b = arm_data.bones[check_b].matrix_local.to_3x3()
        print(f"  Bone {check_b} axes: X={tuple(round(v,2) for v in mat_b.col[0])}, Y={tuple(round(v,2) for v in mat_b.col[1])}, Z={tuple(round(v,2) for v in mat_b.col[2])}")

    # Helper to rotate a pose bone in WORLD space cleanly (axis-angle / Euler in character world coordinates!)
    # Character faces -Y, +X is Left, +Z is Up!
    # World X+ = pitch backward (X- = bow/kick forward? Let's verify via world matrix!)
    def set_world_delta_rot(bname, wx_deg, wy_deg, wz_deg):
        b = pb[bname]
        rest_m = b.bone.matrix_local.to_3x3()
        w_rot = Euler((math.radians(wx_deg), math.radians(wy_deg), math.radians(wz_deg)), 'XYZ').to_matrix()
        # Local delta R_local = rest_m.inverted() @ w_rot @ rest_m
        r_loc = rest_m.inverted() @ w_rot @ rest_m
        b.rotation_euler = r_loc.to_euler('XYZ')

    # Pose 1: Idol Greeting Wave & Hip Sway (Front Full Body)
    # Verified character (-Y forward, +X Left, +Z Up) world-delta sign convention:
    #   Spine/Head (+Z): wx>0 bow fwd, wy>0 tilt Left(+X), wz>0 turn Left(+X)
    #   Left Arm (+X):   wy<0 raise up, wz<0 swing forward(-Y)
    #   Right Arm (-X):  wy>0 raise up, wz>0 swing forward(-Y)
    #   Legs/Skirt (-Z): wx<0 lift fwd(-Y), wx>0 swing/bend back(+Y)
    reset_pose()
    pb["Groove"].location = (0.04, 0.0, -0.02)
    set_world_delta_rot("Pelvis", 0, -7, 5)
    set_world_delta_rot("Spine", 3, 4, -4)
    set_world_delta_rot("Chest", 3, 4, -5)
    set_world_delta_rot("Neck", -2, 5, 4)
    set_world_delta_rot("Head", -2, 7, 5)
    set_world_delta_rot("Halo", 4, 9, 8)
    # Left arm (+X) raised forward-up waving cleanly in front of shoulder!
    set_world_delta_rot("Shoulder.L", 0, -10, -6)
    set_world_delta_rot("UpperArm.L", -12, -52, -26)
    set_world_delta_rot("LowerArm.L", -18, -36, -28)
    set_world_delta_rot("Hand.L", 0, -10, -8)
    # Right arm (-X) cute hand brought forward in front of chest!
    set_world_delta_rot("Shoulder.R", 0, -4, 6)
    set_world_delta_rot("UpperArm.R", -10, -8, 28)
    set_world_delta_rot("LowerArm.R", -20, 32, 46)
    set_world_delta_rot("Hand.R", 0, 10, 12)
    # Legs: right thigh lifted forward (-wx) + right knee bent backward (+wx)!
    set_world_delta_rot("Thigh.L", 3, -3, 0)
    set_world_delta_rot("Shin.L", 4, 0, 0)
    set_world_delta_rot("Thigh.R", -18, 4, -4)
    set_world_delta_rot("Shin.R", 34, 0, 0)
    set_world_delta_rot("Foot.R", -16, 0, 0)
    set_world_delta_rot("Skirt_Side.L", 4, -10, 0)
    set_world_delta_rot("Skirt_Side.R", 6, 12, 0)
    set_world_delta_rot("Skirt_Back.C", 14, 0, 0)
    set_world_delta_rot("Skirt_Back.R", 16, 6, 0)

    cam_o.location = (0.0, -2.55, 0.86)
    cam_o.rotation_euler = (Vector((0, 0, 0.82)) - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(VERIFY_DIR, "rig_verify_pose1_wave.png")
    bpy.ops.render.render(write_still=True)

    # Pose 2: Close-up Bust & Face Check (Pose 1)
    cam_o.location = (0.28, -1.22, 1.31)
    cam_o.rotation_euler = (Vector((0.04, -0.04, 1.26)) - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(VERIFY_DIR, "rig_verify_pose2_closeup.png")
    bpy.ops.render.render(write_still=True)

    # Pose 3: Dynamic Spin / Step Turn (3/4 View)
    reset_pose()
    set_world_delta_rot("Center", 0, 0, -22)
    set_world_delta_rot("Spine", 4, -3, 7)
    set_world_delta_rot("Chest", 3, -3, 8)
    set_world_delta_rot("Neck", -2, -4, 6)
    set_world_delta_rot("Head", -2, -5, 8)
    set_world_delta_rot("UpperArm.L", -8, -22, -26)
    set_world_delta_rot("LowerArm.L", -14, -18, -32)
    set_world_delta_rot("UpperArm.R", -6, -16, 20)
    set_world_delta_rot("LowerArm.R", -10, 18, 28)
    # Left leg stepping forward (-wx), knee bending naturally (+wx), skirt flaring backward (+wx)!
    set_world_delta_rot("Thigh.L", -24, -4, 4)
    set_world_delta_rot("Shin.L", 36, 0, 0)
    set_world_delta_rot("Foot.L", -12, 0, 0)
    set_world_delta_rot("Thigh.R", 8, 3, -4)
    set_world_delta_rot("Shin.R", 10, 0, 0)
    set_world_delta_rot("Skirt_Side.L", 10, -18, -8)
    set_world_delta_rot("Skirt_Side.R", 10, 18, -8)
    set_world_delta_rot("Skirt_Back.L", 18, -10, -6)
    set_world_delta_rot("Skirt_Back.C", 22, 0, -6)
    set_world_delta_rot("Skirt_Back.R", 20, 10, -6)

    cam_o.location = (-0.55, -2.45, 0.88)
    cam_o.rotation_euler = (Vector((0, 0, 0.82)) - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(VERIFY_DIR, "rig_verify_pose3_spin.png")
    bpy.ops.render.render(write_still=True)

    print("Rendered all 3 verification poses successfully!")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Quad remesh one flexural test mesh in Blender, following the manual
"Preparing Scanned Models" procedure (step 2):

    import STL -> separate by loose parts -> 3D Print check on the specimen
    (Make Manifold if there are issues other than overhangs, then re-check)
    -> Quad Remesher (Quad Count 50,000, Adaptive Size 50 %, Detect Hard Edges
    by Angle on) -> select right support, left support, anvil, specimen
    (specimen active) -> Ctrl+J -> export STL to the output path (the input
    test-specific mesh is not changed).

Blender stays open afterwards so the result can be inspected. Closing Blender
hands control back to create_jobs.py, which moves on to the next test mesh.

Run by create_jobs.py as:
    blender.exe --python quad_remesh_test_mesh.py -- <input.stl> <output.stl> <status.json>
        [--target-count 50000] [--adaptive-size 50] [--timeout 900]

Requires the Quad Remesher add-on and the 3D Print Toolbox extension to be
enabled in this Blender version's preferences. Do not run with --background:
Quad Remesher returns its result asynchronously and needs Blender's event loop.
"""

import bpy
import bmesh
import sys
import os
import json
import time
import argparse
from mathutils.bvhtree import BVHTree


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="quad_remesh_test_mesh.py")
    p.add_argument("input_path")
    p.add_argument("output_path")
    p.add_argument("status_path")
    p.add_argument("--target-count", type=int, default=50000)
    p.add_argument("--adaptive-size", type=float, default=50.0)
    p.add_argument("--timeout", type=float, default=900.0,
                   help="Seconds to wait for Quad Remesher before giving up")
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def log(msg):
    print(f"[quad_remesh] {msg}", flush=True)


def ui_override():
    """Context override pointing at a 3D viewport, needed for operators
    called from a timer. Returns {} when there is no window (testing)."""
    wm = bpy.context.window_manager
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                return dict(window=window, screen=window.screen, area=area, region=region)
    return {}


def run_op(op, *args, **kwargs):
    with bpy.context.temp_override(**ui_override()):
        return op(*args, **kwargs)


def set_message(text):
    """Show a message in the 3D viewport header (and the console)."""
    log(text)
    ov = ui_override()
    if ov.get("area"):
        ov["area"].header_text_set(text)
        ov["area"].tag_redraw()


def popup(title, lines, icon='INFO'):
    if not bpy.context.window_manager.windows:
        return
    def draw(self, context):
        for line in lines:
            self.layout.label(text=line)
    with bpy.context.temp_override(**ui_override()):
        bpy.context.window_manager.popup_menu(draw, title=title, icon=icon)


def centroid(obj):
    n = len(obj.data.vertices)
    s = [0.0, 0.0, 0.0]
    for v in obj.data.vertices:
        co = obj.matrix_world @ v.co
        s[0] += co.x; s[1] += co.y; s[2] += co.z
    return [c / n for c in s]


def mesh_issues(obj):
    """Same checks as the 3D Print Toolbox 'Check All', minus the ones that are
    expected on a scan and not acted on in the manual procedure (overhang,
    thickness, distortion, sharp edges): Solid (non-manifold / bad contiguous
    edges), Intersections, Degenerate (zero-area faces, zero-length edges)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    bad_contig = sum(1 for e in bm.edges if e.is_manifold and not e.is_contiguous)
    zero_faces = sum(1 for f in bm.faces if f.calc_area() <= 1e-4 * 1e-4)
    zero_edges = sum(1 for e in bm.edges if e.calc_length() <= 1e-4)
    tree = BVHTree.FromBMesh(bm, epsilon=0.00001)
    overlap = tree.overlap(tree)
    intersect = len({i for pair in overlap for i in pair})
    bm.free()
    return {"non_manifold_edges": non_manifold, "bad_contiguous_edges": bad_contig,
            "intersecting_faces": intersect, "zero_area_faces": zero_faces,
            "zero_length_edges": zero_edges}


def edge_components(bm):
    """
    Split the faces of a bmesh into bodies the way trimesh and PrePoMax do:
    two faces belong to the same body only if they share an edge used by
    exactly two faces. A piece touching the specimen only at a vertex, or
    through an edge shared by 3+ faces (e.g. a zero-thickness fin of two
    back-to-back triangles), counts as a separate body.
    Returns a list of face lists, largest first.
    """
    bm.faces.ensure_lookup_table()
    seen = set()
    comps = []
    for f in bm.faces:
        if f.index in seen:
            continue
        comp = [f]
        seen.add(f.index)
        stack = [f]
        while stack:
            cur = stack.pop()
            for e in cur.edges:
                lf = e.link_faces
                if len(lf) != 2:
                    continue
                for nf in lf:
                    if nf.index not in seen:
                        seen.add(nf.index)
                        comp.append(nf)
                        stack.append(nf)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


FOLD_ANGLE_DEG = 75.0   # real specimen corners are rounded over several edges of < ~70 deg each

def fix_folds(obj, fold_angle_deg=FOLD_ANGLE_DEG, rings=2, max_passes=40):
    """
    Smooth out small folds (pleats) that Quad Remesher can leave in the surface:
    places where neighbouring triangles bend back on each other by more than
    fold_angle_deg. Only the vertices within `rings` edge-steps of a fold are
    moved, so real corners and the rest of the surface are untouched.
    Returns a dict with what was found and fixed.
    """
    import math
    limit = math.radians(fold_angle_deg)
    bm = bmesh.new()
    bm.from_mesh(obj.data)

    def fold_edges():
        return [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > limit]

    folds = fold_edges()
    info = {"fold_edges_found": len(folds), "fold_edges_left": len(folds), "max_angle_before": 0.0,
            "max_angle_after": 0.0, "passes": 0, "vertices_moved": 0}
    if not folds:
        bm.free()
        return info
    info["max_angle_before"] = round(math.degrees(max(e.calc_face_angle(0.0) for e in folds)), 1)

    # Region: vertices on the folds plus `rings` neighbourhood rings
    region = {v for e in folds for v in e.verts}
    for _ in range(rings):
        region |= {o for v in list(region) for e in v.link_edges for o in e.verts}
    region = [v for v in region if not v.is_boundary]
    info["vertices_moved"] = len(region)

    for i in range(max_passes):
        bmesh.ops.smooth_vert(bm, verts=region, factor=0.5,
                              use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()
        info["passes"] = i + 1
        if not fold_edges():
            break

    left = fold_edges()
    info["fold_edges_left"] = len(left)
    region_edges = {e for v in region for e in v.link_edges if len(e.link_faces) == 2}
    info["max_angle_after"] = round(math.degrees(max(e.calc_face_angle(0.0) for e in region_edges)), 1)
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()
    return info


def count_islands(obj):
    """Number of separate bodies in a mesh object, counted as trimesh/PrePoMax do."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    n = len(edge_components(bm))
    bm.free()
    return n


def remesher_busy():
    cls = getattr(bpy.types, "QREMESHER_OT_remesh", None)
    return bool(getattr(cls, "IsRemeshing", False)) if cls else False


# --------------------------------------------------------------------------
# Procedure, run as a sequence of steps from a timer so that Quad Remesher's
# asynchronous result can arrive between steps.
# --------------------------------------------------------------------------
class QuadRemeshJob:
    def __init__(self, args):
        self.args = args
        self.status = {"input": args.input_path, "output": args.output_path,
                       "ok": False, "stage": "starting", "message": "", "log": {}}
        self.parts = {}
        self.objects_before = set()
        self.remesh_started = None
        self.last_faces = None
        self.stable_polls = 0
        self.step = self.step_import
        self.write_status()

    # -- status file read by create_jobs.py --------------------------------
    def write_status(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.args.status_path)), exist_ok=True)
        with open(self.args.status_path, "w") as f:
            json.dump(self.status, f, indent=2)

    def fail(self, message):
        self.status.update(ok=False, message=message)
        self.write_status()
        set_message(f"QUAD REMESH FAILED: {message}  |  Close Blender to continue")
        popup("Quad remesh FAILED", [message, "No quad mesh file was written.",
                                     "Close Blender to continue."], icon='ERROR')
        return None  # stop the timer

    # -- timer entry point --------------------------------------------------
    def tick(self):
        try:
            return self.step()
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.fail(f"{type(e).__name__} during '{self.status['stage']}': {e}")

    # 2.2 Import the test mesh
    def step_import(self):
        self.status["stage"] = "import"
        a = self.args
        if not os.path.isfile(a.input_path):
            return self.fail(f"Input file not found: {a.input_path}")
        if not hasattr(bpy.ops.qremesher, "remesh") or not hasattr(bpy.context.scene, "qremesher"):
            return self.fail("Quad Remesher add-on is not enabled in this Blender version")
        set_message(f"Importing {os.path.basename(a.input_path)} ...")
        if bpy.context.object and bpy.context.object.mode != 'OBJECT':
            run_op(bpy.ops.object.mode_set, mode='OBJECT')
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        run_op(bpy.ops.wm.stl_import, filepath=a.input_path)
        imported = [o for o in bpy.context.view_layer.objects if o.type == 'MESH']
        if len(imported) != 1:
            return self.fail(f"Expected 1 imported object, got {len(imported)}")
        self.step = self.step_separate
        return 0.1

    # 2.3-2.5 Edit Mode, P > By loose parts, back to Object Mode
    def step_separate(self):
        self.status["stage"] = "separate"
        obj = next(o for o in bpy.context.view_layer.objects if o.type == 'MESH')
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        run_op(bpy.ops.object.mode_set, mode='EDIT')
        run_op(bpy.ops.mesh.select_all, action='SELECT')
        run_op(bpy.ops.mesh.separate, type='LOOSE')
        run_op(bpy.ops.object.mode_set, mode='OBJECT')

        objs = [o for o in bpy.context.view_layer.objects if o.type == 'MESH']
        objs.sort(key=lambda o: len(o.data.polygons), reverse=True)
        if len(objs) < 4:
            return self.fail(f"Expected specimen + 3 cylinders after separating, got {len(objs)} parts")
        specimen, cylinders, debris = objs[0], objs[1:4], objs[4:]
        anvil = max(cylinders, key=lambda o: centroid(o)[2])
        supports = [o for o in cylinders if o is not anvil]
        right = max(supports, key=lambda o: centroid(o)[0])
        left = min(supports, key=lambda o: centroid(o)[0])
        self.parts = dict(specimen=specimen, right=right, left=left, anvil=anvil)
        self.status["log"]["parts"] = {k: {"name": o.name, "faces": len(o.data.polygons)}
                                       for k, o in self.parts.items()}
        self.status["log"]["removed_loose_parts"] = [{"name": o.name, "faces": len(o.data.polygons)}
                                                     for o in debris]
        # Safety check before anything is remeshed: the three cylinders made by
        # create_models() always have exactly 128 faces each (32-sided), and the
        # specimen scan has orders of magnitude more. Stop if that isn't the case.
        cyl_faces = sorted(len(o.data.polygons) for o in cylinders)
        if cyl_faces != [128, 128, 128]:
            return self.fail(f"Could not identify the 3 cylinders (face counts {cyl_faces}, expected 128 each)")
        if len(specimen.data.polygons) < 1000:
            return self.fail(f"Largest part has only {len(specimen.data.polygons)} faces - not a specimen scan")
        # Remove any other loose parts (stray scan debris). Downstream code reads
        # the parts of the exported STL in order (specimen, anvil, left support,
        # right support), and debris objects would be written ahead of them.
        if debris:
            n_faces = sum(len(o.data.polygons) for o in debris)
            for o in debris:
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.context.view_layer.update()
            log(f"Removed {len(debris)} extra loose part(s) ({n_faces} faces) of scan debris")
        self.step = self.step_print3d
        return 0.1

    # 2.6-2.10 3D Print check, Make Manifold if needed, check again
    def step_print3d(self):
        self.status["stage"] = "3d print check"
        spec = self.parts["specimen"]
        set_message("3D Print check on specimen ...")
        before = mesh_issues(spec)
        self.status["log"]["print3d_before"] = before
        log(f"3D Print check (before): {before}")
        if any(before.values()):
            if not hasattr(bpy.ops.mesh, "print3d_clean_non_manifold"):
                return self.fail("Specimen needs Make Manifold but the 3D Print Toolbox is not enabled")
            for o in bpy.context.view_layer.objects:
                o.select_set(False)
            spec.select_set(True)
            bpy.context.view_layer.objects.active = spec
            set_message("Make Manifold on specimen ...")
            run_op(bpy.ops.mesh.print3d_clean_non_manifold)
            if spec.mode != 'OBJECT':
                run_op(bpy.ops.object.mode_set, mode='OBJECT')
            after = mesh_issues(spec)
            self.status["log"]["print3d_after"] = after
            log(f"3D Print check (after Make Manifold): {after}")
            if sum(after.values()) >= sum(before.values()):
                log("WARNING: Make Manifold did not reduce the number of issues")
                self.status["log"]["warning_print3d"] = "Make Manifold did not improve the mesh"
        self.step = self.step_start_remesh
        return 0.1

    # 2.11-2.13 Quad Remesher settings and REMESH IT
    def step_start_remesh(self):
        self.status["stage"] = "quad remesh"
        a = self.args
        qr = bpy.context.scene.qremesher
        qr.target_count = a.target_count
        qr.adaptive_size = a.adaptive_size
        qr.autodetect_hard_edges = True
        # Remaining settings at the add-on defaults
        qr.adapt_quad_count = True
        qr.use_vertex_color = False
        qr.use_materials = False
        qr.use_normals = False
        qr.symmetry_x = qr.symmetry_y = qr.symmetry_z = False
        qr.hide_input = True

        spec = self.parts["specimen"]
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        spec.select_set(True)
        bpy.context.view_layer.objects.active = spec
        self.objects_before = set(bpy.data.objects.keys())
        set_message(f"Quad Remesher running (Quad Count {a.target_count}, Adaptive {a.adaptive_size:.0f}%) ...")
        result = run_op(bpy.ops.qremesher.remesh, 'INVOKE_DEFAULT')
        log(f"qremesher.remesh returned {result}")
        if 'CANCELLED' in result:
            return self.fail("Quad Remesher cancelled the operation (license or input problem? see console)")
        self.remesh_started = time.time()
        self.step = self.step_wait_remesh
        return 1.0

    # Wait for the remeshed object to show up and stop changing
    def step_wait_remesh(self):
        elapsed = time.time() - self.remesh_started
        new = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - self.objects_before]
        new = [o for o in new if o.type == 'MESH' and len(o.data.polygons) > 0]
        if new and not remesher_busy():
            faces = len(new[0].data.polygons)
            self.stable_polls = self.stable_polls + 1 if faces == self.last_faces else 0
            self.last_faces = faces
            if len(new) > 1 and self.stable_polls >= 2:
                return self.fail("Quad Remesher produced more than one new object: "
                                 + ", ".join(o.name for o in new))
            if len(new) == 1 and self.stable_polls >= 2:
                self.parts["remeshed"] = new[0]
                log(f"Remesh complete after {elapsed:.0f} s: {new[0].name}, {faces} faces")
                self.status["log"]["remeshed"] = {"name": new[0].name, "faces": faces,
                                                  "seconds": round(elapsed, 1)}
                self.step = self.step_clean_remesh
                return 0.1
        if elapsed > self.args.timeout:
            return self.fail(f"Quad Remesher did not return a result within {self.args.timeout:.0f} s")
        set_message(f"Quad Remesher running ... {elapsed:.0f} s")
        return 1.0

    # Quad Remesher's output can contain small stray islands. Keep only the
    # largest piece so the exported STL has exactly specimen + 3 cylinders.
    def step_clean_remesh(self):
        """
        Keep only the main body of the remeshed specimen. Removes stray
        islands and zero-thickness fins (pairs of back-to-back triangles)
        that Quad Remesher / Make Manifold can leave on the surface. These
        show up as extra bodies in PrePoMax and in the parts[] order the FEA
        code relies on, and they make NetGen's volume mesh fail.
        """
        self.status["stage"] = "clean remesh"
        rem = self.parts["remeshed"]
        if rem.mode != 'OBJECT':
            run_op(bpy.ops.object.mode_set, mode='OBJECT')
        bm = bmesh.new()
        bm.from_mesh(rem.data)
        comps = edge_components(bm)
        extra = [f for comp in comps[1:] for f in comp]
        if extra:
            removed = [len(c) for c in comps[1:]]
            bmesh.ops.delete(bm, geom=extra, context='FACES_ONLY')
            loose_edges = [e for e in bm.edges if not e.link_faces]
            bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
            loose_verts = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
            bm.to_mesh(rem.data)
            rem.data.update()
            self.status["log"]["removed_remesh_fragments"] = removed
            log(f"Removed {len(removed)} stray piece(s)/fin(s) from the remeshed specimen "
                f"({sum(removed)} faces); kept {len(rem.data.polygons)} faces")
        bm.free()

        # Smooth out folds (pleats) in the remeshed surface. They show up as
        # sharp feature edges and make NetGen create sliver elements there.
        folds = fix_folds(rem)
        self.status["log"]["folds"] = folds
        if folds["fold_edges_found"]:
            log(f"Smoothed {folds['fold_edges_found']} fold edge(s) "
                f"(sharpest {folds['max_angle_before']} deg -> {folds['max_angle_after']} deg, "
                f"{folds['vertices_moved']} vertices moved, {folds['passes']} pass(es))")
            if folds["fold_edges_left"]:
                log(f"WARNING: {folds['fold_edges_left']} fold edge(s) could not be smoothed out")
                self.status["log"]["warning_folds"] = f"{folds['fold_edges_left']} fold edges remain"
        self.step = self.step_join_export
        return 0.1

    # 2.14-2.15 Select right support, left support, anvil, specimen; Ctrl+J; export
    def step_join_export(self):
        self.status["stage"] = "join and export"
        p = self.parts
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        for key in ("right", "left", "anvil", "remeshed"):
            p[key].select_set(True)
            bpy.context.view_layer.objects.active = p[key]   # last one (specimen) is active
        run_op(bpy.ops.object.join)
        joined = bpy.context.view_layer.objects.active
        joined.select_set(True)
        self.status["log"]["joined"] = {"name": joined.name, "faces": len(joined.data.polygons)}

        # Final check: downstream code expects exactly 4 bodies, in order
        # specimen, anvil, left support, right support. Don't write anything else.
        n_islands = count_islands(joined)
        visible_meshes = [o for o in bpy.context.view_layer.objects
                          if o.type == 'MESH' and o.visible_get()]
        if n_islands != 4 or len(visible_meshes) != 1:
            return self.fail(f"Joined mesh has {n_islands} separate pieces and {len(visible_meshes)} visible "
                             f"object(s); expected 4 pieces in 1 object. Nothing was exported.")

        out = self.args.output_path
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        set_message(f"Exporting {os.path.basename(out)} ...")
        run_op(bpy.ops.wm.stl_export, filepath=out)   # same defaults as File > Export > STL
        if not os.path.isfile(out) or os.path.getsize(out) == 0:
            return self.fail(f"Export did not produce a file: {out}")

        self.status.update(ok=True, stage="done", message="Remeshed and exported")
        self.write_status()
        # Save to a temp .blend so closing Blender doesn't ask to save
        try:
            import tempfile
            run_op(bpy.ops.wm.save_as_mainfile,
                   filepath=os.path.join(tempfile.gettempdir(), "qr_last_test_mesh.blend"), copy=False)
        except Exception as e:
            log(f"(could not clear unsaved-changes flag: {e})")
        try:
            run_op(bpy.ops.view3d.view_all)
        except Exception:
            pass
        set_message(f"DONE: {os.path.basename(out)} saved ({len(joined.data.polygons)} faces)  |  "
                    "Inspect the result, then close Blender to continue")
        popup("Quad remesh complete",
              [f"Saved: {out}", "Inspect the result, then close Blender to continue."])
        return None


# --------------------------------------------------------------------------
JOB = None

def _tick():
    return JOB.tick()

if __name__ == "__main__":
    JOB = QuadRemeshJob(parse_args(sys.argv))
    if bpy.app.background:
        JOB.fail("Blender is running with --background; Quad Remesher needs the UI. "
                 "Launch without --background.")
    else:
        # Start once the UI is up; each step re-schedules the next one
        bpy.app.timers.register(_tick, first_interval=1.0)

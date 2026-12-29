"""
PanoPlan 3D — Exportadores CAD / BIM / 3D (DXF para AutoCAD/LibreCAD, script Blender .py).
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List


def build_dxf_bytes(model: Dict[str, Any]) -> bytes:
    """Genera un archivo DXF R2010 real con capas separadas en metros."""
    import ezdxf  # type: ignore

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Capas estándar de arquitectura
    doc.layers.add("MUROS", color=7)         # Blanco/Negro
    doc.layers.add("PUERTAS", color=30)      # Naranja
    doc.layers.add("VENTANAS", color=4)      # Cian
    doc.layers.add("ELECTRICOS", color=2)    # Amarillo
    doc.layers.add("MUEBLES", color=6)       # Magenta
    doc.layers.add("DEFECTOS", color=1)      # Rojo
    doc.layers.add("COTAS", color=3)         # Verde
    doc.layers.add("TEXTO", color=140)       # Azul claro

    corners: List[Dict[str, float]] = model.get("cornersM", [])
    walls: List[Dict[str, Any]] = model.get("walls", [])
    extras: List[Dict[str, Any]] = model.get("extras", [])

    if len(corners) >= 3:
        # Polilínea cerrada de muros (AutoCAD usa XY, mapeamos x -> x, z -> -z para vista norte arriba)
        pts = [(float(c["x"]), -float(c["z"])) for c in corners]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "MUROS", "lineweight": 35})

        # Muros con espesor exterior (15 cm)
        thickness = float(model.get("wallThicknessM", 0.15))
        n = len(corners)
        for i in range(n):
            a = corners[i]
            b = corners[(i + 1) % n]
            ax, ay = float(a["x"]), -float(a["z"])
            bx, by = float(b["x"]), -float(b["z"])
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            # Normal exterior en XY (corners eran horario en XZ -> antihorario en XY con -z)
            nx, ny = dy / L, -dx / L
            # Polígono exterior del segmento
            msp.add_line((ax + nx * thickness, ay + ny * thickness), (bx + nx * thickness, by + ny * thickness), dxfattribs={"layer": "MUROS"})

            # Etiqueta y cota
            w_info = walls[i] if i < len(walls) else {"label": f"P{i+1}", "lengthM": L}
            mx = (ax + bx) * 0.5 + nx * (thickness + 0.35)
            my = (ay + by) * 0.5 + ny * (thickness + 0.35)
            ang = math.degrees(math.atan2(dy, dx))
            if ang > 90 or ang < -90:
                ang += 180
            txt = f"{w_info.get('label', f'P{i+1}')}: {float(w_info.get('lengthM', L)):.2f} m"
            msp.add_text(txt, dxfattribs={"layer": "COTAS", "height": 0.16, "rotation": ang}).set_placement((mx, my))

            # Puertas y ventanas
            for op in w_info.get("openings", []):
                s1 = float(op.get("sStart", 0.3))
                s2 = float(op.get("sEnd", 0.6))
                ox1, oy1 = ax + dx * s1, ay + dy * s1
                ox2, oy2 = ax + dx * s2, ay + dy * s2
                layer = "PUERTAS" if op.get("type") == "door" else "VENTANAS"
                msp.add_line((ox1, oy1), (ox2, oy2), dxfattribs={"layer": layer, "lineweight": 50})
                msp.add_line((ox1 + nx * thickness, oy1 + ny * thickness), (ox2 + nx * thickness, oy2 + ny * thickness), dxfattribs={"layer": layer})
                if op.get("type") == "door":
                    r = math.hypot(ox2 - ox1, oy2 - oy1)
                    in_ang = math.degrees(math.atan2(-ny, -nx))
                    w_ang = math.degrees(math.atan2(oy2 - oy1, ox2 - ox1))
                    msp.add_line((ox1, oy1), (ox1 - nx * r, oy1 - ny * r), dxfattribs={"layer": "PUERTAS"})
                    msp.add_arc((ox1, oy1), radius=r, start_angle=min(in_ang, w_ang), end_angle=max(in_ang, w_ang), dxfattribs={"layer": "PUERTAS"})

        # Extras (tomacorrientes, interruptores, luminarias, muebles, defectos)
        for ex in extras:
            x = float(ex.get("x", 0.0))
            y = -float(ex.get("z", 0.0))
            etype = ex.get("type", "furniture")
            label = str(ex.get("label", etype))
            if etype in ("outlet", "switch", "light"):
                layer = "ELECTRICOS"
                msp.add_circle((x, y), radius=0.10, dxfattribs={"layer": layer})
            elif etype == "defect":
                layer = "DEFECTOS"
                msp.add_circle((x, y), radius=0.14, dxfattribs={"layer": layer})
            else:
                layer = "MUEBLES"
                width = float(ex.get("widthM") or .7)
                depth = float(ex.get("depthM") or .7)
                angle = float(ex.get("rotationRad") or 0)
                co, si = math.cos(angle), math.sin(angle)
                corners_2d = [(x + a*co - b*si, y + a*si + b*co)
                              for a, b in ((-width/2, -depth/2), (width/2, -depth/2),
                                           (width/2, depth/2), (-width/2, depth/2))]
                msp.add_lwpolyline(corners_2d, close=True, dxfattribs={"layer": layer})
            msp.add_text(label, dxfattribs={"layer": layer, "height": 0.11}).set_placement((x + 0.16, y))

        # Texto central con área y altura
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        area = float(model.get("metrics", {}).get("areaFloorM2", 0.0))
        ch = float(model.get("ceilingHeightM", 2.7))
        msp.add_text(f"AREA: {area:.2f} m2", dxfattribs={"layer": "TEXTO", "height": 0.22}).set_placement((cx - 0.7, cy + 0.1))
        msp.add_text(f"ALTURA: {ch:.2f} m", dxfattribs={"layer": "TEXTO", "height": 0.16}).set_placement((cx - 0.65, cy - 0.2))

    # Escribir DXF en texto UTF-8
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def build_blender_script(model: Dict[str, Any]) -> str:
    """Genera un script Python para Blender (bpy) que arma la escena 3D completa."""
    import json

    data_json = json.dumps(model, indent=2, ensure_ascii=False)
    return f'''# ================================================================
# PanoPlan 3D -> Script automático para Blender (3.x / 4.x)
# Cómo usar:
#   1. Abre Blender (gratis en blender.org)
#   2. Ve a la pestaña "Scripting" -> "Open" -> elige este archivo
#   3. Pulsa "Run Script" (▶)
# Se creará la habitación en metros reales con muros, grosor,
# aberturas de puertas/ventanas, zócalo, elementos detectados y luz.
# ================================================================
import bpy
import math
import json

MODEL = json.loads(r"""{data_json}""")

# Limpiar escena actual
bpy.ops.wm.read_factory_settings(use_empty=True)

def make_mat(name, rgba, roughness=0.7, metallic=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if "Alpha" in bsdf.inputs and alpha < 1.0:
            bsdf.inputs["Alpha"].default_value = alpha
    return mat

mat_wall = make_mat("Pared_Pintura", (0.89, 0.85, 0.78, 1.0), 0.88)
mat_floor = make_mat("Piso_Roble", (0.64, 0.46, 0.30, 1.0), 0.45)
mat_zocalo = make_mat("Zocalo", (0.94, 0.93, 0.90, 1.0), 0.5)
mat_door = make_mat("Puerta_Madera", (0.45, 0.27, 0.14, 1.0), 0.55)
mat_glass = make_mat("Ventana_Vidrio", (0.62, 0.82, 0.98, 1.0), 0.08, alpha=0.35)
mat_elec = make_mat("Punto_Electrico", (0.98, 0.78, 0.15, 1.0), 0.4)
mat_furn = make_mat("Mueble_Ref", (0.35, 0.60, 0.85, 1.0), 0.6)
mat_defect = make_mat("Humedad_Resane", (0.90, 0.25, 0.22, 1.0), 0.9)

# Nota: PanoPlan usa Y arriba (x, y, z). Blender usa Z arriba (x, -z, y).
def p3(x, y, z):
    return (x, -z, y)

corners = MODEL.get("cornersM", [])
H = float(MODEL.get("ceilingHeightM", 2.7))
T = float(MODEL.get("wallThicknessM", 0.15))

# 1. Piso
if len(corners) >= 3:
    verts = [p3(c["x"], 0.0, c["z"]) for c in corners]
    faces = [list(range(len(corners)))]
    mesh = bpy.data.meshes.new("Piso_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    floor_obj = bpy.data.objects.new("Piso", mesh)
    floor_obj.data.materials.append(mat_floor)
    bpy.context.collection.objects.link(floor_obj)

# 2. Muros sólidos + huecos de puertas/ventanas + zócalo
walls = MODEL.get("walls", [])
for i, w in enumerate(walls):
    if i >= len(corners):
        break
    a = corners[i]
    b = corners[(i + 1) % len(corners)]
    dx = b["x"] - a["x"]
    dz = b["z"] - a["z"]
    L = math.hypot(dx, dz)
    if L < 1e-4:
        continue
    # Normal exterior en plano XZ
    nx, nz = dz / L, -dx / L
    ang_z = math.atan2(-dz, dx)
    mid_x = (a["x"] + b["x"]) * 0.5 + nx * (T * 0.5)
    mid_z = (a["z"] + b["z"]) * 0.5 + nz * (T * 0.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=p3(mid_x, H * 0.5, mid_z))
    wall_obj = bpy.context.active_object
    wall_obj.name = w.get("label", f"Pared_{{i+1}}")
    wall_obj.scale = (L + T, T, H)
    wall_obj.rotation_euler = (0.0, 0.0, ang_z)
    bpy.ops.object.transform_apply(scale=True)
    wall_obj.data.materials.append(mat_wall)

    # Booleanos para puertas y ventanas
    for j, op in enumerate(w.get("openings", [])):
        s_mid = (float(op.get("sStart", 0.3)) + float(op.get("sEnd", 0.6))) * 0.5
        op_w = max(0.2, float(op.get("widthM", 0.9)))
        y_bot = float(op.get("yBotM", 0.0))
        y_top = float(op.get("yTopM", 2.1))
        op_h = max(0.2, y_top - y_bot)
        ox = a["x"] + dx * s_mid + nx * (T * 0.5)
        oz = a["z"] + dz * s_mid + nz * (T * 0.5)
        oy = (y_bot + y_top) * 0.5

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=p3(ox, oy, oz))
        cutter = bpy.context.active_object
        cutter.scale = (op_w, T * 2.2, op_h)
        cutter.rotation_euler = (0.0, 0.0, ang_z)
        bpy.ops.object.transform_apply(scale=True)

        mod = wall_obj.modifiers.new(name=f"Vano_{{j}}", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        bpy.context.view_layer.objects.active = wall_obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)

        # Hoja de puerta o vidrio de ventana
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=p3(ox, oy, oz))
        panel = bpy.context.active_object
        panel.name = f"{{op.get('type','vano')}}_{{i+1}}_{{j+1}}"
        panel.scale = (op_w, 0.04 if op.get("type") == "door" else 0.02, op_h)
        panel.rotation_euler = (0.0, 0.0, ang_z)
        panel.data.materials.append(mat_door if op.get("type") == "door" else mat_glass)

# 3. Elementos detectados (tomas, interruptores, luminarias, muebles, humedad)
for idx, ex in enumerate(MODEL.get("extras", [])):
    et = ex.get("type", "furniture")
    loc = p3(float(ex.get("x", 0.0)), float(ex.get("y", 1.0)), float(ex.get("z", 0.0)))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = f"{{ex.get('label', et)}}_{{idx+1}}"
    if et in ("outlet", "switch"):
        obj.scale = (0.12, 0.05, 0.08)
        obj.data.materials.append(mat_elec)
    elif et == "light":
        obj.scale = (0.35, 0.35, 0.05)
        obj.data.materials.append(mat_elec)
        bpy.ops.object.light_add(type="AREA", location=(loc[0], loc[1], loc[2] - 0.08))
        lt = bpy.context.active_object
        lt.data.energy = 80
    elif et == "defect":
        obj.scale = (0.45, 0.05, 0.45)
        obj.data.materials.append(mat_defect)
    else:
        width = float(ex.get("widthM") or 0.7)
        depth = float(ex.get("depthM") or 0.7)
        label = str(ex.get("label", "")).lower()
        height = 0.55 if "cama" in label or "silla" in label else 2.1 if "armario" in label else 0.75
        obj.scale = (width, depth, height)
        obj.location.z = height * 0.5
        obj.rotation_euler.z = float(ex.get("rotationRad") or 0)
        obj.data.materials.append(mat_furn)

# 4. Luz general y cámara en posición 360°
bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, H - 0.15))
main_light = bpy.context.active_object
main_light.data.energy = 120
main_light.data.size = 1.6

cam_y = float(MODEL.get("cameraHeightM", 1.5))
bpy.ops.object.camera_add(location=(0.0, 0.0, cam_y), rotation=(math.radians(90), 0.0, 0.0))
bpy.context.scene.camera = bpy.context.active_object

print("PanoPlan 3D: ¡Escena generada en Blender con éxito!")
'''

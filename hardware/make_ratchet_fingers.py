"""Cut one-way sawtooth grooves into the two plug-gripping faces of custom_fingers.step.

Grooves run along x. Each is a right triangle in the y-z plane: full depth D at its
bottom edge (a flat, upward-facing step), ramping back to the original surface over
PITCH. The overmold pressed into them can ratchet up (toward the top stop) but not
slide down. Tooth tips stay on the original surface, so the grip width is unchanged.
"""
import sys
import cadquery as cq

SRC, OUT = sys.argv[1], sys.argv[2]
D = 0.6        # groove depth, mm
PITCH = 1.5    # mm
MARGIN = 1.0   # keep this far inside each face's edges, mm

# (solid index, face plane y, +1 if the material is on the +y side, x range, z range)
FACES = [
    (0, 6.65, +1, (91.70, 114.57), (6.35, 26.35)),   # green pad
    (1, -6.45, -1, (93.10, 113.17), (6.35, 19.68)),  # yellow pocket floor
]

def grooves(y0, side, xr, zr):
    x0, x1 = xr[0] + MARGIN, xr[1] - MARGIN
    z, z_top = zr[0] + MARGIN, zr[1] - MARGIN
    cut = None
    while z + PITCH <= z_top + 1e-9:
        # y-z triangle (y0, z) -> (y0 + side*D, z) -> (y0, z + PITCH), extended
        # 0.2 mm into the open gap so no cutter face lies on the finger's face.
        air = y0 - side * 0.2
        tri = (cq.Workplane("YZ", origin=(x0, 0, 0))
               .polyline([(air, z), (y0 + side * D, z), (y0, z + PITCH), (air, z + PITCH)]).close()
               .extrude(x1 - x0))
        cut = tri if cut is None else cut.union(tri)
        z += PITCH
    return cut

shape = cq.importers.importStep(SRC)
solids = shape.solids().vals()
out = []
for i, s in enumerate(solids):
    w = cq.Workplane().add(s)
    for idx, y0, side, xr, zr in FACES:
        if idx == i:
            g = grooves(y0, side, xr, zr)
            # only remove material the solid actually has, nothing else
            w = w.cut(g)
            print(f"solid {i}: {len(g.solids().vals())} grooves on y={y0}")
    new = w.val()
    print(f"solid {i}: valid {new.isValid()}, volume {s.Volume():.1f} -> {new.Volume():.1f} mm^3, solids {len(w.solids().vals())}")
    out.append(new)
cq.exporters.export(cq.Workplane().add(cq.Compound.makeCompound(out)), OUT)
for i, s in enumerate(out):
    cq.exporters.export(cq.Workplane().add(s), OUT.replace(".step", f"_{'green' if i == 0 else 'yellow'}.stl"),
                        tolerance=0.01, angularTolerance=0.1)
print("wrote", OUT)

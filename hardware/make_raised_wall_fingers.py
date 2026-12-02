"""Raise the tops of the cradle's side walls (yellow finger) so the plug's L-shaped boot can't drop.

The plug drops ~2.1 mm in the fingers when it is pulled out of the socket, until its boot lands on the top
of a cradle side wall. Lifting each wall top by RAISE, with its shape kept, puts the wall just under the
boot when the plug is pushed up against the upper ledge, so it can no longer drop. RAISE stays a little
below the measured drop so the plug still reaches the ledge.

Only the band of each wall beside the plug is lifted (y in Y_BAND); the back plate and the arm are unchanged.
Each wall is cut at z = Z_FROM, the part above is moved up by RAISE, and the gap is filled with the cut section
extruded by RAISE, so all joins are flat faces.

usage: make_raised_wall_fingers.py <in.step> <out.step>   (in: custom_fingers.step or the ratchet version)
"""
import sys
import cadquery as cq

SRC, OUT = sys.argv[1], sys.argv[2]
RAISE = 1.5                 # mm
Y_BAND = (-6.5, 8.0)        # mm, the plug is at y -5.8..6.1
Z_FROM = 18.0               # mm, the walls are vertical-sided below their tops from here up
WALLS = [(84.0, 93.2), (112.9, 122.0)]  # x ranges of the -x and +x walls, outside the plug channel (93.3..112.7)

shape = cq.importers.importStep(SRC)
green, yellow = shape.solids().vals()
w = cq.Workplane().add(yellow)
for x0, x1 in WALLS:
    region = cq.Workplane().add(cq.Solid.makeBox(x1 - x0, Y_BAND[1] - Y_BAND[0], 60 - Z_FROM,
                                                 cq.Vector(x0, Y_BAND[0], Z_FROM)))
    cap = cq.Workplane().add(yellow).intersect(region)
    section = cap.faces("<Z").val()  # the planar cut at Z_FROM
    fill = cq.Workplane().add(cq.Solid.extrudeLinear(section, cq.Vector(0, 0, RAISE)))
    w = w.cut(region).union(fill).union(cap.translate((0, 0, RAISE)))
new = w.val()
assert new.isValid() and len(w.solids().vals()) == 1
print(f"yellow: volume {yellow.Volume():.1f} -> {new.Volume():.1f} mm^3 (+{new.Volume() - yellow.Volume():.1f})")
clash = cq.Workplane().add(new).intersect(cq.Workplane().add(green)).val().Volume()
print(f"overlap with the closed green finger: {clash:.3f} mm^3")
cq.exporters.export(cq.Workplane().add(cq.Compound.makeCompound([green, new])), OUT)
for name, s in (("green", green), ("yellow", new)):
    cq.exporters.export(cq.Workplane().add(s), OUT.replace(".step", f"_{name}.stl"), tolerance=0.01, angularTolerance=0.1)
print("wrote", OUT)

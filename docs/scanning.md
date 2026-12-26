# Scanning a room and objects for vla-atlas (part C)

This is the capture guide for the scanned-room part of the atlas. It covers
what to scan, how to export it, and how the pipeline takes it in. The route
was tested on 2026-12-02 with a public iPhone LiDAR scan of a living room
before any scan of our own existed. Section 4 lists what that test showed.
Everything marked *tested* was run on the M4 Air. Everything marked
*planned* has not been built yet.

## 1. What to scan

### The room (RoomPlan on an iPhone Pro, plus a textured scan)

The robot's camera (LIBERO's `agentview`) sits 0.16 m in front of the table's
front edge, 1.61 m up, and looks back across the table at the robot, 39° down.
**The background the policy sees is whatever stands behind the robot's base.**
Because the camera looks down, only the lower part of it is in view: up to
about 1 m on a wall 2 m from the camera. That wall matters most, so scan it
best, and higher than 1 m: the orbit view and other placements show more.

- **Two captures of the same room.**
  - **RoomPlan** gives parametric boxes for walls, floor, doors, windows and
    furniture (tables, sofas, storage). These are the clean collision geometry.
  - **A LiDAR textured-mesh scan** (Scaniverse, Polycam or 3D Scanner App in
    their room or space mode) gives what the camera sees.
  - Both apps give a gravity-aligned frame in metres, but not the same origin.
    Leave a small, distinctive object in the same place for both captures
    (for example, a box in a corner) so the two can be aligned.
- **The wall behind the robot: complete, with no holes.** In the test scan,
  every hole showed MuJoCo's sky through the wall. Of four candidate
  orientations, one showed mostly sky behind the robot and one showed patches
  of it (README, part C). Sweep the phone
  slowly at 1–2 m, floor to above 2 m, with overlapping passes.
- **The table the robot will work on**, if it should be the real table
  rather than LIBERO's. Clear it first, and scan its top from above as well
  as from the sides.
- **Avoid** windows and mirrors behind the robot (LiDAR passes through glass;
  the test scan's window panes are holes), direct sunlight, and strong lamps.
  The light is baked into the texture (section 4), so diffuse, even daylight
  or ceiling light is best.
- **Measure two things with a tape:** the table's length and width, and the
  ceiling height. They are the scale check (section 3).
- Leave clutter in place if it is part of the room's look. It becomes
  background. Movable things on the table belong to the object scans.

### Small objects (Scaniverse or photo scans)

These are the things the policy will manipulate: bowls, mugs, plates, boxes.

- Photogrammetry or object mode, on a plain, matte, textured surface (a
  newspaper works) so the reconstruction has features. Go around the object
  twice, at two heights, then turn it over and do the underside.
- **Thin and shiny things scan badly**: rims, glazed ceramics, metal, glass.
  Prefer matte objects, or accept that their collision will be modelled by
  hand (see section 3).
- Put a ruler or a card of known size next to the object for scale, or
  measure the object's height and diameter.
- Size: the policy has only seen tabletop objects about 5–15 cm across, so
  stay in that range.

## 2. How to export

| capture | format | settings |
| --- | --- | --- |
| RoomPlan | the app's **JSON** export if it has one (RoomPlan's `CapturedRoom` is a data structure of walls and objects with dimensions and transforms), otherwise **USDZ** (parametric) | keep the object categories; metres |
| room, textured | **GLB** (one file: mesh, UVs, texture) | metres; texture 2048–4096 px; no extra decimation in the app (the pipeline does it) |
| objects | **GLB**, one per object | metres; "watertight" or "closed holes" if the app offers it; texture 1024–2048 px |

OBJ + MTL + texture is fine as a fallback (convert it to GLB first, for
example in Blender). Keep the original exports: the pipeline converts them and
never edits them.

Put the files in `~/vla-atlas-data/rooms/<name>/source/` (and
`~/vla-atlas-data/objects/<name>/source/`), never in git: scans are 20–100 MB.

## 3. How the pipeline takes them in

### The room (*tested* with a public scan; RoomPlan reader *planned*)

```sh
python scripts/room_test.py convert     # GLB -> OBJ + PNG + height map + collision boxes
python scripts/room_test.py drop --collision heightfield   # collision check
python scripts/room_test.py place --yaw -90 --table-at 0.23 -0.19   # place LIBERO's table, render previews
python scripts/run_sweep.py --run-id room1-livingroom --factor background --levels 1 --init-states 0 1 2 3
python scripts/room_test.py report      # pair each episode with its stock twin -> results/room1-livingroom/
```

`room_test.py` holds the test scan's name and licence. A new room means a new
entry there (or a small CLI flag). The steps it runs are in `atlas/room.py`:

1. **Read the GLB**, apply its node transforms, and turn glTF's Y-up into
   MuJoCo's Z-up.
2. **Floor and yaw.** The floor is the lowest well-populated level of
   upward-facing surface, and it becomes z = 0. The walls are turned to the
   x/y axes using the centre of the peak in the area-weighted histogram of
   wall-facing directions (0.5° bins).
3. **Walls** are placed where the most wall-facing surface is, not at the
   bounding box, because a scan reaches past its walls through doorways and
   windows. A side where no wall was seen falls back to the bounding box and
   is flagged (`walls.seen` in `room.json`).
4. **Scale check.** `room.json` gives the room's extent and ceiling height.
   Compare them, and the scanned table, with the tape measurements. The
   converter does not rescale: phone LiDAR scans are metric. If the check is
   off by more than a few percent, something is wrong with the capture.
5. **Visual geometry:** the scan becomes one visual-only mesh (MuJoCo group 1,
   no contacts) with its texture on a mostly emissive material, because the
   light is already in the texture. LIBERO's walls are removed, and its floor
   is kept for collision but hidden.
6. **Collision**, because MuJoCo collides a mesh as its convex hull (a room as
   one mesh would be a solid block). Two proxies exist:
   - `heightfield` (the default): a 5 cm height map of the scan as a MuJoCo
     `hfield`, plus the four walls as boxes. It follows seats and table tops.
     Overhangs (under a table) become solid, which is fine for objects placed
     on top.
   - `boxes`: the floor, the walls, and one box per piece of furniture (a
     connected region of the height map). This is good for flat tables and
     wrong for sofas and chairs (section 4).
   - *Planned:* with RoomPlan, its boxes replace the height-map boxes. They
     need aligning to the textured scan once, using the marker object.
7. **Placement.** LIBERO's table (1.0 × 1.2 m, top at 0.9 m), the robot and
   the cameras stay where LIBERO puts them, and the room is moved around them.
   `--table-at` is the room point under the table's centre, and `--yaw` is
   which way the policy camera looks. `place` renders the policy's view and two
   other views for checking. With a real scan the choice is simple: put the
   table where the real table is, or in free floor, and point the camera at the
   most complete wall.
8. **Episodes and viewer.** The `background` factor (`stock`, or `scanned
   room`) is built into the model at load time, so LIBERO's stored initial
   states still apply: the room adds no joints. `summarize.py --viewer` packs
   the room into the web scene like any other mesh.

### Objects (*planned*)

1. GLB → OBJ + PNG (the same reader). Scale check against the measured size.
2. Visual mesh: simplify it to a few thousand triangles. The web packer
   already does this for the viewer, and the simulator needs it too.
3. Collision: a convex decomposition (CoACD) into a handful of convex pieces,
   or boxes. LIBERO's own scanned bowl is a visual mesh plus about 40 small
   collision boxes tiling its wall and base
   (`libero_assets/stable_scanned_objects/akita_black_bowl/`). A single convex
   hull would fill the bowl in and make "put X in the bowl" impossible.
4. An MJCF object in LIBERO's object format, registered so a BDDL file can
   place it like any LIBERO object. New initial states are sampled and saved
   (PLAN.md, part A, physical factors).

## 4. What the test with a public scan showed

The test scan is "Day 6: Living room - 1scanaday" by Emm (edemaistre),
[Sketchfab](https://sketchfab.com/3d-models/day-6-living-room-1scanaday-0502edd28d574a0a856ac4c582a93029),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The licence
was checked on Sketchfab's API record for the model and in the GLB's own
metadata. It was captured with an iPhone 12 Pro and 3D Scanner App (the
author's description). The GLB (3.4 MB, 88,613 triangles, one 1024² JPEG
texture, an unlit material) was downloaded from the Objaverse mirror on
Hugging Face, pinned to commit `5566370` (sha256 `856b379b…`). It is converted
for this project and not redistributed in git.

The results are in the README (part C), with the numbers in
`results/room1-livingroom/`.

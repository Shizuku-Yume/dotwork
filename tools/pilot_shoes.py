"""Couture shoes for all 56 adult forms on the proven last.

`build(g, code, shoe)` replaces `couture_shoes.build(g, shoe)` +
`make_shoe_atlas(shoe)`: `code` selects the design and `shoe` is the
resolved stock accessory slot the result is packed into.

`host_shoe(code)` names the stock shoe whose body prep (arch lift + shaft
tuck in `patch_female_cd_model` / `wardrobe._fit_shaft`) matches the design's
actual coverage — pass it as the `shoe` argument there, NOT the resolved
slot (which is often a boot even where the design is a pump).

`needs_leg1(code)` marks shafts that rise past the knee: those require the
carrier built with `build_ac024_foot_carrier_template(donor, full_leg=True)`
and `build(..., leg1=True)` so thigh verts weight to Jnt_*_Leg1 (pal L=1/R=12)
instead of being welded to the shin.
"""

import math

import numpy as np
from PIL import Image

import couture_shoes as cs


# ---------------------------------------------------------------------------
# Interface contract
# ---------------------------------------------------------------------------

# Stock code whose cover_height/cuff/shaft profile the host body is prepped
# for. Must be a real PALETTES entry: coverage class drives the leg tuck.
HOST_SHOES = {"090": "964", "054": "928", "054y": "964", "027": "928",
              "027y": "950", "039y": "926", "049": "950", "049y": "950",
              "090y": "950"}
PUMP_HOST = "930"  # any non-BOOT_CODES code: cover_height 0, no tuck


def host_shoe(code: str) -> str:
    return HOST_SHOES.get(code, PUMP_HOST)


# Palette slots that only exist on a full_leg carrier (see
# build_ac024_foot_carrier_template): Jnt_L_Leg1=1, Jnt_R_Leg1=12.
LEG1_PAL = {"L": 1, "R": 12}
# Shafts that reach past the knee need Leg1 weighting, else knee bends drag
# the whole boot. With a full_leg carrier pass build(..., leg1=True).
LEG1_CODES = {"054", "027"}


def needs_leg1(code: str) -> bool:
    return code in LEG1_CODES


# ---------------------------------------------------------------------------
# Per-design specs. Regions: 0 upper, 1 sole, 2 trim, 3 lining.
# Palette order matches make_shoe_atlas: upper, sole, trim, lining.
# ---------------------------------------------------------------------------

SPEC = {
    # ---- pilots (choices preserved) ----
    # White-gold closed pump; quill feathers fan off the heel counter.
    "010": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="quill",
                pal=((238, 234, 221), (226, 216, 190), (214, 176, 94), (248, 244, 236))),
    # Black velvet pump; layered petals climb the rear counter; red sole.
    "041": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="petals",
                pal=((22, 19, 27), (156, 25, 37), (56, 44, 64), (30, 25, 36))),
    # Pink/white round platform pump; white bow + ruffle at the vamp.
    "037": dict(toe="round", thick=16, heel="wedge", shaft=None, detail="bow",
                pal=((233, 184, 203), (244, 238, 232), (252, 250, 250), (250, 226, 236))),
    # Plain black pointed pump; no detail at all.
    "031": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail=None,
                pal=((16, 15, 19), (28, 25, 29), (38, 35, 42), (22, 20, 24))),
    # Teal pointed pump; faceted bamboo heel column.
    "098": dict(toe="point", thick=5, heel="bamboo", shaft=None, detail="leaf",
                pal=((24, 96, 92), (30, 50, 52), (168, 158, 96), (22, 42, 44))),
    # Black knee-high boot; pointed toe with a lifted, shaped tip.
    "090": dict(toe="curl", thick=6, heel="stiletto", shaft="knee", cuff="peak",
                detail=None,
                pal=((18, 17, 22), (26, 23, 29), (58, 48, 68), (24, 21, 28))),
    # Caramel suede thigh boot; relaxed shaft with a gentle slouch.
    "054": dict(toe="point", thick=5, heel="block", shaft="thigh", cuff="slouch",
                detail="seam", tex="suede",
                pal=((166, 116, 66), (106, 70, 40), (200, 160, 106), (140, 94, 52))),
    # Black flamenco heel; cuban heel, instep strap, red sole.
    "023": dict(toe="point", thick=6, heel="cuban", shaft=None, detail="strap",
                pal=((16, 14, 18), (158, 26, 36), (46, 36, 46), (28, 22, 28))),
    # ---- gothic / velvet ----
    # 021: black-violet pump on a curved Louis heel; comma folds on the quarters.
    "021": dict(toe="point", thick=6, heel="louis", shaft=None, detail="swirl",
                pal=((38, 24, 48), (20, 16, 24), (86, 54, 120), (30, 22, 36))),
    # 021x: festive crimson pump; scalloped lace collar and a small bow.
    "021x": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="lace",
                 pal=((96, 18, 34), (26, 18, 22), (20, 15, 22), (60, 14, 28))),
    # 090y: burgundy mid-calf boot; bat-scalloped cuff, swept wings, flare heel.
    "090y": dict(toe="point", thick=6, heel="flare", shaft="mid", cuff="bat",
                 detail="wing",
                 pal=((84, 20, 36), (40, 14, 22), (120, 30, 50), (60, 16, 28))),
    # 093: black satin ballet shoe; squared toe, criss-cross vamp ribbons.
    "093": dict(toe="square", thick=6, heel="cuban", shaft=None, detail="vampla",
                pal=((24, 22, 28), (30, 28, 32), (215, 185, 195), (30, 28, 32))),
    # 093y: black pump with a drooping feather cluster at the counter.
    "093y": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="plume",
                 pal=((18, 17, 22), (24, 22, 26), (60, 50, 70), (26, 24, 28))),
    # ---- sovereign / court ----
    # 022: ivory queen-heel pump; a sharp gold crest spikes over the vamp.
    "022": dict(toe="point", thick=6, heel="queen", shaft=None, detail="crest_v",
                pal=((236, 226, 204), (200, 180, 140), (212, 168, 84), (240, 232, 214))),
    # 022e: scarlet platform pump; twin gold crest wings off the counter.
    "022e": dict(toe="point", thick=10, heel="flare", shaft=None, detail="crest_w",
                 pal=((150, 24, 32), (60, 20, 22), (214, 172, 88), (80, 18, 24))),
    # 022x: black round pump; gold crest collar ringing the throat.
    "022x": dict(toe="round", thick=6, heel="queen", shaft=None, detail="crest_c",
                 pal=((18, 16, 22), (26, 22, 28), (206, 166, 92), (30, 26, 34))),
    # 022y: pearl platform pump; gold crest rising off the back seam.
    "022y": dict(toe="point", thick=14, heel="spool", shaft=None, detail="crest_b",
                 pal=((240, 238, 232), (210, 200, 180), (216, 178, 96), (236, 230, 220))),
    # 099: rococo pump; a petalled rosette blooms on the vamp.
    "099": dict(toe="point", thick=6, heel="louis", shaft=None, detail="rosette",
                pal=((238, 220, 215), (210, 185, 170), (210, 170, 90), (230, 210, 205))),
    # 099y: black-white spectator pump; contrast cap band and collar.
    "099y": dict(toe="round", thick=9, heel="block", shaft=None, detail="captoe",
                 pal=((235, 233, 230), (26, 24, 28), (20, 18, 22), (200, 198, 195))),
    # 034: emerald court pump; gold band ringing the throat, queen heel.
    "034": dict(toe="point", thick=8, heel="queen", shaft=None, detail=("collar", 8, 0),
                pal=((28, 80, 50), (50, 60, 40), (206, 170, 80), (36, 66, 48))),
    # 034y: black fishtail pump; three tails flare off the counter.
    "034y": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="tails",
                 pal=((16, 15, 20), (22, 20, 24), (90, 80, 100), (24, 22, 26))),
    # ---- dance / stage ----
    # 023q: oxblood T-bar pump on a flare heel; red sole.
    "023q": dict(toe="point", thick=6, heel="flare", shaft=None, detail="tbar",
                 pal=((72, 16, 24), (158, 26, 36), (40, 26, 32), (46, 16, 22))),
    # 023y: black platform dance wedge; draped swags, red sole.
    "023y": dict(toe="almond", thick=12, heel="wedge", shaft=None, detail="swag",
                 pal=((20, 16, 20), (160, 28, 38), (120, 30, 36), (28, 22, 26))),
    # 092: blue platform stiletto; one skewed instep strap.
    "092": dict(toe="point", thick=14, heel="stiletto", shaft=None, detail="xstrap",
                pal=((30, 60, 140), (20, 40, 100), (90, 120, 190), (26, 50, 110))),
    # 092y: silver pump; cut fringe hangs off the vamp band.
    "092y": dict(toe="point", thick=6, heel="flare", shaft=None, detail="fringe",
                 pal=((170, 175, 185), (120, 125, 135), (210, 215, 225), (140, 145, 155))),
    # 050: navy nautical loafer; saddle band and a small tie.
    "050": dict(toe="round", thick=8, heel="cuban", shaft=None, detail="tie",
                pal=((24, 40, 72), (210, 210, 200), (190, 50, 50), (200, 205, 215))),
    # 050y: white pump; two wide bands wrap the vamp diagonally.
    "050y": dict(toe="point", thick=6, heel="louis", shaft=None, detail="wrap",
                 pal=((238, 236, 230), (200, 195, 185), (215, 190, 150), (228, 224, 216))),
    # ---- elemental / leaf / water ----
    # 024: icy pump; three crystalline leaves stack up the vamp.
    "024": dict(toe="point", thick=5, heel="stiletto", shaft=None, detail="iceleaf",
                pal=((214, 232, 240), (190, 208, 220), (150, 190, 215), (226, 238, 244))),
    # 024y: aqua pump; a serpentine wave runs over each quarter.
    "024y": dict(toe="almond", thick=6, heel="louis", shaft=None, detail="wave",
                 pal=((88, 160, 170), (60, 110, 120), (150, 205, 210), (70, 120, 130))),
    # 052: aqua pump with a low scooped throat and a slim collar.
    "052": dict(toe="point", thick=5, heel="stiletto", shaft=None, throat=(70, 42, 12),
                detail=("collar", 5, 0),
                pal=((120, 190, 200), (80, 140, 150), (200, 230, 235), (100, 160, 170))),
    # 052y: blush satin pump; a flat knot at the vamp.
    "052y": dict(toe="round", thick=6, heel="louis", shaft=None, detail="knot",
                 pal=((225, 190, 200), (200, 170, 175), (245, 230, 235), (215, 180, 190))),
    # ---- eastern / brocade ----
    # 107: red lacquer pump on a wood platform wedge; wide wrap bands.
    "107": dict(toe="round", thick=18, heel="wedge", shaft=None, detail="wrap",
                pal=((150, 20, 26), (140, 95, 50), (40, 20, 16), (120, 24, 26))),
    # 107q: dark red lacquer almond pump; wooden block heel, crossed straps.
    "107q": dict(toe="almond", thick=12, heel="block", shaft=None, detail="cross",
                 pal=((70, 18, 24), (130, 85, 45), (170, 30, 32), (30, 24, 26))),
    # 113: indigo closed shoe; blunt upturned toe, woven vamp.
    "113": dict(toe="upturn", thick=7, heel="cuban", shaft=None, detail=("woven", 76, 8),
                pal=((60, 70, 110), (90, 70, 45), (190, 160, 110), (70, 80, 120))),
    # ---- intellectual / relaxed ----
    # 031y: black formal pump; straight grosgrain band, cuban heel.
    "031y": dict(toe="point", thick=7, heel="cuban", shaft=None, detail="band",
                 pal=((20, 19, 24), (24, 22, 26), (60, 58, 66), (26, 24, 28))),
    # 027: cream suede over-knee boot; soft rolled cuff, piped back seam.
    "027": dict(toe="round", thick=8, heel="cuban", shaft="high", cuff="soft",
                detail="seam", tex="suede",
                pal=((228, 214, 188), (170, 150, 120), (200, 180, 150), (216, 198, 170))),
    # 027y: shorter taupe suede boot; soft cuff, strap band below it.
    "027y": dict(toe="round", thick=8, heel="block", shaft="mid", cuff="soft",
                 detail="topband", tex="suede",
                 pal=((150, 126, 100), (104, 84, 62), (178, 150, 120), (130, 106, 84))),
    # ---- sweet / doll / lolita ----
    # 037y: berry pump; a gathered bustle of pleats sits on the counter.
    "037y": dict(toe="round", thick=10, heel="cuban", shaft=None, detail="bustle",
                 pal=((150, 40, 80), (90, 30, 50), (230, 180, 200), (120, 34, 64))),
    # 091: blue Mary Jane; two crossed textile instep straps.
    "091": dict(toe="round", thick=7, heel="cuban", shaft=None, detail="cross",
                pal=((60, 90, 160), (40, 60, 110), (200, 210, 230), (50, 75, 130))),
    # 091y: porcelain almond pump; scalloped blue collar.
    "091y": dict(toe="almond", thick=5, heel="spool", shaft=None, detail=("collar", 5, 4),
                 pal=((235, 238, 242), (200, 210, 220), (120, 150, 190), (220, 228, 235))),
    # 036: caramel oxford; wing flaps and open-ended flat laces.
    "036": dict(toe="round", thick=7, heel="block", shaft=None, detail="oxford",
                pal=((170, 110, 60), (120, 80, 44), (90, 58, 30), (150, 100, 58))),
    # 036y: coffee closed sling; strap hugs the back collar.
    "036y": dict(toe="almond", thick=6, heel="spool", shaft=None, detail="sling",
                 pal=((96, 64, 44), (70, 48, 32), (130, 92, 64), (80, 54, 38))),
    # 044: thick-soled black round shoe; broad saddle band.
    "044": dict(toe="round", thick=16, heel="block", shaft=None, detail="saddle",
                pal=((22, 21, 26), (30, 28, 32), (48, 46, 54), (28, 26, 30))),
    # 044y: formal maid pump; instep strap and a white throat frill.
    "044y": dict(toe="round", thick=6, heel="cuban", shaft=None, detail="maid",
                 pal=((18, 17, 22), (24, 22, 26), (240, 238, 240), (26, 24, 28))),
    # 048y: mint platform loafer; wedge sole, wide saddle band.
    "048y": dict(toe="round", thick=14, heel="wedge", shaft=None, detail="saddle",
                 pal=((170, 220, 195), (140, 190, 170), (235, 245, 240), (150, 200, 175))),
    # 039y: purple laced ankle boot; scalloped cuff, flare heel.
    "039y": dict(toe="point", thick=6, heel="flare", shaft="ankle", cuff="scallop",
                 detail="laces",
                 pal=((92, 58, 120), (56, 38, 74), (170, 140, 200), (70, 46, 92))),
    # ---- fox / tailored ----
    # 054y: brown knee riding boot; flat top, block heel, band below the cuff.
    "054y": dict(toe="round", thick=8, heel="block", shaft="knee", cuff="flat",
                 detail="topband",
                 pal=((96, 60, 32), (60, 38, 22), (140, 95, 55), (80, 50, 28))),
    # 163: cherry round chunky pump; instep strap.
    "163": dict(toe="round", thick=10, heel="block", shaft=None, detail="strap",
                pal=((160, 30, 50), (100, 24, 36), (200, 90, 100), (130, 28, 44))),
    # ---- glass / avant-garde ----
    # 100: steel pump on a flat blade heel; angular fins, square toe.
    "100": dict(toe="square", thick=8, heel="blade", shaft=None, detail="fin",
                pal=((120, 130, 140), (60, 66, 74), (180, 195, 210), (90, 98, 108))),
    # 049: grey lace-up platform boot; flat cuff, wedge column.
    "049": dict(toe="round", thick=16, heel="wedge", shaft="mid", cuff="flat",
                detail="laces",
                pal=((70, 72, 80), (40, 42, 48), (170, 175, 190), (54, 56, 64))),
    # 049y: black sharp mid boot; spear-point cuff, fin, stiletto.
    "049y": dict(toe="point", thick=5, heel="stiletto", shaft="mid", cuff="spear",
                 detail="fin",
                 pal=((14, 14, 18), (20, 18, 22), (70, 66, 80), (22, 20, 24))),
    # ---- peacock / couture ----
    # 033: peacock pump; an eye-fold fan rises off the counter.
    "033": dict(toe="point", thick=6, heel="stiletto", shaft=None, detail="peacock",
                pal=((16, 84, 88), (20, 50, 56), (56, 110, 120), (18, 44, 50))),
    # 033y: jade round pump; flat knot at the vamp, spool heel.
    "033y": dict(toe="round", thick=6, heel="spool", shaft=None, detail="knot",
                 pal=((96, 160, 128), (60, 100, 80), (210, 220, 200), (80, 120, 96))),
    # ---- tropical / sari ----
    # 097: straw woven wedge; three-band weave over the vamp.
    "097": dict(toe="round", thick=14, heel="wedge", shaft=None, detail=("woven", 72, 9),
                pal=((200, 170, 120), (150, 120, 80), (160, 110, 60), (180, 150, 105))),
    # 097y: coral woven wedge; tighter weave set higher on the vamp.
    "097y": dict(toe="round", thick=12, heel="wedge", shaft=None, detail=("woven", 80, 7),
                 pal=((190, 110, 80), (140, 90, 60), (220, 170, 130), (160, 95, 65))),
    # ---- adult witch / princess ----
    # 025y: rose princess pump; small rosette and a low bow.
    "025y": dict(toe="round", thick=8, heel="spool", shaft=None, detail="rose",
                 pal=((232, 150, 170), (220, 180, 185), (250, 230, 235), (240, 200, 210))),
}


def _stations(code):
    """Per-design last stations (mm): base _PROFILE plus toe/sole deltas."""
    s = np.array(cs._PROFILE, float)
    spec = SPEC[code]
    if spec["toe"] == "point":
        s[-4:, 0] = [134, 147, 155, 158]
        s[-4:, 2] = [32, 23, 13, 1]
    elif spec["toe"] == "round":
        s[-4:, 0] = [129, 141, 148, 151]
        s[-4:, 2] = [35, 29, 19, 1]
        s[-4:, 6] = [39, 35, 29, 22]
    elif spec["toe"] == "curl":
        # Pointed toe with the tip swept up: the shaped witch-tip silhouette.
        s[-4:, 0] = [134, 149, 158, 164]
        s[-4:, 2] = [31, 22, 11, 1]
        s[-3:, 6] += [3, 7, 13]
        s[-2:, 3] += [2, 5]
    elif spec["toe"] == "almond":
        # Soft taper between round and point.
        s[-4:, 0] = [131, 143, 150, 152]
        s[-4:, 2] = [33, 26, 17, 2]
        s[-4:, 6] = [38, 33, 26, 20]
    elif spec["toe"] == "square":
        # Blunt squared front for ballet/glass looks.
        s[-4:, 0] = [130, 140, 146, 148]
        s[-4:, 2] = [34, 28, 20, 7]
        s[-4:, 6] = [38, 33, 26, 21]
    elif spec["toe"] == "upturn":
        # Blunt upturned eastern toe: wider tip swept higher than "curl".
        s[-4:, 0] = [130, 142, 150, 154]
        s[-4:, 2] = [34, 27, 18, 8]
        s[-3:, 6] += [5, 11, 18]
        s[-2:, 3] += [2, 6]
    # Same throat/vamp clamps as the stock loft: the opening always ends at
    # z=68 and the vamp stays a closed shell ahead of it. A spec may deepen
    # the scoop (a lower lip on the instep) but never past the closed vamp.
    lip = spec.get("throat", (82, 55, 25))
    s[:, 5] = np.minimum(s[:, 5], np.interp(s[:, 0], [18, 38, 55, 68],
                                            [*lip, 0]))
    s[:, 6] = np.maximum(s[:, 6], np.interp(s[:, 0], [0, 38, 55, 68, 87, 117, 180],
                                            [0, 64, 59, 54, 46, 40, 18]))
    s[:, 6] = np.maximum(s[:, 6], s[:, 3] + spec["thick"] + 2)
    return s


def _shell(m, code):
    """Pump loft (sole->rim sections, welt, caps, instep throat). Ported from
    couture_shoes._pump so the shell keeps the proven foot fit."""
    stations = _stations(code)
    spec = SPEC[code]
    thickness = spec["thick"]
    count = (22, 18, 12, 8, 6)[m.level]
    neck = np.linspace(0, 9, count + 1)
    for k in (1, 4):
        neck[np.argmin(abs(neck - k))] = k
    toe = np.linspace(9, 18, (24, 19, 13, 8, 6)[m.level])[1:]
    stations = cs._sample(np.column_stack((np.arange(len(stations)), stations)),
                          np.r_[neck, toe])
    steps = (10, 8, 6, 4, 3)[m.level]
    cross, seat = [], []
    for z, x, w, base, _, angle, rim in stations:
        a = math.radians(angle)
        theta = np.linspace(a, math.pi / 2, steps + 1)
        dx = w * np.sin(theta)
        y = base + thickness + (rim - base - thickness) * np.cos(theta) / math.cos(a)
        right = list(zip(x + dx, y, [z] * len(y)))
        left = list(zip(x - dx[::-1], y[::-1], [z] * len(y)))
        sole = [(x + w * .94, base, z), (x - w * .94, base, z)]
        row = m.row(right + sole + (left if angle else left[:-1]))
        if not angle:
            row.append(row[0])
        cross.append(row)
        if -65 <= z <= -22:
            seat.append(row[steps + 1:steps + 3])

    for j, (a, b) in enumerate(zip(cross, cross[1:])):
        m.join(a[:steps + 1], b[:steps + 1], 0)
        m.join(a[steps:steps + 2], b[steps:steps + 2], 1)
        if not -65 <= stations[j, 0] < -22:
            m.join(a[steps + 1:steps + 3], b[steps + 1:steps + 3], 1)
        m.join(a[steps + 2:steps + 4], b[steps + 2:steps + 4], 1)
        m.join(a[steps + 3:], b[steps + 3:], 0)
    m.seat = [r for r, l in seat] + [l for r, l in reversed(seat)]

    for j in (0, -1):
        z, x, _, base, _, _, rim = stations[j]
        centre, = m.row([(x, (base + rim) / 2, z)])
        cap = cross[j] if j == 0 else cross[j][::-1]
        for a, b in zip(cap, cap[1:]):
            m.face(centre, a, b, 0)

    opening = [r[0] for r in cross[:count + 1]] + [r[-1] for r in cross[count - 1:0:-1]]
    x, y, z = np.asarray(m.points)[opening].T
    axis = np.interp(z, stations[:, 0], stations[:, 1])
    m.throat = (np.asarray(m.points)[opening], axis)  # trim anchor + ring count
    if spec["shaft"]:
        edge = _shaft(m, opening, code)
    else:
        edge = opening
    # Turn down into the actual footbed. No horizontal sheet through the vamp.
    lip = m.row(zip(axis + (x - axis) * .94, y - 1, z * .96))
    m.loop(edge, lip, 3, returning=bool(spec["shaft"]))
    height = np.interp(z * .91, stations[:, 0], stations[:, 3]) + thickness + 1
    bed = m.row(zip(axis + (x - axis) * .82, height, z * .91))
    m.loop(lip, bed, 3)
    m.join(bed[:count + 1], bed[:1] + bed[:count - 1:-1], 3)


# ---------------------------------------------------------------------------
# Shafts. Rows are (y, cx, cz, rx, rz) in mm, same convention as
# couture_shoes._profiles: the collar follows the terminal section vertically.
# ---------------------------------------------------------------------------

_SHAFT_ROWS = {
    # Knee-high (090, 054y): under the knee cap.
    "knee": [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46),
             (149, 88, -20, 33, 41), (190, 90, -21, 33, 40), (235, 92, -23, 36, 42),
             (305, 93, -26, 50, 59), (358, 94, -28, 54, 64), (400, 94, -30, 58, 67),
             (435, 93, -28, 60, 70)],
    # Thigh (054): relaxed column to mid-thigh with a gentle slouch. Top radii
    # clear the untucked upper thigh (~64mm radius at y=.60).
    "thigh": [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46),
              (149, 88, -20, 34, 41), (200, 90, -22, 34, 42), (255, 92, -24, 40, 47),
              (310, 93, -26, 46, 54), (365, 94, -28, 52, 60), (420, 95, -30, 58, 66),
              (475, 95, -31, 63, 70), (525, 95, -30, 66, 73), (575, 94, -27, 72, 78),
              (610, 94, -24, 72, 80)],
    # Over-knee (027): fuller tall column, still inside the '928' tuck.
    "high": [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46),
             (149, 88, -20, 34, 41), (200, 90, -21, 35, 42), (255, 92, -23, 42, 49),
             (310, 93, -26, 48, 55), (365, 94, -29, 54, 62), (420, 95, -31, 60, 68),
             (475, 96, -30, 66, 74), (525, 95, -28, 70, 77), (560, 94, -25, 71, 78)],
    # Mid-calf (027y, 049, 049y, 090y).
    "mid": [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46),
            (149, 88, -20, 34, 41), (200, 90, -22, 37, 44), (255, 92, -25, 42, 50),
            (300, 94, -28, 46, 54)],
    # Ankle (039y).
    "ankle": [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46),
              (150, 88, -20, 34, 41), (200, 91, -23, 37, 45), (240, 93, -25, 40, 48)],
}


_CUFF_PAD = {"knee": 10, "thigh": 8, "high": 10, "mid": 6, "ankle": 8}


def _cuff(code, angle):
    rows = _SHAFT_ROWS[SPEC[code]["shaft"]]
    y = rows[-1][0] + _CUFF_PAD[SPEC[code]["shaft"]]
    style = SPEC[code]["cuff"]
    if style == "peak":
        # 090: front peak, clean back.
        return y + 14 * (1 - np.cos(angle)) / 2 + 4 * np.sin(angle) ** 2
    if style == "slouch":
        # 054: relaxed, slightly irregular slouch cuff.
        return y + 9 + 7 * np.cos(2 * angle)
    if style == "soft":
        # Suede boots: low even roll.
        return y + 8 + 4 * np.cos(2 * angle)
    if style == "flat":
        # Riding/lace-up: near-level top edge.
        return y + 2 * np.cos(2 * angle)
    if style == "scallop":
        # Six even scallops around the opening.
        return y + 4 + 4 * (1 - np.cos(6 * angle)) / 2
    if style == "bat":
        # Three deep scallops: a bat-wing edge.
        return y + 2 + 7 * (1 - np.cos(3 * angle)) / 2
    # "spear": one narrow sharp spike at the front.
    return y + 3 + 26 * (.5 - .5 * np.cos(angle)) ** 3


def cuff_height(code):
    """Minimum height of the boot opening in metres, pre-lift."""
    return float(_cuff(code, np.array([0, np.pi / 2, np.pi])).min()) / 1000


def _profiles(code):
    return np.asarray(_SHAFT_ROWS[SPEC[code]["shaft"]], float)


def _slouch(m, code):
    """054 only: relax the shaft mid-section so the column doesn't read rigid.
    Displacement is strictly OUTWARD along the ring radius — the 2.6mm lining
    wall must never show through the outer wall."""
    if code != "054":
        return
    for p in m.points:
        if p[1] < 260 or p[1] > 540:
            continue
        s = math.sin((p[1] - 260) / 280 * math.pi)  # 0 at edges, 1 mid-shaft
        dx, dz = p[0] - 93, p[2] + 27
        r = max(math.hypot(dx, dz), 1e-6)
        a = math.atan2(dx, -dz)  # azimuth around the column axis
        out = s * (1.4 + 1.2 * math.sin(3 * a) + 0.7 * math.sin(5 * a + 1.3))
        p[0] += dx / r * max(out, 0.0)
        p[2] += dz / r * max(out, 0.0)


def _shaft(m, opening, code):
    """Boot shaft loft + rolled cuff + lining return. Ported from
    couture_shoes._shaft with per-design profile/cuff tables."""
    angle = np.arange(len(opening)) * (2 * np.pi / len(opening))
    sin, cos = np.sin(angle), np.cos(angle)
    knots = _profiles(code)
    levels = knots[2:, 0]
    if m.level == 0:
        levels = np.sort(np.r_[levels, (levels[1:] + levels[:-1]) / 2])
    elif m.level >= 3:
        keep = {"thigh": (0, 2, 4, 6, -1) if m.level == 3 else (0, 3, 6, -1),
                "high": (0, 2, 4, 6, -1) if m.level == 3 else (0, 3, 6, -1),
                "knee": (0, 2, 4, -1) if m.level == 3 else (0, 3, -1),
                "mid": (0, 1, 2, -1) if m.level == 3 else (0, 2, -1),
                "ankle": (0, -1) if m.level == 3 else (0, -1)}[SPEC[code]["shaft"]]
        levels = levels[list(keep)]

    outer, inner = [], []
    for y in [96 + 8 * cos, *(np.full_like(angle, h) for h in levels)]:
        x, z, rx, rz = cs._sample(knots, y).T
        outer.append(np.column_stack((x + rx * sin, y, z - rz * cos)))
        inner.append(np.column_stack((x + (rx - 2.6) * sin, y, z - (rz - 2.6) * cos)))
    top = _cuff(code, angle)
    front = len(opening) // 2
    m.front = np.array([m.points[opening[front]], *(r[front] for r in outer),
                        (x[front], top[front], z[front] + rz[front])])
    m.rear = np.array([m.points[opening[0]], *(r[0] for r in outer),
                       (x[0], top[0], z[0] - rz[0])])
    edge = opening
    for row in outer:
        next_edge = m.row(row)
        m.loop(edge, next_edge, 0)
        edge = next_edge

    _slouch(m, code)  # relax mid-shaft radii before the cuff folds over

    if m.level < 3:
        fold = [(0, 0), (1.7, 0), (2.35, .28), (2.6, .8)]
    else:
        fold = [(0, 0), (2.6, 0)]
    for inset, drop in fold:
        next_edge = m.row(zip(x + (rx - inset) * sin, top - drop, z - (rz - inset) * cos))
        m.loop(edge, next_edge, 0)
        edge = next_edge
    for row in reversed(inner):
        next_edge = m.row(row)
        m.loop(edge, next_edge, 3, returning=True)
        edge = next_edge
    return edge


# ---------------------------------------------------------------------------
# Heels. Each design's column differs; the seat join is the proven one.
# Levels: (y, rx, rz, zoff, region). y=0 reaches the ground.
# ---------------------------------------------------------------------------

def _heel_levels(kind, y_top):
    if kind == "stiletto":
        return [(y_top, .0145, .0175, .002, 0), (y_top * .78, .0092, .0108, -.001, 0),
                (y_top * .50, .0062, .0072, -.003, 0), (.011, .0052, .0058, -.004, 1),
                (0, .0050, .0055, -.004, 1)]
    if kind == "cuban":
        # Wider flamenco column, straighter sides.
        return [(y_top, .0170, .0210, .004, 0), (y_top * .70, .0135, .0170, .001, 0),
                (y_top * .45, .0115, .0150, -.001, 0), (.012, .0105, .0140, -.002, 1),
                (0, .0100, .0135, -.002, 1)]
    if kind == "block":
        # Chunky suede-friendly block.
        return [(y_top, .0190, .0230, .005, 0), (y_top * .60, .0170, .0210, .002, 0),
                (.012, .0160, .0190, 0, 1), (0, .0150, .0180, 0, 1)]
    if kind == "wedge":
        # Platform wedge: the whole column reads as sole. Keep the top ring
        # inside the seat boundary so the join cone doesn't flip.
        return [(y_top, .0165, .0230, .004, 0), (y_top * .60, .0200, .0270, .004, 0),
                (.012, .0200, .0260, .001, 1), (0, .0190, .0250, 0, 1)]
    if kind == "bamboo":
        # Stacked segments pinched between wider nodes.
        return [(y_top, .0120, .0140, .002, 2), (y_top * .90, .0080, .0090, 0, 2),
                (y_top * .86, .0105, .0120, 0, 2), (y_top * .64, .0075, .0085, 0, 2),
                (y_top * .60, .0100, .0110, 0, 2), (y_top * .40, .0075, .0085, 0, 2),
                (y_top * .36, .0100, .0110, 0, 2), (.014, .0075, .0085, 0, 2),
                (.010, .0090, .0100, 0, 2), (0, .0090, .0100, 0, 1)]
    if kind == "louis":
        # Curved column: bows forward under the arch, flares into the tip.
        return [(y_top, .0130, .0160, .004, 0), (y_top * .72, .0080, .0095, .010, 0),
                (y_top * .48, .0058, .0070, .008, 0), (y_top * .30, .0068, .0084, .002, 0),
                (.012, .0080, .0100, -.004, 1), (0, .0088, .0110, -.005, 1)]
    if kind == "queen":
        # Court heel: pinched waist flaring to a broad base.
        return [(y_top, .0150, .0185, .003, 0), (y_top * .66, .0090, .0110, -.001, 0),
                (y_top * .40, .0064, .0076, -.003, 0), (.012, .0130, .0160, -.002, 1),
                (0, .0140, .0175, -.003, 1)]
    if kind == "flare":
        # Dance flare: slim throat spreading into a steady foot.
        return [(y_top, .0125, .0150, .002, 0), (y_top * .62, .0068, .0082, -.001, 0),
                (.012, .0120, .0148, 0, 1), (0, .0135, .0165, -.001, 1)]
    if kind == "blade":
        # Flat blade: knife-thin across, deep front-to-back.
        return [(y_top, .0050, .0240, .006, 0), (y_top * .62, .0042, .0260, .004, 0),
                (.012, .0040, .0270, .001, 1), (0, .0045, .0280, 0, 1)]
    # "spool": hourglass column, slim waist and an easy base.
    return [(y_top, .0125, .0155, .002, 0), (y_top * .62, .0076, .0090, 0, 0),
            (y_top * .38, .0068, .0080, -.001, 0), (.012, .0102, .0124, -.001, 1),
            (0, .0116, .0142, -.002, 1)]


_HEEL_SCALE = {"stiletto": .86, "cuban": .95, "block": 1.0, "wedge": 1.05,
               "bamboo": .9, "louis": .9, "queen": 1.0, "flare": .92,
               "blade": 1.0, "spool": .95}


def _heel(m, g, code):
    """Seat + column, one manifold. Ported from couture_shoes._heel with a
    per-design ring stack instead of the single needle profile."""
    spec = SPEC[code]
    n = (20, 16, 12, 8, 6)[m.level]
    shape = np.asarray(m.points)[m.seat]
    z, y = shape[:len(shape) // 2, [2, 1]].T
    height = np.interp(-46, z, y) / 1000 + cs.HEEL_RISE

    # Build the ring column in metres, then mirror make_needle_heel_geometry's
    # packaging so the join block below stays identical.
    levels = _heel_levels(spec["heel"], height)
    P, N, tris, regs = [], [], [], []
    rings = []
    for yv, rx, rz, zoff, _ in levels:
        ring = []
        for k in range(n):
            ang = 2.0 * np.pi * k / n
            dx, dz = math.cos(ang), math.sin(ang)
            ring.append(len(P))
            P.append([.087 + dx * rx, yv, -.048 + zoff + dz * rz])
            N.append([dx, 0.0, dz])
        rings.append(ring)
    for r in range(len(rings) - 1):
        rg = levels[r][4]
        for k in range(n):
            kn = (k + 1) % n
            a, b, c, d = rings[r][k], rings[r + 1][k], rings[r + 1][kn], rings[r][kn]
            tris.append((a, b, c)); regs.append(rg)
            tris.append((a, c, d)); regs.append(rg)
    bc_i = len(P)
    P.append([.087, 0.0, -.048 - .004])
    N.append([0.0, -1.0, 0.0])
    for k in range(n):
        kn = (k + 1) % n
        tris.append((bc_i, rings[-1][kn], rings[-1][k])); regs.append(1)

    p = np.asarray(P, np.float32)
    i = np.asarray(tris, np.int64)
    # Outward winding
    fn = np.cross(p[i[:, 1]] - p[i[:, 0]], p[i[:, 2]] - p[i[:, 0]])
    flip = (fn * np.asarray(N, np.float32)[i[:, 0]]).sum(axis=1) < 0
    i[flip] = i[flip][:, [0, 2, 1]]

    scale = _HEEL_SCALE[spec["heel"]]
    if spec["toe"] == "round" and spec["heel"] != "wedge":
        scale = np.interp(p[:, 1], [0, .012, .044, height], [2.55, 2.2, 1.5, 1.12])
    p[:, 0] = .087 + (p[:, 0] - .087) * scale
    p[:, 2] = -.048 + (p[:, 2] + .048) * scale
    # The low column must stay inside the constant-lift zone (z <= -.027)
    # or its widened front edge dips below y=0 after raise_arch — and it
    # must read as a rear column, not a midfoot shelf.
    low = p[:, 1] < .013
    p[low, 2] = np.minimum(p[low, 2], -.028)
    # Constant-lift zone: drop so the tip lands at y=0 after raise_arch.
    p[:, 1] -= cs.HEEL_RISE
    p *= 1000
    p[:n, 2] = -46 + (p[:n, 2] + 46) * .92
    p[:n, 1] = np.interp(p[:n, 2], z, y)
    start = len(m.points)
    m.points.extend(p)
    m.faces.extend(i + start)
    m.regions.extend(regs)

    mid = (shape + np.roll(shape, -1, axis=0)) / 2
    azimuth = np.arctan2(mid[:, 2] + 46, mid[:, 0] - 87)
    at = np.rint(azimuth * n / (2 * np.pi)).astype(int) % n
    for j, a in enumerate(m.seat):
        b = m.seat[(j + 1) % len(m.seat)]
        k = at[j]
        m.face(a, b, start + k, 1)
        for step in range((at[(j + 1) % len(at)] - k) % n):
            m.face(b, start + (k + step + 1) % n, start + (k + step) % n, 1)


# ---------------------------------------------------------------------------
# Details: geometric trims only — no rings, ankle ornaments or open work.
# ---------------------------------------------------------------------------

def _fold(m, root, tip, spread, ridge, region):
    """Tapered panel with a raised spine and two lit facets (atelier.fold)."""
    a, b = np.asarray(root, float), np.asarray(tip, float)
    mid = a * .43 + b * .57
    rows = [[a] * 3, [mid - spread, mid + ridge, mid + spread], [b] * 3]
    m.grid(rows, region)
    m.grid(rows, region, True)


def _bow(m, x, y, z, size, region):
    """Folded loops + tails at the vamp; knot is a fold, not a jewel."""
    for side in (-1, 1):
        path = []
        for dx, dy, dz, r in [(0, 0, 0, 3), (10, 6, -2, 6), (22, 8, 0, 10),
                              (26, 5, 3, 9), (22, 2, 6, 8), (12, -1, 5, 5), (0, 0, 1, 3)]:
            path.append([(x + size * dx * side, y + size * (dy + s * r * .65),
                          z + size * (dz - s * r * .76)) for s in (-1, 1)])
        m.grid(path, region)
        m.grid(path, region, True)
        tail = [(x + size * side * dx, y + dy * size, z + dz * size)
                for dx, dy, dz in [(1, 0, 0), (10, -3, 8), (19, -9, 16)]]
        m.ribbon(tail, 7 * size, [side, .4, -.6], region)
    _fold(m, [x - 3, y, z + 3], [x + 3, y, z + 3], [0, 3, 0], [0, 2, 0], region)


def _instep(m, z, skew, width, region):
    """Bridge over the instep terminating in the sidewall on both sides."""
    path = []
    for t in np.linspace(-1, 1, [17, 15, 13, 11, 9][m.level]):
        depth = z + skew * t
        arch = max(0, 1 - t * t) ** .45
        height = np.interp(depth, [17, 32, 48, 65, 78], [119, 100, 84, 69, 59])
        sidewall = np.interp(depth, [20, 38, 55, 70], [38, 42, 45, 45])
        floor = np.interp(depth, [20, 38, 55, 70], [37, 28, 23, 24])
        path.append([85 + sidewall * t, floor + (height - floor) * arch, depth])
    m.ribbon(path, width, [0, -.62, 1], region)


def _frill(m, z, y, width, region):
    """Pleats with real depth and a scalloped outer edge."""
    rows = []
    for t in np.linspace(-1, 1, [33, 25, 17, 13, 9][m.level]):
        fold = math.cos(8 * math.pi * t)
        h = y - 9 * t * t
        rows.append([(84 + t * width, h, z),
                     (84 + t * (width + 4), h + 5 + fold * 2, z + 6),
                     (84 + t * (width + 7), h + 3 + fold * 3, z + 13 + fold * 2)])
    m.grid(rows, region)
    m.grid(rows, region, True)


def _collar(m, rise, waves, region):
    """Band hugging the throat opening; `waves` scallops its free edge.
    Anchored on the lip polyline stashed by _shell."""
    pts, axis = m.throat
    t = np.linspace(0, 1, len(pts))
    low = np.column_stack((axis + (pts[:, 0] - axis) * 1.01, pts[:, 1] + 1.0,
                           pts[:, 2] * 1.01))
    wave = 1.0 + .4 * (1 - np.cos(waves * 2 * np.pi * t)) / 2 if waves else 1.0
    up = rise * wave
    top = np.column_stack((axis + (pts[:, 0] - axis) * 1.07, pts[:, 1] + up,
                           pts[:, 2] * 1.03))
    m.grid([low, top], region)
    m.grid([low, top], region, True)


def _rosette(m, c, rad, lift, petals, region):
    """A flat flower of tapered folds radiating over the vamp."""
    for k in range(petals):
        a = 2 * np.pi * k / petals
        _fold(m, c, [c[0] + rad * np.cos(a), c[1] + lift,
                     c[2] + rad * .72 * np.sin(a)],
              [-3 * np.sin(a), 1.6, 2 * np.cos(a)], [0, 4, 0], region)
    _fold(m, [c[0] - 3, c[1], c[2]], [c[0] + 3, c[1], c[2]],
          [0, 3, 0], [0, 3, 0], region)


def _laces(m, region):
    """Crossed flat laces climbing the shaft's front seam polyline."""
    f = np.asarray(m.front)
    levels = np.linspace(f[1, 1] + 6, f[-1, 1] - 4, (5, 4, 4, 3, 3)[m.level])
    lace = np.column_stack([np.interp(levels, f[:, 1], v) for v in f.T])
    for s in (-1, 1):
        for a, b in zip(lace, lace[1:]):
            m.ribbon([(a[0] + s * 10, a[1], a[2] + 2),
                      ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + 3),
                      (b[0] - s * 10, b[1], b[2] + 2)], 3.4, [1, s * .5, 0], region)


def _shaft_band(m, code, y, w, region):
    """A strap ringing the shaft at height y (riding/utility band)."""
    n = len(m.throat[0])
    angle = np.arange(n) * (2 * np.pi / n)
    sin, cos = np.sin(angle), np.cos(angle)
    prof = _profiles(code)
    rows = []
    for yy in (y + w, y):
        x, z, rx, rz = cs._sample(prof, np.asarray([yy])).T
        rows.append(np.column_stack((x + (rx + 1.2) * sin, np.full(n, yy),
                                     z - (rz + 1.2) * cos)))
    m.grid(rows, region)
    m.grid(rows, region, True)


def _fringe(m, z, y, n, region):
    """Cut fringe hanging off a vamp band (dance)."""
    count = n if m.level < 3 else max(3, n - 3)
    for j in range(count):
        x = 84 - 18 + j * (36 / (n - 1))
        m.ribbon([(x, y, z), (x + (j % 2 * 2 - 1) * 2, y - 14, z + 2),
                  (x, y - 24, z + 4)], 3.4, [1, 0, 0], region)


def _woven(m, z0, w, region):
    """Over-under weave: three ribbons alternating slant across the vamp."""
    for j in range(3):
        z = z0 + j * 9
        s = 1 if j % 2 == 0 else -1
        m.ribbon([(84 - 18, 44 + j * 3, z + 5 * s), (84, 47 + j * 3, z),
                  (84 + 18, 44 + j * 3, z - 5 * s)], w, [0, .8, .4],
                 region if j % 2 == 0 else 0)


def _oxford(m):
    """Wing flaps + open-ended flat laces (ported from the '944' oxford)."""
    for s in (-1, 1):
        flap = [[(85 + s * 34, 36, 81), (85 + s * 44, 28, 61)],
                [(85 + s * 12, 59, 73), (85 + s * 38, 53, 53)],
                [(85 + s * 9, 85, 46), (85 + s * 34, 74, 35)]]
        m.grid(flap, 3, s < 0)
        m.grid(flap, 3, s > 0)
        for j in range(3):
            m.ribbon([(85 + s * 13, 60 + 8 * j, 72 - 8 * j),
                      (85, 68 + 8 * j, 68 - 8 * j),
                      (85 - s * 13, 68 + 8 * j, 64 - 8 * j)], 3.7, [0, 1, 1], 2)


def _adorn(m, code):
    detail = SPEC[code]["detail"]
    kind, arg = (detail[0], detail[1:]) if isinstance(detail, tuple) else (detail, ())
    if detail == "quill":
        # 010: white quill feathers fanning back off the heel counter, one
        # gold-shafted blade for the trim read.
        n_feather = 3 if m.level < 3 else 2
        for s in (-1, 1):
            for j in range(n_feather):
                root = [84 + s * (6 + 4 * j), 58 + 4 * j, -52 - 4 * j]
                tip = [84 + s * (30 + 9 * j), 96 + 7 * j - 6 * j, -88 - 13 * j]
                _fold(m, root, tip, [s * 4, 2, 8], [0, 6, -2], 2 if j == 1 else 0)
    elif detail == "petals":
        # 041: layered velvet petals climbing the rear counter.
        tiers = [(0, 0), (7, 9)] if m.level < 3 else [(4, 4)]
        for dy, dz in tiers:
            for s in (-1, 1):
                _fold(m, [84 + s * 4, 44 + dy * .3, -60 - dz * .4],
                      [84 + s * 20, 74 + dy, -78 - dz],
                      [s * 7, 1, 6], [0, 7, -6], 3 if (s > 0) == (dy == 0) else 0)
            _fold(m, [84, 46 + dy * .3, -62 - dz * .4], [84, 80 + dy, -82 - dz],
                  [6, 1, 5], [0, 8, -7], 0)
    elif detail == "bow":
        # 037: white bow on the vamp with a ruffle above it.
        _bow(m, 84, 50, 96, 1.15, 2)
        if m.level < 3:
            _frill(m, 106, 44, 24, 2)
    elif detail == "leaf":
        # 098: slim swept trim leaf on each quarter — eastern, no band.
        for s in (-1, 1):
            _fold(m, [83 + s * 2, 44, 98], [83 + s * 34, 60, 70],
                  [s * 5, 3, 9], [0, 7, 0], 2)
    elif detail == "seam":
        # 054: piped back seam running up the slouch.
        path = [[p[0], p[1] + 1, p[2] - 2] for p in m.rear]
        m.ribbon(path, 4.5, [1, 0, 0], 2)
    elif detail == "strap":
        # 023/163: low instep strap — a shoe strap, not an ankle ornament.
        _instep(m, 50, 0, 9, 0)
    elif detail == "swirl":
        # 021: curved comma folds sweeping each quarter.
        for s in (-1, 1):
            _fold(m, [84 + s * 6, 44, 92], [84 + s * 32, 52, 62],
                  [s * 4, 3, 8], [0, 6, 1], 2)
            _fold(m, [84 + s * 8, 46, 88], [84 + s * 24, 50, 68],
                  [s * 3, 2, 6], [0, 5, 0], 0)
    elif detail == "lace":
        # 021x: scalloped lace edge around the throat + a small bow.
        _collar(m, 7, 5, 2)
        _bow(m, 84, 48, 92, .8, 2)
    elif detail == "crest_v":
        # 022: crown spike over the vamp flanked by two lower blades.
        _fold(m, [84, 46, 86], [84, 92, 62], [5, 1, 4], [0, 11, -6], 2)
        for s in (-1, 1):
            _fold(m, [84 + s * 10, 46, 84], [84 + s * 22, 78, 68],
                  [s * 4, 1, 3], [0, 8, -4], 2)
    elif detail == "crest_w":
        # 022e: twin crest wings off the counter.
        for s in (-1, 1):
            _fold(m, [84 + s * 8, 58, -56], [84 + s * 42, 98, -72],
                  [s * 5, 2, 6], [0, 9, -3], 2)
            _fold(m, [84 + s * 4, 52, -58], [84 + s * 26, 82, -80],
                  [s * 4, 1, 5], [0, 7, -4], 0)
    elif detail == "crest_c":
        # 022x: crest collar ringing the throat + front spike.
        _collar(m, 6, 0, 2)
        _fold(m, [84, 50, 88], [84, 86, 68], [4, 1, 3], [0, 9, -5], 2)
    elif detail == "crest_b":
        # 022y: crest rising off the back seam.
        _fold(m, [84, 56, -60], [84, 104, -82], [4, 1, 4], [0, 10, -7], 2)
        for s in (-1, 1):
            _fold(m, [84 + s * 6, 54, -58], [84 + s * 18, 88, -78],
                  [s * 3, 1, 3], [0, 8, -5], 2)
    elif detail == "tbar":
        # 023q: vamp seam band meeting a low instep strap — a T-bar.
        m.ribbon([(84, 40, 108), (84, 46, 88), (84, 56, 68), (85, 68, 52)],
                 4.5, [1, 0, 0], 2)
        _instep(m, 46, 0, 8, 0)
    elif detail == "swag":
        # 023y: two diagonal drapes across the vamp.
        m.ribbon([(64, 52, 88), (84, 46, 80), (102, 40, 66)], 11, [0, .5, 1], 2)
        m.ribbon([(66, 46, 100), (84, 40, 92), (100, 36, 78)], 9, [0, .5, 1], 0)
    elif detail == "iceleaf":
        # 024: three crystalline leaves stack up the vamp centre.
        for j in range(3):
            _fold(m, [84, 42 + j * 3, 100 - j * 12],
                  [84, 50 + j * 5, 88 - j * 12], [3 + j, 1, 2], [0, 6, -3], 2)
    elif detail == "wave":
        # 024y: serpentine wave ribbon over each quarter.
        for s in (-1, 1):
            t = np.linspace(0, 1, 7)
            path = np.column_stack((84 + s * (8 + 26 * t), 46 + 4 * t +
                                    5 * np.sin(3 * np.pi * t), 96 - 32 * t))
            m.ribbon(path.tolist(), 4.5, [s * .4, .8, 0], 2)
    elif detail == "rose":
        # 025y: small rosette over a low bow.
        _rosette(m, (84, 48, 94), 11, 5, 5, 2)
        _bow(m, 84, 42, 108, .62, 0)
    elif detail == "knot":
        # 033y/052y: two folds crossing into a flat knot.
        sz = 1.0 if code == "033y" else 1.25
        for s in (-1, 1):
            _fold(m, [84 - s * 13 * sz, 46, 88 + 5 * s],
                  [84 + s * 13 * sz, 46, 88 - 5 * s], [s * 2, 3, 5], [0, 4, 0], 2)
        _fold(m, [84 - 4, 48, 90], [84 + 4, 48, 90], [0, 3, 0], [0, 3, 0], 2)
    elif detail == "peacock":
        # 033: eye-fold fan rising off the counter.
        for j in range(-2, 3):
            _fold(m, [84 + j * 3, 56, -56],
                  [84 + j * 11, 84 + 6 * (2 - abs(j)), -74 - 7 * abs(j)],
                  [np.sign(j) * 4 if j else 3, 1, 4], [0, 7, -4],
                  2 if j % 2 else 0)
    elif detail == "band":
        # 031y: straight grosgrain band across the instep.
        _instep(m, 62, 0, 10, 2)
    elif kind == "collar":
        # 034/052/091y: raised band around the throat (waves = scallops).
        _collar(m, arg[0], arg[1], 2)
    elif detail == "tails":
        # 034y: fishtail — three tails flare off the counter.
        for s in (-1, 1):
            _fold(m, [84 + s * 6, 52, -56], [84 + s * 26, 84, -84],
                  [s * 4, 1, 5], [0, 7, -5], 0)
        _fold(m, [84, 56, -60], [84, 92, -88], [4, 1, 4], [0, 8, -6], 2)
    elif detail == "oxford":
        # 036: wing flaps + flat laces.
        _oxford(m)
    elif detail == "sling":
        # 036y: strap hugging the back collar; instep strap keeps the read.
        m.ribbon([(68, 96, -46), (78, 102, -60), (84, 104, -64),
                  (90, 102, -60), (100, 96, -46)], 7, [0, .5, -1], 2)
        _instep(m, 50, 0, 8, 0)
    elif detail == "bustle":
        # 037y: gathered pleat bustle fanning out behind the counter.
        for s in (-1, 1):
            for j in range(2):
                _fold(m, [84 + s * 4, 54 + 4 * j, -58 - 2 * j],
                      [84 + s * (16 + 12 * j), 74 + 8 * j, -84 - 6 * j],
                      [s * 6, 2, 5], [0, 6, -4], 2 if j else 0)
        _fold(m, [84, 56, -60], [84, 80, -90], [5, 2, 5], [0, 7, -5], 2)
    elif detail == "laces":
        # 039y/049: crossed laces up the shaft front.
        _laces(m, 2)
    elif detail == "saddle":
        # 044/048y: broad loafer saddle across the instep.
        _instep(m, 62, 0, 14, 2)
    elif detail == "maid":
        # 044y: strap + a white frill at the throat.
        _instep(m, 56, 0, 8, 0)
        if m.level < 3:
            _frill(m, 24, 52, 28, 2)
    elif detail == "topband":
        # 027y/054y: strap band just below the cuff.
        _shaft_band(m, code, _SHAFT_ROWS[SPEC[code]["shaft"]][-1][0] - 14, 9, 2)
    elif detail == "fin":
        # 049y/100: a single angular fin on each quarter.
        for s in (-1, 1):
            _fold(m, [84 + s * 30, 46, 78], [84 + s * 44, 62, 60],
                  [s * 3, 2, 6], [0, 5, -2], 2)
    elif detail == "tie":
        # 050: saddle band + a small tie bow.
        _instep(m, 62, 0, 13, 2)
        _bow(m, 84, 52, 78, .5, 2)
    elif detail == "wrap":
        # 050y/107: two wide bands wrapping the vamp diagonally.
        for s in (-1, 1):
            m.ribbon([(84 - s * 20, 44, 98), (84, 54, 80), (84 + s * 16, 68, 58)],
                     12 if code == "107" else 10, [0, .6, .8], 2)
    elif detail == "cross":
        # 091/107q: two crossed instep straps.
        _instep(m, 50, 18, 8, 2)
        _instep(m, 50, -18, 8, 2)
    elif detail == "xstrap":
        # 092: one skewed instep strap.
        _instep(m, 52, 22, 9, 2)
    elif detail == "fringe":
        # 092y: cut fringe hanging off the vamp band.
        _fringe(m, 62, 58, 7, 2)
    elif detail == "vampla":
        # 093: ballet criss-cross low on the vamp.
        for s in (-1, 1):
            for j in range(3):
                z = 96 - 12 * j
                m.ribbon([(84 - s * 9, 44, z), (84, 48 + j, z - 6),
                          (84 + s * 9, 44 + j, z - 12)], 3.2, [0, 1, .3], 2)
    elif detail == "plume":
        # 093y: drooping feather cluster at the counter.
        for s in (-1, 1):
            for j in range(3 if m.level < 3 else 2):
                _fold(m, [84 + s * (4 + 5 * j), 56 + 3 * j, -56 - 3 * j],
                      [84 + s * (24 + 10 * j), 78 + 5 * j, -84 - 8 * j],
                      [s * 5, 2, 7], [0, 5, -3], 2 if j == 1 else 0)
    elif kind == "woven":
        # 097/097y/113: over-under weave bands across the vamp.
        _woven(m, arg[0], arg[1], 2)
    elif detail == "rosette":
        # 099: full rococo rosette on the vamp.
        _rosette(m, (84, 50, 92), 16, 6, 7, 2)
    elif detail == "captoe":
        # 099y: contrast cap band across the toe + a slim collar.
        m.ribbon([(62, 40, 100), (84, 44, 102), (106, 40, 100)],
                 10, [0, 1, -.1], 2)
        _collar(m, 4, 0, 2)
    elif detail == "wing":
        # 090y: swept bat wings on the shaft's quarters.
        for s in (-1, 1):
            _fold(m, [92 + s * 6, 108, -30], [92 + s * 34, 150, -44],
                  [s * 4, 2, 6], [0, 7, -2], 2)
            _fold(m, [92 + s * 4, 104, -26], [92 + s * 24, 136, -36],
                  [s * 3, 1, 5], [0, 5, -2], 0)


# ---------------------------------------------------------------------------
# Skinning: the proven foot deform, plus an optional Leg1 blend over the knee.
# ---------------------------------------------------------------------------

def _blend_leg1(p, ib, wb, pal):
    """Shift weight Leg2 -> Leg1 across the knee so the thigh follows the
    thigh bone. p is pre-lift metres; knee band is ~0.40-0.49m."""
    w1 = np.clip((p[:, 1] - .40) / .09, 0, 1)
    w1 = w1 * w1 * (3 - 2 * w1)
    for i in np.nonzero(w1 > 1e-4)[0]:
        w = float(w1[i])
        pairs = [(int(ib[i, k]), float(wb[i, k] * (1 - w))) for k in range(4) if wb[i, k] > 0]
        pairs.append((pal, w))
        pairs.sort(key=lambda x: -x[1])
        tot = sum(wt for _, wt in pairs)
        for k in range(4):
            if k < len(pairs):
                ib[i, k], wb[i, k] = pairs[k][0], pairs[k][1] / tot
            else:
                ib[i, k], wb[i, k] = 0, 0.


def _side(m, g, side, leg1_pal=None):
    """Same pipeline as Last.side: mirror, normals, weights, arch, region split."""
    p = np.asarray(m.points, np.float32) * 0.001
    i = np.asarray(m.faces, np.int64)
    if side == "R":
        p[:, 0] *= -1
        i = i[:, ::-1]
    a, b, c = p[i].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    use = np.linalg.norm(fn, axis=1) > 1e-10
    i = i[use]
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, i[:, k], cs._normalize(fn[use]))
    ib, wb = g.skin_weights_for_pos(p, side)
    if leg1_pal is not None:
        _blend_leg1(p, ib, wb, leg1_pal)
    cs.raise_arch(p, n)
    return g.split_vertices_by_region(p, cs._normalize(n), i, ib, wb,
                                      np.asarray(m.regions, np.int32)[use], g.region_uv)


# ---------------------------------------------------------------------------
# Atlas: same quadrant contract as make_shoe_atlas (upper/sole/trim/lining).
# ---------------------------------------------------------------------------

def atlas(code: str) -> Image.Image:
    upper, sole, trim, lining = SPEC[code]["pal"]
    out = Image.new("RGBA", (1024, 1024))
    out.paste(sole + (255,), (512, 0, 1024, 512))
    out.paste(trim + (255,), (0, 512, 512, 1024))
    out.paste(lining + (255,), (512, 512, 1024, 1024))
    axis = (np.arange(512, dtype=np.float32) + 0.5) / 1024 - 0.25
    y, z = axis[:, None] / 0.85, axis[None, :] / 0.65
    tone = 0.87 + 0.13 * np.clip(y / 0.042, 0, 1) + 0.06 * np.clip(z / 0.14, -1, 1)
    rgb = tone[:, :, None] * np.asarray(upper, np.float32)
    if SPEC[code].get("tex") == "suede":
        # Suede: soft vertical nap variation, still a flat cel read.
        nap = 1.0 + 0.035 * np.sin((axis[:, None] + .25) * 512 * .35)
        rgb *= nap[:, :, None]
    out.paste(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)), (0, 0))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build(g, code: str, shoe: str | None = None, *, leg1: bool = False):
    """-> (lods, atlas). lods: five (P, N, UV, I, Ib, Wb) tuples like
    couture_shoes.build; atlas is the 1024^2 BC chart like make_shoe_atlas.

    leg1: pass True when the carrier was built with full_leg=True — required
    for codes in LEG1_CODES (thigh shafts need Jnt_*_Leg1 weighting).
    """
    lods = []
    for level in range(5):
        m = cs.Last(level)
        _shell(m, code)
        _heel(m, g, code)
        _adorn(m, code)
        parts = [_side(m, g, s, LEG1_PAL[s] if (leg1 and code in LEG1_CODES) else None)
                 for s in ("L", "R")]
        lods.append(cs._join(parts))
    return lods, atlas(code)

"""Three early everyday dresses. ``sculpt`` adds physical folds and trims
to the stock garment draws (bind-space fields, all five LODs); ``shade``
then dyes the intact cloth in the same bind space — masks are independent
of UV tiles."""
import struct

import numpy as np

CODES = ('025', '039', '048')


def _step(d, feather=.002):
    t = np.clip(.5 + d / feather, 0., 1.)
    return t * t * (3. - 2. * t)


def _band(y, lo, hi, feather=.006):
    """Smooth band between two heights."""
    return _step(y - lo, feather) * _step(hi - y, feather)


def _vertex_normals(p, f, n):
    """Area-weighted smooth normals; zero for unused vertices."""
    a, b, c = p[f].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    out = np.zeros((n, 3), np.float32)
    for corner in f.T:
        np.add.at(out, corner, fn)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    np.divide(out, ln, out=out, where=ln>0)
    return out


def _displace(code, name, p):
    """Metre-space vertex delta for one garment draw. Smooth fields only,
    so welded and UV-mirrored vertices at the same position move together.
    """
    x, y, z = p.T
    side = np.abs(x)
    rr = np.hypot(x, z)
    theta = np.arctan2(x, z)
    dp = np.zeros_like(p)
    if code not in CODES:
        return dp

    def ramp(v, span):
        return np.clip(v / span, 0., 1.)

    if code == '025':
        if '_PartsA' in name:
            # Puff the sleeve caps outward.
            m = _step(side - .23, .02) * _step(.38 - side, .03) \
                * _band(y, 1.07, 1.35, .02)
            dp[:, 0] = np.sign(x) * .012 * m
            dp[:, 1] = .005 * m
        elif '_PartsB' in name:
            # Spread the bow tails behind the waist.
            m = _band(y, .94, 1.12, .02) * _step(side - .09, .03)
            dp[:, 0] = np.sign(x) * .012 * m
            dp[:, 2] = -.006 * m
        elif name.endswith('_Dress__Mat_Dress') or name.startswith('ShadowModel'):
            # Gathered pleats on the flared skirt, fading up to the waist,
            # and a scalloped hem edge that dips between the folds.
            skirt = _step(rr - .145, .02) * _step(1.06 - y, .04)
            amp = .016 * ramp(1.02 - y, .42)
            wave = np.sin(8. * theta)
            rsafe = np.maximum(rr, .02)
            dp[:, 0] = x / rsafe * amp * wave * skirt
            dp[:, 2] = z / rsafe * amp * wave * skirt
            hem = np.clip((.60 - y) / .07, 0., 1.) * skirt
            dp[:, 1] = -.011 * (0.5 + 0.5 * np.cos(8. * theta)) * hem
    elif code == '039':
        if name.endswith('_Dress__Mat_Dress') or name.startswith('ShadowModel'):
            # Accordion pleats on the robe skirts, a deeper rear drape and
            # a scalloped hem, all fading out at the waist.
            skirt = _step(rr - .125, .02) * _step(1.02 - y, .04)
            amp = .014 * ramp(1.00 - y, .30)
            wave = np.sin(7. * theta)
            rsafe = np.maximum(rr, .02)
            dp[:, 0] = x / rsafe * amp * wave * skirt
            dp[:, 2] = z / rsafe * amp * wave * skirt
            dp[:, 2] -= .010 * ramp(1.0 - y, .28) * _step(-z - .02, .02) * skirt
            hem = np.clip((.74 - y) / .05, 0., 1.) * skirt
            dp[:, 1] = -.008 * (0.5 + 0.5 * np.cos(7. * theta)) * hem
            # Bell the long sleeve cuffs around the forearm.
            bell = _step(side - .355, .02) * _band(y, .985, 1.16, .015)
            dp[:, 2] += (z + .019) * .30 * bell
            dp[:, 0] += np.sign(x) * .006 * bell
    else:  # 048
        if name.endswith('_Dress__Mat_Dress') or name.startswith('ShadowModel'):
            # Pointed handkerchief hem on the tunic flaps.
            skirt = _step(rr - .15, .02) * _step(1.06 - y, .04)
            amp = .012 * ramp(1.04 - y, .55)
            wave = np.sin(8. * theta + .4)
            rsafe = np.maximum(rr, .02)
            dp[:, 0] = x / rsafe * amp * wave * skirt
            dp[:, 2] = z / rsafe * amp * wave * skirt
            hem = np.clip((.62 - y) / .10, 0., 1.) * _step(rr - .16, .015)
            dp[:, 1] = -.012 * (0.5 + 0.5 * np.cos(8. * theta)) * hem
            # Squared shoulder caps.
            cap = _step(side - .11, .02) * _step(.26 - side, .02) * _step(y - 1.29, .015)
            dp[:, 1] += .007 * cap
            # The right-hip pouch sits slightly proud of the belt line.
            pouch = _step(x - .105, .012) * _step(.222 - x, .012) \
                * _band(y, .938, 1.048, .010)
            dp[:, 0] += .007 * pouch
            # Leggings ease in at the calf.
            leg = _step(.17 - rr, .02) * _band(y, .30, .62, .02)
            dp[:, 0] += -x * .03 * leg
            dp[:, 2] += -z * .03 * leg
    return dp


def sculpt(g, wardrobe, buf, code, bones, palette, shapes):
    """Displace stock garment verts in place; all five LODs get the same
    field. ``g`` is make_female_glamour (geometry readers and bounds);
    ``wardrobe`` supplies the normal packer. Called from the native branch
    of wardrobe.fit after native_fit.fit packs the draws.
    """
    # wardrobe.NATIVE also covers the three adult ceremonial forms; those
    # keep their stock geometry, so this is a no-op outside CODES.
    if code not in CODES:
        return {}
    report = {}
    for sh in shapes:
        name = sh['name']
        if (not name.endswith('__Mat_Dress') or '_Keep' in name):
            continue
        vb = sh['vb']
        for li, ld in enumerate(sh['lods']):
            p, n, uv, f, ib, w = g.read_lod_geom(buf, sh, li)
            f = f[np.any(f != 0, axis=1)]
            if not len(p) or not len(f):
                continue
            dp = _displace(code, name, p)
            if not np.abs(dp).any():
                continue
            p += dp
            changed = np.unique(f[np.any(dp[f] != 0, axis=(1,2))])
            start = vb['file_off'] + ld['first_v'] * vb['stride']

            def store(attr, dtype, count, values):
                offset = start + vb['attrs'][attr][1]
                out = np.ndarray((len(p), count), dtype, buf, offset,
                                 strides=(vb['stride'], np.dtype(dtype).itemsize))
                out[:] = values

            store('_p0', '<f4', 3, p)
            if '_n0' in vb['attrs']:
                smooth = _vertex_normals(p, f, len(p))
                changed = changed[np.any(smooth[changed] != 0, axis=1)]
                offset = start + vb['attrs']['_n0'][1]
                normals = np.ndarray(len(p), '<u4', buf, offset, (vb['stride'],))
                normals[changed] = wardrobe._frame(smooth[changed], 0)
            live = np.unique(f)
            used = np.unique(ib[live][w[live] > 0])
            inv = {k: g.get_bone_inv_bind(buf, bones[palette[k]]) for k in used}
            inv = {k: v for k, v in inv.items() if v is not None}
            ctr, ext, rad = g.compute_smooth_bounds(p, f, ib, w, inv)
            box = sum(row['sub_cnt'] + 1 for row in sh['lods'][:li])
            for j in range(ld['sub_cnt'] + 1):
                struct.pack_into('<6f', buf, sh['box_ptr'] + 24 * (box + j),
                                 *ctr, *ext)
            struct.pack_into('<f', buf, sh['rad_ptr'] + 4 * li, rad)
            report[f'{name}:{li}'] = float(np.abs(dp).max())
    return report


def shade(code: str, xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Recolour cloth only. Never convert a garment to a skin panel."""
    if code not in CODES:
        raise KeyError(code)
    x, y, z = np.asarray(xyz, np.float32).T
    side = np.abs(x)
    front = _step(z, .045)
    back = _step(-z, .045)
    sleeve = _step(side - .195, .04) * _step(y - .72, .035)
    body = 1. - sleeve
    rr = np.hypot(x, z)
    cloth = np.empty((len(x), 3), np.float32)

    def lay(mask, color):
        cloth[:] += (np.asarray(color, np.float32) - cloth) * mask[:, None]

    if code == '025':
        # Ice-blue sailor dress: a pearl collar with twin stripes, a navy
        # neckerchief, princess seams, cuffed sleeves, a waist bow, a
        # bordered hem, crew socks and navy school shoes.
        cloth[:] = (153, 198, 231)
        collar = y - (1.292 - .086 * front + .53 * np.minimum(side, .165))
        lay(_step(collar) * body, (236, 244, 252))
        lay(_step(.0013 - np.abs(collar - .008)) * body, (60, 91, 145))
        lay(_step(.0012 - np.abs(collar - .031)) * body, (96, 128, 176))
        # Neckerchief and knot at the collar's front point.
        lay(front * _band(y, 1.198, 1.268) * _step(.017 - side, .004), (48, 68, 110))
        lay(front * _band(y, 1.252, 1.298) * _step(.028 - side), (42, 60, 98))
        # Princess seams run from the skirt waist into the bodice.
        seam_x = .050 + .052 * np.clip((y - 1.0) / .22, 0., 1.)
        lay(front * body * _band(y, .82, 1.24, .015)
            * _step(.0018 - np.abs(side - seam_x), .0012), (96, 132, 178))
        # Puff-sleeve hems and wrist cuffs share one navy band.
        lay(sleeve, (180, 215, 241))
        lay(sleeve * _step(1.120 - y, .010), (60, 91, 145))
        lay(_step(.0015 - np.abs(y - 1.132)) * sleeve, (233, 242, 251))
        # Waist seam, a front bow with short tails, and a back knot accent
        # where the stock bow panels meet the sash.
        lay(_step(.016 - np.abs(y - 1.0)) * body, (65, 94, 146))
        lay(front * body * _step(.024 - np.abs(y - 1.0) * .9
                                 - np.abs(side - .040) * 1.1, .004), (60, 91, 145))
        lay(front * body * _step(.014 - np.abs(y - 1.0) - 1.2 * side, .003), (52, 78, 124))
        lay(front * body * _band(y, .918, .995, .008)
            * _step(.0045 - np.abs(side - .030), .003), (52, 78, 124))
        lay(back * body * _band(y, .955, 1.045, .010) * _step(.045 - side, .008),
            (60, 91, 145))
        # Striped hem: a soft block, a blue band and two white lines.
        lay(_step(.545 - y, .010), (140, 183, 220))
        lay(_step(.029 - np.abs(y - .615)), (93, 138, 192))
        lay(_step(.0013 - np.abs(y - .653)), (233, 242, 251))
        lay(_step(.0012 - np.abs(y - .562)), (233, 242, 251))
        # Crew socks with a navy top stripe over closed school shoes.
        foot = _step(.20 - rr, .02)
        lay(_band(y, .200, .335, .008) * foot, (243, 239, 235))
        lay(_step(.0014 - np.abs(y - .330)) * foot, (60, 91, 145))
        lay(_step(.208 - y, .008) * foot, (56, 76, 114))
        lay(_step(.0012 - np.abs(y - .108)) * _step(z - .02, .02) * foot, (40, 56, 88))
        lay(_step(.040 - y, .008) * foot, (40, 56, 88))
    elif code == '039':
        # Lavender apprentice robe: an ivory facing on the chest plastron,
        # rounded collar tabs with a plum rim, a sash with hanging ties, a
        # front overlap seam, ivory cuffs, a tan wrist bracer, ivory tights
        # and plum-brown tall boots.
        cloth[:] = (193, 172, 221)
        bib = np.hypot(side - .044, (y - 1.323) * .67)
        lay(_step(.059 - bib) * front * body, (243, 238, 250))
        lay(_step(y - 1.31) * body, (243, 238, 250))
        lay(_step(.0014 - np.abs(y - 1.306)) * body, (111, 86, 149))
        # Ivory facing panel with plum edge piping on the front plastron.
        panel = front * body * _band(y, 1.158, 1.305) * _step(.108 - side)
        lay(panel, (243, 238, 250))
        lay(_step(.0016 - np.abs(side - .112)) * front * body
            * _band(y, 1.152, 1.308), (111, 86, 149))
        lay(_step(.0014 - np.abs(y - 1.154)) * front * body
            * _step(.112 - side), (111, 86, 149))
        # Plum sash, a knot and hanging ties at the front, a knot at back.
        lay(_step(.014 - np.abs(y - .995)) * body, (111, 86, 149))
        lay(front * body * _band(y, .845, .972, .010)
            * _step(.0065 - np.abs(side - .028), .004), (111, 86, 149))
        lay(front * body * _step(.020 - np.abs(y - .990) - 1.1 * side, .004),
            (96, 70, 124))
        lay(back * body * _band(y, .962, 1.028, .008) * _step(.038 - side, .008),
            (96, 70, 124))
        # The two robe fronts meet along a plum overlap seam.
        lay(front * body * _band(y, .702, .990, .010)
            * _step(.0028 - side, .0015), (96, 70, 124))
        # Long sleeves with ivory cuffs; a strapped tan bracer covers the
        # right forearm (the stock Keep island).
        lay(sleeve, (212, 197, 237))
        lay(sleeve * _step(side - .368, .015), (243, 238, 250))
        lay(_step(.0014 - np.abs(side - .360)) * sleeve, (111, 86, 149))
        bracer = _step(x - .443, .008) * _band(y, .905, 1.055, .010)
        lay(bracer, (170, 128, 90))
        lay(_step(.0016 - np.abs(y - .962)) * bracer, (122, 88, 58))
        lay(_step(.0016 - np.abs(y - 1.008)) * bracer, (122, 88, 58))
        # Bordered hem, ivory tights and plum-brown tall boots.
        lay(_step(.619 - y), (226, 215, 244))
        lay(_step(.0013 - np.abs(y - .628)), (252, 246, 250))
        lay(_step(.0014 - np.abs(y - .700)), (111, 86, 149))
        lay(_band(y, .430, .640, .010) * _step(.17 - rr, .02), (245, 242, 243))
        lay(_step(.435 - y, .010) * _step(.18 - rr, .02), (98, 72, 90))
        lay(_step(.045 - y, .008) * _step(.18 - rr, .02), (70, 50, 64))
    else:  # 048
        # Forest travel tunic: a stand collar with a brass rim, a stitched
        # yoke, a front placket, elbow cuffs, a leather belt with a square
        # buckle, a right-hip pouch, charcoal leggings and walking boots.
        cloth[:] = (31, 78, 66)
        seam = y - (1.249 + .033 * np.tanh(side / .123))
        lay(_step(seam), (22, 54, 51))
        lay(_step(.0011 - np.abs(seam)) * body, (209, 182, 117))
        lay(_step(.0011 - np.abs(seam + .042)) * back * body, (168, 148, 96))
        # Stand collar band and its brass rim.
        lay(_step(y - 1.342, .012) * body, (20, 48, 44))
        lay(_step(.0013 - np.abs(y - 1.392)) * body, (209, 182, 117))
        # Short placket down the tunic front.
        lay(front * body * _band(y, .72, 1.02, .010)
            * _step(.0032 - side, .0016), (20, 48, 44))
        lay(sleeve, (45, 91, 78))
        lay(sleeve * _step(side - .352, .018), (30, 62, 55))
        lay(_step(.0014 - np.abs(side - .342)) * sleeve, (209, 182, 117))
        # Lower tunic, then the belt with edges and a square buckle plate
        # on the front tab.
        lay(_step(.828 - y), (25, 60, 54))
        lay(_step(.0013 - np.abs(y - .84)), (182, 161, 110))
        belt = _band(y, .972, 1.072, .008)
        lay(belt, (90, 63, 44))
        lay(_step(.0015 - np.abs(y - 1.066)) * body, (58, 38, 28))
        lay(_step(.0015 - np.abs(y - .976)) * body, (58, 38, 28))
        lay(front * _band(y, .996, 1.052) * _step(.028 - side), (196, 168, 105))
        lay(front * _band(y, 1.004, 1.012, .004) * _step(.028 - side), (140, 110, 66))
        # Right-hip pouch with a flap edge, sitting over the belt.
        pouch = _step(x - .105, .012) * _step(.222 - x, .012) * _band(y, .938, 1.048, .010)
        lay(pouch, (152, 110, 70))
        lay(_step(.0015 - np.abs(y - .998)) * pouch, (108, 76, 46))
        # Charcoal leggings under the tunic; brown walking boots below.
        lay(_step(.445 - y, .010) * _step(.20 - rr, .02), (54, 57, 48))
        lay(_step(.212 - y, .010) * _step(.20 - rr, .02), (96, 70, 50))
        lay(_step(.048 - y, .008) * _step(.20 - rr, .02), (66, 48, 36))

    # Soft cloth on the sleeves and flanks, a broad highlight on each fold.
    falloff = np.minimum(1., side / .14)
    cloth *= (1. - .10 * falloff ** 2)[:, None]
    sheen = .048 * (1. - falloff ** 4) * np.exp(-np.square((side - .089) / .037))
    cloth += (255. - cloth) * sheen[:, None]

    # A fixed reference avoids discontinuities between streamed UV batches.
    r, g, b = rgb.astype(np.float32).T
    fold = (.30 * r + .60 * g + .10 * b - 140.) / 140.
    cloth += np.minimum(255. - cloth, cloth * .25) * np.maximum(fold, 0.)[:, None]
    cloth *= (1. + .38 * np.minimum(fold, 0.))[:, None]
    return np.rint(cloth).astype(np.uint8)

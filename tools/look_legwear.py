"""Per-form hosiery dye specs for the V10 wardrobe; stocking-only albedo.

FOUNDATIONS[code] keeps the tools/outfit_pack.py tuple schema:
    (garment lining hex, stocking dye hex, denier, top, motif, heel, side)
and covers every active adult form; the eight pilot rows are identical to
outfit_pack's. Stock excludes (114, 114y, 145) and the three early forms
(025, 039, 048) are absent by design.

Forms whose two legs differ carry the x>=0 leg's spec in OTHER_LEG; FOUNDATIONS
then describes the x<0 leg. Further knit options live in DETAIL and are passed
through to stocking_studio.shade, except 'lines', which is rendered here:
    'accent'   hex, ornament yarn colour (contrast motifs, woven stripes)
    'gradient' (hex, y_lo, y_hi), vertical dye fade inside the knit
    'lines'    (hex, (y, ...)), crisp contrast rings around calf socks
"""
import numpy as np

import stocking_studio


# Base dye, stocking dye, denier, welt, figure, heel, embroidered side.
FOUNDATIONS = {
    # --- Pilots: rows identical to tools/outfit_pack.py ---
    '041': ('56152e', '371832', 20, .695, 'rose', 'french', 1),
    '010': ('f3e6d5', 'faf5ee', 12, None, 'feather', 'plain', 0),
    '037': ('f8d5cf', 'fdf4e4', 30, .675, 'jacquard', 'plain', 0),
    '031': ('393640', '211f25', 15, None, 'seam', 'french', 0),
    '098': ('124746', 'be9278', 8, None, 'plain', 'plain', 0),
    '090': ('2c1926', '1b1723', 30, .73, 'seam', 'cuban', 0),
    '054': ('995433', '78462a', 20, None, 'plain', 'plain', 0),
    '023': ('84232a', '201822', 20, None, 'seam', 'cuban', 0),
    # --- Gothic / velvet ---
    '021': ('20112f', '171420', 20, None, 'thorn', 'french', 0),
    '021x': ('160e26', '241a33', 20, .72, 'seam', 'cuban', 0),
    '090y': ('311153', '571d36', 20, .72, 'seam', 'cuban', 0),
    '093': ('78133c', '46222f', 20, None, 'plain', 'plain', 0),
    '093y': ('881444', '7e1f47', 15, .71, 'rose', 'french', 0),
    # --- Sovereign / court ---
    '022': ('17131f', '15131b', 15, None, 'seam', 'french', 0),
    '022e': ('241421', '3a1626', 20, .71, 'seam', 'cuban', 0),
    '022x': ('191623', '3d2f4a', 20, None, 'jacquard', 'french', 0),
    '022y': ('241928', '714d5c', 20, .70, 'dot', 'french', 1),
    '034': ('6e0f30', 'c79c80', 8, None, 'plain', 'french', 0),
    '034y': ('48142b', '4a2b3d', 15, .70, 'seam', 'french', 0),
    '099': ('161a2a', 'eef0f6', 20, None, 'jacquard', 'french', 0),
    '099y': ('171622', '8d7aa8', 20, .70, 'rose', 'french', 0),
    # --- Dance / stage ---
    '023q': ('6f0d27', '3c1220', 20, .73, 'jacquard', 'french', 0),
    '023y': ('941727', 'c6a183', 12, None, 'plain', 'french', 0),
    '092': ('101c3e', '565d6c', 20, None, 'plain', 'plain', 0),
    '092y': ('191b36', '2e3350', 20, None, 'jacquard', 'french', 0),
    '050': ('11236f', 'f2f5fb', 20, .44, 'plain', 'plain', 0),
    '050y': ('112d8f', 'b3ccf0', 15, None, 'seam', 'french', 0),
    '049': ('17131d', '191821', 20, .72, 'plain', 'plain', 0),
    '049y': ('271722', '383542', 20, None, 'stripe', 'french', 0),
    # --- Glass / avant-garde ---
    '100': ('171020', '484a56', 20, None, 'jacquard', 'french', 0),
    # --- Eastern / brocade ---
    '107': ('971625', 'f1ece2', 20, None, 'rose', 'french', 0),
    '107q': ('720c25', '7e1a2b', 20, .72, 'jacquard', 'french', 0),
    '113': ('064b3b', 'c99d49', 20, None, 'plain', 'french', 0),
    # --- Elemental / leaf / water ---
    '024': ('95bcd9', 'd7e7f0', 20, .70, 'feather', 'french', 0),
    '024y': ('3c7184', '584464', 15, None, 'feather', 'plain', 0),
    '052': ('87b6a7', 'c2cfd8', 12, None, 'plain', 'french', 0),
    # --- Intellectual / relaxed ---
    '027': ('1b1322', '6b6e77', 40, .70, 'rib', 'plain', 0),
    '027y': ('221226', '453d49', 30, .56, 'rib', 'plain', 0),
    '031y': ('371256', '191721', 20, None, 'plain', 'french', 0),
    # --- Sweet / doll / lolita, incl. the adult witch forms ---
    '025y': ('17368d', 'f3f1f5', 20, .72, 'lace', 'plain', 0),
    '036': ('4a2c46', 'ece0c9', 30, .62, 'rib', 'plain', 0),
    '036y': ('3e1037', '5a4032', 30, None, 'plain', 'plain', 0),
    '037y': ('35102f', '76284c', 20, .71, 'lace', 'french', 0),
    '039y': ('381677', '5c3090', 20, None, 'star', 'french', 0),
    '044': ('26302c', '181b1d', 30, .56, 'paw', 'plain', 0),
    '044y': ('073d36', 'e6ecd9', 20, .55, 'dot', 'plain', 0),
    '048y': ('0c342f', 'f1efe8', 30, .55, 'rib', 'plain', 0),
    '091': ('891037', 'f4eff3', 20, .71, 'dot', 'french', 0),
    '091y': ('710f2f', 'edf0f3', 20, None, 'plain', 'french', 0),
    '163': ('851027', 'f5f2f4', 20, .33, 'lace', 'plain', 0),
    # --- Peacock / couture ---
    '033': ('123c38', '2f8b78', 20, None, 'plain', 'french', 0),
    '033y': ('68112a', '173f52', 15, .72, 'feather', 'french', 0),
    '052y': ('648f91', '1c3054', 20, .71, 'feather', 'french', 0),
    # --- Fox / tailored ---
    '054y': ('500e25', '5c4030', 20, None, 'plain', 'french', 0),
    # --- Tropical / sari ---
    '097': ('231723', 'c28f44', 20, None, 'plain', 'french', 0),
    '097y': ('381023', '8c2430', 20, None, 'stripe', 'french', 0),
}

OTHER_LEG = {
    '039y': ('381677', '191521', 20, None, 'star', 'french', 0),
    '049': ('17131d', '565860', 20, .56, 'plain', 'plain', 0),
}

DETAIL = {
    '033': {'gradient': ('0b2e33', .10, .92)},   # jade fades to deep teal
    '049y': {'accent': 'b7bccc'},               # silver woven stripes
    '050': {'lines': ('2f56b4', (.30, .36))},   # two blue lines on the calf
    '097y': {'accent': 'dda838'},               # gold woven stripes
    '107': {'accent': 'c22232'},                # red flowers on white
}


def _waist(p):
    # Mirrors the tights branch of outfit_pack.draft so the welt lands on the
    # actual per-sample waistline instead of a fixed Y=.96.
    u = np.minimum(abs(p[:, 0])/.128, 1.)
    return .988+.012*u**1.4


def _studio_kw(code, spec):
    _lining, dye, denier, top, motif, heel, side = spec
    kw = dict(denier=denier, dye=tuple(bytes.fromhex(dye)), top=top,
              motif=motif, heel=heel, side=side)
    for key in ('accent', 'gradient'):
        if key in DETAIL.get(code, ()):
            v = DETAIL[code][key]
            kw[key] = ((tuple(bytes.fromhex(v[0])),)+tuple(v[1:])) if key == 'gradient' \
                else tuple(bytes.fromhex(v))
    return kw


def shade(code, p, n, skin, *, waist=None):
    """Return (N,3) u1 stocking albedo for the form's leg samples.

    waist optionally supplies the per-sample dress waistline for tights
    (top is None); when omitted the outfit_pack.draft tights formula is
    used, so the welt lands at the actual waist.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('p must contain finite (N,3) positions')
    n = None if n is None else np.asarray(n, dtype=float)
    spec = FOUNDATIONS[code]
    alt = OTHER_LEG.get(code)
    waist_all = None
    if spec[3] is None or (alt is not None and alt[3] is None):
        if waist is None:
            waist_all = _waist(p)
        else:
            waist_all = np.broadcast_to(np.asarray(waist, dtype=float), (len(p),))
    out = np.empty((len(p), 3), 'u1')
    legs = ((np.ones(len(p), bool), spec),) if alt is None \
        else ((p[:, 0] < 0, spec), (p[:, 0] >= 0, alt))
    for mask, s in legs:
        if not mask.any():
            continue
        kw = _studio_kw(code, s)
        if s[3] is None:
            kw['waist'] = waist_all[mask]
        out[mask] = stocking_studio.shade(
            p[mask], None if n is None else n[mask], skin, **kw)
    det = DETAIL.get(code)
    if det and 'lines' in det:
        hexv, heights = det['lines']
        acc = stocking_studio.shade(
            p, n, skin, **{**_studio_kw(code, spec),
                           'dye': tuple(bytes.fromhex(hexv))})
        w = np.zeros(len(p))
        for yc in heights:
            w = np.maximum(w, np.exp(-((p[:, 1]-yc)/.0045)**2))
        out = np.clip(np.rint(out.astype('f')+(acc.astype('f')-out)*w[:, None]),
                      0, 255).astype('u1')
    return out

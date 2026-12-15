"""Three opaque day dresses. Bind-space masks are independent of UV tiles."""
import numpy as np

CODES = ('025', '039', '048')


def _step(d, feather=.002):
    t = np.clip(.5 + d / feather, 0., 1.)
    return t * t * (3. - 2. * t)


def shade(code: str, xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Recolour cloth only. Never convert a garment to a skin panel."""
    if code not in CODES:
        raise KeyError(code)
    x, y, z = np.asarray(xyz, np.float32).T
    side = np.abs(x)
    front = _step(z, .045)
    sleeve = _step(side - .195, .04) * _step(y - .72, .035)
    body = 1. - sleeve
    cloth = np.empty((len(x), 3), np.float32)

    def lay(mask, color):
        cloth[:] += (np.asarray(color, np.float32) - cloth) * mask[:, None]

    if code == '025':
        # Ice-blue academy dress with a pearl sailor collar and navy binding.
        cloth[:] = (153, 198, 231)
        collar = y - (1.292 - .086 * front + .53 * np.minimum(side, .165))
        lay(_step(collar) * body, (236, 244, 252))
        lay(_step(.0013 - np.abs(collar - .008)) * body, (60, 91, 145))
        lay(sleeve, (180, 215, 241))
        lay(_step(.016 - np.abs(y - 1.0)) * body, (65, 94, 146))
        lay(_step(.029 - np.abs(y - .615)), (93, 138, 192))
        lay(_step(.0013 - np.abs(y - .653)), (233, 242, 251))
    elif code == '039':
        # Lavender cotton, rounded double collar, a plum sash and ivory facing.
        cloth[:] = (193, 172, 221)
        bib = np.hypot(side - .044, (y - 1.323) * .67)
        lay(_step(.059 - bib) * front * body, (243, 238, 250))
        lay(_step(y - 1.31) * body, (243, 238, 250))
        lay(_step(.014 - np.abs(y - .995)) * body, (111, 86, 149))
        lay(sleeve, (212, 197, 237))
        lay(_step(.619 - y), (226, 215, 244))
        lay(_step(.0013 - np.abs(y - .628)), (252, 246, 250))
    else:  # 048
        # Forest-green tunic. One curved yoke and an understated brass seam.
        cloth[:] = (31, 78, 66)
        seam = y - (1.249 + .033 * np.tanh(side / .123))
        lay(_step(seam), (22, 54, 51))
        lay(_step(.0011 - np.abs(seam)) * body, (209, 182, 117))
        lay(sleeve, (45, 91, 78))
        lay(_step(.012 - np.abs(y - 1.023)) * body, (30, 46, 44))
        lay(_step(.828 - y), (25, 60, 54))
        lay(_step(.0013 - np.abs(y - .84)), (182, 161, 110))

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

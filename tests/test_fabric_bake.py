"""Only synthetic material tiles; no game assets or renderer needed."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fabric_bake import PREVIEW, _fields, _slopes, bake


NAMES = ('silk velvet satin organza chiffon lace leather suede knit embroidery hosiery '
         'skin hair brocade feather fur sequin patent').split()
SHEER = {"organza", "chiffon", "lace", "hosiery"}
DYE = (50, 80, 125)


class FabricBakeTests(unittest.TestCase):
    def test_all_materials_non_square_and_packed_channels_survive_png(self):
        self.assertCountEqual(PREVIEW, NAMES)
        normals = set()
        for name in NAMES:
            with self.subTest(name=name):
                tile = bake(name, (288, 172), dye=DYE, seed=13)
                self.assertEqual(set(tile), {"BC", "NM", "MU"})
                arrays = {}
                for key, image in tile.items():
                    self.assertEqual((image.mode, image.size), ("RGBA", (288, 172)))
                    encoded = BytesIO()
                    image.save(encoded, format="PNG")
                    encoded.seek(0)
                    with Image.open(encoded) as decoded:
                        arrays[key] = np.array(decoded)
                    np.testing.assert_array_equal(arrays[key], np.asarray(image))
                bc, nm, mu = (arrays[key] for key in ("BC", "NM", "MU"))
                np.testing.assert_array_equal(nm[..., 0], nm[..., 1])
                np.testing.assert_array_equal(nm[..., 0], nm[..., 2])
                self.assertTrue(np.all(mu[..., 0] == 0) and np.all(mu[..., 2:] == 255))
                self.assertGreater(np.ptp(mu[..., 1]), 1)
                self.assertLessEqual(mu[..., 1].max(), 40)
                for axis in (0, 3):
                    self.assertGreater(np.ptp(nm[..., axis]), 2)
                if name in SHEER:
                    self.assertGreater(np.ptp(bc[..., 3]), 20)
                    see_through = (bc[..., 3] > 0) & (bc[..., 3] < 100)
                    self.assertTrue(np.any(see_through))
                    # Straight alpha: translucent threads retain their dyed color.
                    self.assertGreater(float(bc[see_through, 2].mean()), 95)
                else:
                    self.assertTrue(np.all(bc[..., 3] == 255))
                if name == "lace":
                    holes = bc[..., 3] == 0
                    self.assertGreater(holes.mean(), .20)
                    self.assertTrue(np.all(bc[holes, :3] == DYE))
                    self.assertTrue(np.all(nm[holes] == 128))
                    self.assertTrue(np.all(mu[holes, 1] == 0))
                normals.add(nm[..., [0, 3]].tobytes())
        self.assertEqual(len(normals), len(NAMES), "material structures must not be color variants")

    def test_periodic_fields_and_packed_wrapped_slope_sign(self):
        u = (np.arange(91)[None, :] + .5) / 91 + .139
        v = (np.arange(59)[:, None] + .5) / 59 + .327
        for name in NAMES:
            with self.subTest(name=name):
                base = _fields(name, u, v)
                for shifted in (_fields(name, u + 1, v), _fields(name, u, v - 1)):
                    for original, repeated in zip(base, shifted):
                        np.testing.assert_allclose(original, repeated, rtol=0, atol=1e-11)
        u, v = np.arange(256)[None, :] / 256, np.arange(128)[:, None] / 128
        du, dv = _slopes(np.sin(2*np.pi*u) + np.sin(2*np.pi*v), 1)
        self.assertGreater(du[0, 0], 0)
        self.assertGreater(dv[0, 0], 0)
        self.assertLess(du[0, 128], 0)
        self.assertLess(dv[64, 0], 0)
        np.testing.assert_allclose(du[:, 0], du[:, -1], atol=.001)
        np.testing.assert_allclose(dv[0], dv[-1], atol=.003)

    def test_seed_and_useful_mip_detail_without_dark_lace_halos(self):
        original = bake("knit", (259, 137), seed=18)
        same = bake("knit", (259, 137), seed=18)
        moved = bake("knit", (259, 137), seed=19)
        for key in original:
            self.assertEqual(original[key].tobytes(), same[key].tobytes())
            self.assertNotEqual(original[key].tobytes(), moved[key].tobytes())
        for name in NAMES:
            with self.subTest(name=name):
                tile = bake(name, (384, 212), seed=202)
                bc = np.asarray(tile["BC"].resize((96, 53), Image.Resampling.LANCZOS))
                visible = bc[..., 3] > 64
                self.assertGreater(float(bc[..., 2][visible].std()), 1.5)
                # NM alpha is a data axis; resizing RGBA directly would premultiply it.
                for channel in ("R", "A"):
                    slopes = np.asarray(tile["NM"].getchannel(channel).resize(
                        (96, 53), Image.Resampling.BOX))
                    self.assertGreaterEqual(np.ptp(slopes), 1)
                if name == "lace":
                    edge = (bc[..., 3] >= 26) & (bc[..., 3] <= 128)
                    self.assertGreater(edge.sum(), 300)
                    self.assertGreater(np.percentile(bc[edge, :3].min(axis=1), 5), 35)
                    self.assertGreater(np.ptp(bc[..., 3]), 180)

    def test_default_size_and_bad_arguments(self):
        self.assertEqual(bake("silk")["BC"].size, (1024, 512))
        for name, size, dye in (
            ("unknown", (24, 12), DYE), ("silk", (0, 12), DYE),
            ("silk", (24, 12), (1, 2)), ("silk", (24, 12), (1, 2, np.nan)),
        ):
            with self.subTest(name=name, size=size, dye=dye), self.assertRaises(ValueError):
                bake(name, size, dye=dye)


if __name__ == "__main__":
    unittest.main()

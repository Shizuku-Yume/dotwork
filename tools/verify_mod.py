#!/usr/bin/env python3
"""Deterministic verifier for Z_FemaleGlamour (works both standalone and on local RomFS)."""
from __future__ import annotations

import json
import argparse
import subprocess
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOD_DIR = ROOT / 'Z_FemaleGlamour'
sys.path.insert(0, str(MOD_DIR))

EXPECTED_YOUTH = frozenset({'025', '039', '048'})
EXPECTED_ADULT = frozenset({
    '010', '021', '021x', '022', '022e', '022x', '022y', '023', '023q', '023y',
    '024', '024y', '025y', '027', '027y', '031', '031y', '033', '033y', '034',
    '034y', '036', '036y', '037', '037y', '039y', '041', '044', '044y', '048y',
    '049', '049y', '050', '050y', '052', '052y', '054', '054y', '090', '090y',
    '091', '091y', '092', '092y', '093', '093y', '097', '097y', '098', '099',
    '099y', '100', '107', '107q', '113', '114', '114y', '145', '163',
})


def check_compile() -> None:
    for p in sorted(MOD_DIR.glob('*.py')):
        py_compile.compile(str(p), doraise=True)
    print(f'[OK] py_compile passed for {len(list(MOD_DIR.glob("*.py")))} modules')


def check_contracts(track: str = 'all') -> None:
    import numpy as np
    import couture_materials
    import daywear

    assert couture_materials.ADULT_CODES == EXPECTED_ADULT, (
        f'ADULT_CODES mismatch: extra={couture_materials.ADULT_CODES - EXPECTED_ADULT}, '
        f'missing={EXPECTED_ADULT - couture_materials.ADULT_CODES}'
    )
    assert couture_materials.YOUTH_CODES == EXPECTED_YOUTH
    assert len(couture_materials.LIGHTSKIN_RGB) == 62

    if track in ('all', 'b'):
        assert frozenset(daywear.CODES) == EXPECTED_YOUTH, f'daywear.CODES must be {EXPECTED_YOUTH}, got {set(daywear.CODES)}'
        # Synthetic cylindrical torso + brief coordinates
        n = 512
        theta = np.linspace(-np.pi, np.pi, n, dtype=np.float32)
        y = np.linspace(0.74, 1.38, n, dtype=np.float32)
        xyz = np.column_stack([0.14 * np.sin(theta), y, 0.11 * np.cos(theta)]).astype(np.float32)
        base_rgb = np.full((n, 3), 165, dtype=np.uint8)
        for code in sorted(EXPECTED_ADULT):
            out = couture_materials.shade_adult(code, xyz, base_rgb, couture_materials.LIGHTSKIN_RGB[code])
            assert out.shape == base_rgb.shape and out.dtype == np.uint8, f'bad shade_adult output for {code}'
            br = couture_materials.shade_brief(code, xyz[:128], base_rgb[:128])
            assert br.shape == (128, 3) and br.dtype == np.uint8, f'bad shade_brief output for {code}'
        for code in sorted(EXPECTED_YOUTH):
            out = daywear.shade(code, xyz, base_rgb)
            assert out.shape == base_rgb.shape and out.dtype == np.uint8
        print('[OK] Track B contract & 62-model synthetic shading checks passed')

    if track in ('all', 'a'):
        import skirt_panels
        import wardrobe
        import evening
        import surface_colors
        import veil
        import fitted
        import figure

        assert len(evening.DRESSES) == 0, f'evening.DRESSES must be empty, got {evening.DRESSES}'
        assert len(evening.WAISTS) == 0, f'evening.WAISTS must be empty, got {evening.WAISTS}'
        assert wardrobe.CODES == EXPECTED_ADULT | EXPECTED_YOUTH
        assert EXPECTED_YOUTH <= wardrobe.NATIVE
        assert wardrobe.CONTINUOUS == surface_colors.CODES
        panels = {mid[3:] for mid in skirt_panels.BY_MODEL}
        assert panels == ({c for c, look in couture_materials._LOOKS.items() if getattr(look, 'hem', 0)}
                          | set(skirt_panels._EXTRA))
        slots = [int(v) for v in skirt_panels.BY_MODEL.values()]
        assert slots == list(range(840, 840 + len(slots))), \
            f'skirt accessory slots must run contiguously from 840: {slots}'
        layers = [*skirt_panels.BY_MODEL.items(), *veil.BY_MODEL.items(), *fitted.BY_MODEL.items()]
        assert {key for key,_ in layers} == {'CD_'+c for c in wardrobe.CONTINUOUS}
        assert len({ac for _,ac in layers}) == len(layers) == len(wardrobe.CONTINUOUS)
        assert set(fitted.PANELS) == set(fitted._CUTS) == wardrobe.CONTINUOUS
        assert set(figure._PROFILES) == EXPECTED_ADULT
        assert {mid[3:] for mid in fitted._ACCESSORIES} == EXPECTED_ADULT
        assert len(set(fitted._ACCESSORIES.values())) == len(EXPECTED_ADULT)
        import make_female_glamour as g
        stock = {'CD_114','CD_114y','CD_145','BD_221','BD_228c'}
        native = {'CD_'+code for code in ('025','033','036','039','044','048')}
        assert g.STOCK_BODIES == stock and g.NATIVE == native
        assert g.PERSONAL == {'CD_'+c for c in wardrobe.CODES} - stock
        assert len(g.LOOKS) == 31 and set(g.DEFAULTS) <= g.PERSONAL
        assert len(g.DEFAULTS) == len(g.LOOKS)
        assert set(g.BODY_SHOES) <= g.PERSONAL
        assert len(g.PERSONAL - native) == 53
        print(f'[OK] Active: {len(g.LOOKS)} characters, {len(g.PERSONAL-native)} custom + {len(native)} native; stock excluded')


def check_audit_json() -> None:
    audit = json.loads((ROOT / 'data/model_geometry_audit.json').read_text())
    assert set(audit.keys()) == (EXPECTED_ADULT | EXPECTED_YOUTH)
    print(f'[OK] data/model_geometry_audit.json verified ({len(audit)} models)')


def preflight(mode='all'):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions; remove -O/PYTHONOPTIMIZE')
    check_compile()
    check_audit_json()
    check_contracts(mode)
    if mode == 'all':
        subprocess.run([sys.executable, 'tests/test_geometry_and_hosiery.py', '--generator'],
                       cwd=ROOT, check=True)
        subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_cut_review',
                        'tests.test_packed_gate', 'tests.test_drape_probe'], cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('all','a','b'), default='all')
    preflight(parser.parse_args().mode)

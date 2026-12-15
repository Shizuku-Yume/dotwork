#!/usr/bin/env python3
"""Deterministic verifier for Z_FemaleGlamour (works both standalone and on local RomFS)."""
from __future__ import annotations

import json
import os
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
REQUIRED_FULL_MODELS = frozenset({
    '010', '021', '021x', '023', '023q', '025y', '033y', '034', '039y', '041',
    '048y', '049', '049y', '050', '050y', '052', '052y', '091', '091y', '093y',
    '098', '107', '107q', '113', '145',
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
        import stockings
        import wardrobe
        import evening

        assert len(evening.DRESSES) == 0, f'evening.DRESSES must be empty, got {evening.DRESSES}'
        assert len(evening.WAISTS) == 0, f'evening.WAISTS must be empty, got {evening.WAISTS}'
        full_models = {m[3:] for m, k in stockings.BY_MODEL.items() if k in stockings.FULL}
        missing_full = REQUIRED_FULL_MODELS - full_models
        assert not missing_full, f'Missing required stockings.FULL models: {sorted(missing_full)}'
        assert EXPECTED_ADULT <= set(wardrobe.CODES), f'wardrobe.CODES missing adults: {sorted(EXPECTED_ADULT - set(wardrobe.CODES))}'
        assert EXPECTED_YOUTH <= set(wardrobe.CODES), f'wardrobe.CODES missing youth: {sorted(EXPECTED_YOUTH - set(wardrobe.CODES))}'
        print(f'[OK] Track A contract passed: {len(full_models)} FULL stocking models, {len(wardrobe.CODES)} wardrobe models')


def check_audit_json() -> None:
    audit = json.loads((ROOT / 'data/model_geometry_audit.json').read_text())
    assert set(audit.keys()) == (EXPECTED_ADULT | EXPECTED_YOUTH)
    print(f'[OK] data/model_geometry_audit.json verified ({len(audit)} models)')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    check_compile()
    check_audit_json()
    check_contracts(mode)

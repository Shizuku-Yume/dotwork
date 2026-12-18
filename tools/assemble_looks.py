"""Assemble complete fitting batches in a fresh directory. Never edits live mods."""
from compression import zstd
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

import ac_mesh
import cut_review
import look_routes
import packed_gate
import route_split


g = ac_mesh.g
TABLE = Path('GameData/AssetTable.bin')
ADULT = {mid[3:] for mid in g.PERSONAL & g.fitted._ACCESSORIES.keys()}
DAY = g.wardrobe.daywear.CODES


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(before, after, batch):
    # Array offsets change when the three promoted models gain an element.
    # Compare resolved names and terms, not addresses in the string pool.
    count = 0
    seen = set()
    for a,b in zip(before.records(),after.records(),strict=True):
        o = a['offset']
        for key in ('offset','name','groups'):
            if a[key] != b[key]:
                raise ValueError(f'{o:#x}: changed {key}')
        for field in (0x40,0x48,0xd8):
            if before.read_str(before.ptr_val(o+field)) != after.read_str(after.ptr_val(o+field)):
                raise ValueError(f'{o:#x}: changed head, hair or animation')
        if before.data[o+0x118:o+0x11c] != after.data[o+0x118:o+0x11c]:
            raise ValueError(f'{o:#x}: changed skin tone')
        old = [v for _,v in a['elements']]
        new = [v for _,v in b['elements']]
        mid = a['model']
        code = mid[3:]
        if mid not in g.PERSONAL or code not in batch.forms:
            if a['model_raw'] != b['model_raw'] or old != new:
                raise ValueError(f'{o:#x}: non-target record changed')
            continue
        route = batch.forms[code]
        variant = '7'+route.cloth[1:]
        if b['model_raw'] != a['model_raw']:
            if b['model_raw'] != 'CD_'+variant+code[3:] or b['groups']:
                raise ValueError(f'{o:#x}: unexpected preset substitution')
            if code in ('025y','039y','048y') and '5年後' not in b['name']:
                raise ValueError(f'{o:#x}: crossed chapter boundary')
            cloth = variant
            seen.add(code)
        else:
            cloth = route.cloth
        def item(number):
            return f'AC_{number}(Jnt_C_Head)'
        expected = [item(route.shoe) if v == item(route.replaces) else v for v in old]
        if mid in g.fitted.ATELIER_ONLY:
            expected.append(item(cloth))
        else:
            expected[expected.index(item(route.cloth))] = item(cloth)
        if new != expected or len(new)>4:
            raise ValueError(f'{o:#x}: {mid} lost an attachment: {expected} vs {new}')
        count += 1
    if seen != batch.forms.keys() or count != sum(r.records for r in batch.forms.values()):
        raise ValueError(f'Incomplete routes: {batch.forms.keys()-seen}, records={count}')
    return count


def combine(baseline, trials, work):
    selected = {}
    for folder in trials:
        report = json.loads((folder/'quality.json').read_text())
        if report['reference'] != str(baseline.resolve()) or report['technical'] != 'passed':
            raise ValueError(f'{folder}: incompatible baseline or incomplete trial')
        for code, look in report['outfits'].items():
            if code in selected:
                raise ValueError(f'Duplicate form {code}')
            if not look['motion']['ok'] or not look['animation']['ok'] or not look['preview']:
                raise ValueError(f'{code}: incomplete motion or preset evidence')
            selected[code] = folder, report['files'], look
    if selected.keys() != ADULT:
        raise ValueError(f'Expected the entire adult wardrobe, difference {selected.keys() ^ ADULT}')
    root = work/'romfs'
    g.OUT_ROMFS = root
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    binds = {n:g.get_bone_inv_bind(donor,n) for n in g.FOOT_CHAIN_NAMES}
    _,shoes,_ = g.patch_asset_table(binds, atelier_forms=set(g.fitted.ATELIER_ONLY))
    source = (root/TABLE).read_bytes()
    batch = look_routes.plan(source,ADULT)
    masks, old, looks = {}, {}, {}
    silhouettes = {}
    for code,route in batch.forms.items():
        folder, files, look = selected[code]
        variant = '7'+route.cloth[1:]
        keys = [route.model,'AC_'+route.shoe,'AC_'+route.cloth]
        if keys != look['assets']:
            raise ValueError(f'{code}: trial used different slots')
        for key in keys+['CD_'+variant+code[3:], 'AC_'+variant]:
            part = Path('Character')/key[:2]/key[3:]
            (root/part).mkdir(parents=True,exist_ok=True)
            for ext in (('bfres',) if key == route.model else ('bfres','matb')):
                path = part/f'{key}.{ext}.zst'
                src = folder/'romfs'/path
                if digest(src) != files['romfs/'+str(path)]:
                    raise ValueError(f'Changed after verification: {src}')
                shutil.copyfile(src,root/path)
        for key in keys[1:]:
            raw = zstd.decompress((root/f'Character/AC/{key[3:]}/{key}.bfres.zst').read_bytes())
            mesh = ac_mesh.mesh(raw)
            identity = hashlib.sha256(mesh['p']).hexdigest()
            if identity in silhouettes:
                raise ValueError(f'{key} duplicates {silhouettes[identity]} geometry')
            silhouettes[identity] = key
        masks[code] = cut_review.silhouette(mesh['p'],mesh['f'])
        if route.model in g.fitted.ATELIER_ONLY:
            raw = zstd.decompress((baseline/f'Character/CD/{code}/CD_{code}.bfres.zst').read_bytes())
            dress = next(s for s in g.parse_bfres_all_lods(raw)[2] if s['name'].endswith('_Dress__Mat_Dress'))
            p,_,_,f,*_ = g.read_lod_geom(raw,dress)
            old[code] = cut_review.silhouette(p,f[f.any(axis=1)])
        looks[code] = dict(look, trial=str(folder))
    old.update(cut_review.read_baseline(baseline,{c:f.cloth for c,f in batch.forms.items()
                                                if f.model not in g.fitted.ATELIER_ONLY}))
    for code, cut in cut_review.compare(masks, old, work).items():
        looks[code]['cut'] = cut
    raw, stats = look_routes.bind(source,batch,root)
    (root/TABLE).write_bytes(raw)
    before, after = route_split.load_table(baseline/TABLE), route_split.load_table(root/TABLE)
    stats['verified_rows'] = audit(before,after,batch)
    for code in DAY:
        mid = 'CD_'+code
        if not g.patch_female_cd_model(mid, shoe=shoes[mid]):
            raise FileNotFoundError(mid)
        packed_gate.check_asset(mid,zstd.decompress((root/f'Character/CD/{code}/{mid}.bfres.zst').read_bytes()),g)
    used = after.relocated_strings()
    # Keep the existing portrait, skin and shared-class overrides. Do not
    # carry forward retired footwear or stale unreferenced garment models.
    for src in baseline.rglob('*'):
        if not src.is_file():
            continue
        rel = src.relative_to(baseline)
        if rel.parts[:2] == ('Character','AC') and rel.parts[2] not in used:
            continue
        dest = root/rel
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dest)
        if rel.parts[0] in ('UI','Layout','Graphics') and digest(src) != digest(dest):
            raise ValueError(f'Changed shared image: {rel}')
    for mid in g.STOCK_BODIES:
        if (root/'Character'/mid[:2]/mid[3:]/(mid+'.bfres.zst')).exists():
            raise ValueError(f'Excluded model: {mid}')
    files = {str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}
    (work/'quality.json').write_text(json.dumps(dict(routing=stats, outfits=looks, files=files),allow_nan=False))
    print(work, len(files), 'files', stats, flush=True)


if __name__ == '__main__':
    mod = Path.home()/'Games/fefw-recomp/mods/Z_FemaleGlamour'
    os.environ.setdefault('FEFW_ASTCENC',str(mod/'bin/astcenc-avx2'))
    g.ASTCENC = Path(os.environ['FEFW_ASTCENC'])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=mod/'romfs')
    parser.add_argument('trials',type=Path,nargs='+')
    args = parser.parse_args()
    combine(args.baseline,args.trials,Path(tempfile.mkdtemp(prefix='v10-wardrobe-')))

"""Bind an isolated fitting batch to unique shoes and its own look-check presets."""
from pathlib import Path
import struct

from ac_mesh import g
import route_split as routes
# These four editions have no look-check row. Bind only their named
# standalone variant, never a shared class, chapter or battle condition.
SPECIAL = {'022': '馬確認：セオドラ-即位前', '022e': 'CS_セオドラ(異空間)',
           '023q': 'レダ-腕上げ', '107q': 'CS_コウカ'}


def plan(source, codes):
    table = routes.AssetTable(source)
    plans, issues = routes.derive_routes(table)
    if issues:
        raise ValueError([str(issue) for issue in issues])
    models = {'CD_'+code for code in codes}
    if not models <= g.PERSONAL & plans.keys():
        raise ValueError('Fitting requires individual custom models')
    # Rebuilding from the saved baseline must not reserve our own installed
    # slots a second time. Other mods and the source table remain occupied.
    roots = [root for root in routes._default_romfs_roots()
             if root.parent.name != 'Z_FemaleGlamour']
    used = routes.taken_ac_ids(table, roots)
    for model in models:
        variant = '7'+plans[model].cloth[1:]
        if variant in used:
            raise ValueError(f'{model}: reserved accessory {variant}')
        if any((root/'Character'/kind/number).exists() for root in roots
               for kind, number in [('CD', variant+model[6:]), ('AC', variant)]):
            raise ValueError(f'{model}: preset slot {variant} in use')
    ids = routes.allocate_ids([mid[3:] for mid in g.PERSONAL & g.fitted._ACCESSORIES.keys()],
                              used, range(600,700))
    batch = routes.build_routing({m:plans[m] for m in models}, ids)
    for form in batch.forms.values():
        if form.cloth != g.fitted._ACCESSORIES[form.model]:
            raise ValueError(f'{form.model}: unexpected garment slot')
    return batch


def bind(source, batch, root):
    """Repoint named presets without changing conditions or priority."""
    table = routes.AssetTable(source)
    result = routes.apply_routing(table, batch)
    audit = routes.verify_tables(table, routes.AssetTable(result.raw))
    if result.issues or not audit.ok or result.changed != sum(f.records for f in batch.forms.values()):
        raise ValueError((result.issues, audit.violations))
    out = bytearray(result.raw)
    changed = {}
    bound = set()
    for rec in table.records():
        model = rec['model']
        if model not in g.PERSONAL:
            continue
        code = model[3:]
        if code not in batch.forms:
            continue
        name = rec['name'] or ''
        if not (name == SPECIAL[code] if code in SPECIAL else name.startswith('ルック確認_')):
            continue
        bound.add(code)
        form = batch.forms[code]
        if model != rec['model_raw'] or rec['groups'] or (code in ('025y','039y','048y') and '5年後' not in rec['name']):
            raise ValueError(f'Unexpected preset: {rec["name"]}')
        (element,) = [off for off, name in rec['elements'] if name == f'AC_{form.cloth}(Jnt_C_Head)']
        preview = '7'+form.cloth[1:]
        suffix = code[3:]
        for off, key, tail in [(rec['offset']+routes.REC_MODEL, 'CD_'+preview+suffix, ''),
                               (element, 'AC_'+preview, '(Jnt_C_Head)')]:
            kind, number = key.split('_')
            for ext in ('bfres','matb'):
                path = Path(root)/'Character'/kind/number/f'{key}.{ext}.zst'
                if not path.is_file():
                    raise FileNotFoundError(path)
            struct.pack_into('<Q', out, 32+off, len(out)-32)
            out.extend((key+tail).encode()+b'\0')
            changed[off] = key+tail
    if bound != batch.forms.keys():
        raise ValueError(f'Missing fitting preset: {batch.forms.keys()-bound}')
    struct.pack_into('<I', out, 0, len(out))
    after = routes.AssetTable(bytes(out))
    restored = bytearray(out[:len(result.raw)])
    for off, expected in changed.items():
        if after.read_str(after.ptr_val(off)) != expected:
            raise ValueError(f'Invalid preset at {off:#x}')
        restored[32+off:40+off] = result.raw[32+off:40+off]
    if restored[4:] != result.raw[4:]:
        raise ValueError('Unexpected change outside fitting presets')
    return after.raw, {'shoe_rows':result.changed, 'preview_rows':len(changed)//2}

#!/usr/bin/env python3
"""Offline per-form shoe routing for the 53 custom adult outfits (V10).

Post-processing tool, separate from the V9 generator. Reads a generated
GameData/AssetTable.bin (the V9 patcher output, identical to the installed
mod table), finds every record routed to a custom personal form — a CD_*
model whose accessory list carries both an AC_8xx cloth accessory and an
AC_9xx shoe accessory — and re-points only the shoe element to a fresh,
per-form 3-digit AC id. Model code, head and other accessories, LightSkin
colour/tattoo fields, condition groups and class/story rows are preserved;
the only bytes rewritten are the shoe pointer values plus appended string
pool entries, so the change is auditable at byte level.

Elderly stock models (CD_114/114y/145, BD_221), the six native daywear
forms (CD_025/033/036/039/044/048, shoe but no cloth accessory), shared
bodies (CD_009, CD_381b, CD_375a/b, BD_21x/22x) and every unrelated NPC
route are never touched: they carry no cloth accessory, so they are not
classified as custom routes.

Usage:

    # Inspect a generated table, derive routes, allocate ids, emit the
    # routing table other generator steps consume:
    python3 tools/route_split.py scan romfs/GameData/AssetTable.bin \
        --romfs /path/to/base/romfs --romfs /path/to/mods/Z_FemaleGlamour/romfs \
        --json routes.json

    # Once the batch is approved, replace the shoe records in a scratch
    # copy of the table (never edits the installed file in place):
    python3 tools/route_split.py apply table_in.bin table_out.bin \
        --routes routes.json

    # Audit an applied table: byte-level "no changes elsewhere" proof:
    python3 tools/route_split.py verify table_in.bin table_out.bin

Downstream steps consume the routing table as a plain mapping:

    import route_split
    rt = route_split.load_routing('routes.json')
    rt.shoe_id('041')          # -> '624'   unique 3-digit shoe asset id
    rt.shoe_accessory('041')   # -> 'AC_624(Jnt_C_Head)'
    rt.forms['041'].cloth      # -> '850'   matching cloth accessory id
    rt.forms['041'].replaces   # -> '950'   shared V9 shoe it replaces

Building Character/AC/<id>/AC_<id>.bfres.zst + .matb.zst for each new id
is left to the asset steps; this tool only wires the routing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Accessory elements on the head joint carrying a bare 3-digit AC id.
AC_ELEMENT = re.compile(r'^AC_(\d{3})\(Jnt_C_Head\)$')
#: Referenced asset names used to build the "taken" set.
AC_NAME = re.compile(r'^AC_([0-9A-Za-z]+)')

#: AC ids in this band are mod-authored cloth accessories (skirt panels,
#: fitted panels, veils). A record carrying one is a custom-form route.
CLOTH_RANGE = range(800, 900)
#: AC ids in this band are the shared V9 shoe assets.
SHOE_RANGE = range(900, 1000)

#: Candidate band for the new per-form shoe ids. 8xx is the cloth band and
#: 9xx is the shared shoe band, so both are excluded by construction.
DEFAULT_BAND = range(600, 800)

RECORD_STRIDE = 0x180          # one asset row
DESC_COUNT = 0x12              # u16 row count inside the table descriptor
DESC_ROWS = 0x28               # ptr to first record (data offset)
REC_NAME = 0x08                # label string ptr
REC_NGROUPS = 0x20             # u16
REC_GROUPS = 0x28              # ptr to condition-group array
REC_MODEL = 0x30               # model string ptr
REC_NACC = 0x98                # u16 accessory count
REC_ACC = 0xa0                 # ptr to accessory pointer array
REC_TATTOO = 0xc8              # tattoo name ptr (preserved)
REC_TAT_RGB = 0xd0             # 4B tattoo colour (preserved)
REC_ANIM = 0xd8                # animation family ('Heels', preserved)
REC_SKIN = 0x118               # 4B LightSkin colour (preserved)

#: A model whose records carry a cloth accessory is a custom adult route.
#: These codes are the deliberate exclusions of the work order; kept here
#: only so the report can name them, never required for classification.
ELDERLY_MODELS = {'CD_114', 'CD_114y', 'CD_145', 'BD_221', 'BD_228c'}
NATIVE_DAYWEAR = {'CD_025', 'CD_033', 'CD_036', 'CD_039', 'CD_044', 'CD_048'}


# ---------------------------------------------------------------------------
# AssetTable reader / surgical rewriter
# ---------------------------------------------------------------------------

class AssetTable:
    """Parsed AssetTable.bin. Offsets are data-section relative; pointer
    values count from file byte 0x20, matching the V9 patcher."""

    def __init__(self, raw: bytes):
        self.raw = raw
        self.fsz, self.ds, self.nr, self.nl = struct.unpack_from('<IIII', raw, 0)
        if self.fsz != len(raw):
            raise ValueError(f'header size {self.fsz} != file size {len(raw)}')
        self.r0 = 0x20 + self.ds
        self.l0 = self.r0 + self.nr * 8
        self.sb = self.l0 + self.nl * 8
        self.data = raw[0x20:0x20 + self.ds]
        self.rels = list(struct.unpack_from(f'<{self.nr}Q', raw, self.r0))
        self.relset = frozenset(self.rels)
        self.labels = raw[self.l0:self.sb]
        self.pool = raw[self.sb:]

    # -- primitives -----------------------------------------------------
    def ptr_val(self, off: int) -> int | None:
        return struct.unpack_from('<Q', self.data, off)[0] if off in self.relset else None

    def read_str(self, v: int | None) -> str | None:
        if v is None or 0x20 + v < self.sb or 0x20 + v >= len(self.raw):
            return None
        s0 = 0x20 + v - self.sb
        e = self.pool.index(0, s0)
        return self.pool[s0:e].decode('utf-8', 'replace')

    # -- records --------------------------------------------------------
    def _desc_offset(self) -> tuple[int, int]:
        """(descriptor data offset, row count) of the アセットテーブル."""
        for at, name in struct.iter_unpack('<II', self.labels):
            if self.read_str(self.sb - 0x20 + name) == 'アセットテーブル':
                return at, struct.unpack_from('<H', self.data, at + DESC_COUNT)[0]
        raise ValueError('アセットテーブル not found in label section')

    def condition_groups(self, rec: int) -> list[list[str]]:
        p = self.ptr_val(rec + REC_GROUPS)
        if p is None or p >= self.ds - 16:
            return []
        ng = struct.unpack_from('<H', self.data, rec + REC_NGROUPS)[0]
        if p + ng * 16 > self.ds:
            return []
        out = []
        for gi in range(ng):
            gc = struct.unpack_from('<H', self.data, p + gi * 16)[0]
            gp = self.ptr_val(p + gi * 16 + 8)
            group = []
            if gp is not None and gp + gc * 8 <= self.ds:
                for k in range(gc):
                    s = self.read_str(self.ptr_val(gp + k * 8))
                    if s:
                        group.append(s)
            out.append(group)
        return out

    def accessories(self, rec: int) -> list[tuple[int, str | None]]:
        """(element data offset, string) for each accessory slot."""
        cnt = struct.unpack_from('<H', self.data, rec + REC_NACC)[0]
        p = self.ptr_val(rec + REC_ACC)
        out: list[tuple[int, str | None]] = []
        if p is not None and p < self.ds and 1 <= cnt <= 16:
            for k in range(cnt):
                out.append((p + k * 8, self.read_str(self.ptr_val(p + k * 8))))
        return out

    def records(self):
        desc, count = self._desc_offset()
        start = self.ptr_val(desc + DESC_ROWS)
        if start is None:
            raise ValueError('descriptor has no row pointer')
        for i in range(count):
            rec = start + i * RECORD_STRIDE
            cd = self.read_str(self.ptr_val(rec + REC_MODEL)) or ''
            yield {
                'offset': rec,
                'model': cd.split('(')[0].strip(),
                'model_raw': cd,
                'name': self.read_str(self.ptr_val(rec + REC_NAME)),
                'groups': self.condition_groups(rec),
                'elements': self.accessories(rec),
            }

    # -- string pool ----------------------------------------------------
    def find_str(self, s: str) -> int | None:
        """Pool offset of an existing string, if interned."""
        needle = s.encode('utf-8') + b'\x00'
        start = 0
        while True:
            i = self.pool.find(needle, start)
            if i < 0:
                return None
            if i == 0 or self.pool[i - 1] == 0:
                return i
            start = i + 1

    def relocated_strings(self) -> set[str]:
        """Every AC_* asset name referenced by relocated string pointers."""
        out = set()
        for ro in self.relset:
            v = struct.unpack_from('<Q', self.data, ro)[0]
            if v >= self.ds:
                s = self.read_str(v)
                if s:
                    m = AC_NAME.match(s)
                    if m:
                        out.add(m.group(1))
        return out


def load_table(path: str | Path) -> AssetTable:
    return AssetTable(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Route derivation
# ---------------------------------------------------------------------------

@dataclass
class FormPlan:
    """Everything the table itself proves about one custom form."""
    code: str                      # '041'
    model: str                     # 'CD_041'
    cloth: str                     # '850'
    shoe: str                      # '950' (shared V9 shoe)
    records: int = 0               # rows carrying the cloth accessory
    shoe_elements: list[int] = field(default_factory=list)  # data offsets
    record_offsets: list[int] = field(default_factory=list)


@dataclass
class RouteIssue:
    level: str                     # 'anomaly' | 'note'
    where: str                     # model or record offset
    detail: str

    def __str__(self):
        return f'[{self.level}] {self.where}: {self.detail}'


def _ac_id(s: str | None) -> int | None:
    if not s:
        return None
    m = AC_ELEMENT.match(s)
    return int(m.group(1)) if m else None


def derive_routes(table: AssetTable) -> tuple[dict[str, FormPlan], list[RouteIssue]]:
    """Classify records purely from the table. A model is a custom adult
    clothing route iff at least one of its records carries an AC_8xx cloth
    accessory; every such record must then carry exactly that one cloth AC
    and exactly one AC_9xx shoe. Anything else is reported, not guessed."""
    plans: dict[str, FormPlan] = {}
    cloth_seen: dict[str, set[str]] = {}
    shoe_seen: dict[str, set[str]] = {}
    issues: list[RouteIssue] = []

    for rec in table.records():
        model = rec['model']
        nums = [(eoff, _ac_id(s), s) for eoff, s in rec['elements']]
        cloths = [(eoff, s) for eoff, n, s in nums if n is not None and int(n) in CLOTH_RANGE]
        shoes = [(eoff, s) for eoff, n, s in nums if n is not None and int(n) in SHOE_RANGE]
        if not cloths and not shoes:
            continue
        if not cloths:
            continue  # shared body / native / NPC: shoe but no cloth -> leave
        if len(cloths) > 1:
            issues.append(RouteIssue('anomaly', f'{model}@{rec["offset"]:#x}',
                                     f'multiple cloth accessories: {[s for _, s in cloths]}'))
            continue
        cloth_id = AC_ELEMENT.match(cloths[0][1]).group(1)
        cloth_seen.setdefault(model, set()).add(cloth_id)
        if len(shoes) != 1:
            issues.append(RouteIssue('anomaly', f'{model}@{rec["offset"]:#x}',
                                     f'expected 1 shoe accessory, found {[s for _, s in shoes]}'))
            continue
        shoe_id = AC_ELEMENT.match(shoes[0][1]).group(1)
        shoe_seen.setdefault(model, set()).add(shoe_id)
        plan = plans.setdefault(model, FormPlan(code=model[3:], model=model,
                                                cloth=cloth_id, shoe=shoe_id))
        plan.records += 1
        plan.record_offsets.append(rec['offset'])
        plan.shoe_elements.append(shoes[0][0])

    # A record of a cloth-carrying model that lacks either accessory is not
    # normal: report it instead of silently routing or skipping it.
    for rec in table.records():
        model = rec['model']
        if model not in cloth_seen:
            continue
        nums = [_ac_id(s) for _, s in rec['elements']]
        if not any(n is not None and n in CLOTH_RANGE for n in nums):
            issues.append(RouteIssue('anomaly', f'{model}@{rec["offset"]:#x}',
                                     'custom-form record missing its cloth accessory'))
        if not any(n is not None and n in SHOE_RANGE for n in nums):
            issues.append(RouteIssue('anomaly', f'{model}@{rec["offset"]:#x}',
                                     'custom-form record missing its shoe accessory'))

    for model, ids in cloth_seen.items():
        if len(ids) > 1:
            issues.append(RouteIssue('anomaly', model, f'multiple cloth ids: {sorted(ids)}'))
    for model, ids in shoe_seen.items():
        if len(ids) > 1:
            issues.append(RouteIssue('anomaly', model, f'multiple shoe ids: {sorted(ids)}'))
    excluded = set(cloth_seen) & (ELDERLY_MODELS | NATIVE_DAYWEAR)
    for model in sorted(excluded):
        issues.append(RouteIssue('anomaly', model,
                                 'excluded model carries a cloth accessory; refusing to route'))
        plans.pop(model, None)
    return plans, issues


# ---------------------------------------------------------------------------
# Id allocation
# ---------------------------------------------------------------------------

def taken_ac_ids(table: AssetTable | None = None,
                 romfs_roots: list[str | Path] = ()) -> set[str]:
    """AC ids already in use: Character/AC/* directories of every given
    romfs (base game and installed mods) plus every AC_* name referenced by
    the table's relocated strings."""
    taken: set[str] = set()
    for root in romfs_roots:
        ac_dir = Path(root) / 'Character' / 'AC'
        if ac_dir.is_dir():
            for child in ac_dir.iterdir():
                taken.add(child.name)
    if table is not None:
        taken |= table.relocated_strings()
    return taken


def allocate_ids(codes: list[str], taken: set[str],
                 band: range = DEFAULT_BAND) -> dict[str, str]:
    """Deterministically assign one unused 3-digit id per code, ascending
    in band order over sorted codes. Rejects collisions and 8xx."""
    free = [n for n in band if not 800 <= n <= 899 and f'{n:03d}' not in taken]
    if len(free) < len(codes):
        raise ValueError(f'band {band.start}-{band.stop - 1} provides only '
                         f'{len(free)} free ids for {len(codes)} codes')

    return {code: f'{n:03d}' for code, n in zip(sorted(codes), free)}

# ---------------------------------------------------------------------------
# Routing table (artifact for other generator steps)
# ---------------------------------------------------------------------------

@dataclass
class FormRoute:
    code: str
    model: str
    shoe: str          # new unique 3-digit shoe id
    replaces: str      # shared V9 shoe id it replaces on this form
    cloth: str         # matching cloth accessory id
    records: int = 0


@dataclass
class RoutingTable:
    forms: dict[str, FormRoute]

    def shoe_id(self, code: str) -> str:
        return self.forms[code].shoe

    def shoe_accessory(self, code: str) -> str:
        return f'AC_{self.forms[code].shoe}(Jnt_C_Head)'

    def to_dict(self) -> dict:
        return {'kind': 'Z_FemaleGlamour/route-split', 'version': 1,
                'forms': {c: {'model': f.model, 'shoe': f.shoe,
                              'replaces': f.replaces, 'cloth': f.cloth,
                              'records': f.records}
                          for c, f in sorted(self.forms.items())}}

    @classmethod
    def from_dict(cls, d: dict) -> 'RoutingTable':
        if d.get('kind') != 'Z_FemaleGlamour/route-split':
            raise ValueError('not a route-split table')
        forms = {}
        for c, v in d['forms'].items():
            fr = FormRoute(code=c, model=v['model'], shoe=v['shoe'],
                           replaces=v['replaces'], cloth=v['cloth'],
                           records=v.get('records', 0))
            if not re.fullmatch(r'\d{3}', fr.shoe) or fr.shoe.startswith('8'):
                raise ValueError(f'{c}: {fr.shoe!r} is not a usable 3-digit shoe id')
            forms[c] = fr
        shoes = [f.shoe for f in forms.values()]
        if len(set(shoes)) != len(shoes):
            raise ValueError('routing table assigns one shoe id to multiple forms')
        return cls(forms)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2,
                                         ensure_ascii=False) + '\n')


def load_routing(path: str | Path) -> RoutingTable:
    return RoutingTable.from_dict(json.loads(Path(path).read_text()))


def build_routing(plans: dict[str, FormPlan], ids: dict[str, str]) -> RoutingTable:
    forms = {}
    for model, plan in sorted(plans.items()):
        forms[plan.code] = FormRoute(code=plan.code, model=model,
                                     shoe=ids[plan.code],
                                     replaces=plan.shoe, cloth=plan.cloth,
                                     records=plan.records)
    return RoutingTable(forms)


# ---------------------------------------------------------------------------
# Record replacement + audit
# ---------------------------------------------------------------------------

@dataclass
class ApplyResult:
    raw: bytes
    changed: int                 # elements re-pointed
    already: int                 # elements already carrying the new id
    issues: list[RouteIssue]


def apply_routing(table: AssetTable, routing: RoutingTable) -> ApplyResult:
    """Re-point the shoe element of every record of each routed model to
    its new AC id. Only the targeted 8-byte pointer values, the appended
    string pool tail and the header file-size field change."""
    out = bytearray(table.raw)
    appended = bytearray()
    new_pool_off: dict[str, int] = {}
    issues: list[RouteIssue] = []
    changed = already = 0

    models = {f.model: f for f in routing.forms.values()}
    seen_records: dict[str, int] = {m: 0 for m in models}

    def pool_off(s: str) -> int:
        """Pool offset of s, interning into the appended tail as needed."""
        if s in new_pool_off:
            return new_pool_off[s]
        existing = table.find_str(s)
        if existing is not None:
            new_pool_off[s] = existing
            return existing
        off = len(table.pool) + len(appended)
        appended.extend(s.encode('utf-8') + b'\x00')
        new_pool_off[s] = off
        return off

    for rec in table.records():
        form = models.get(rec['model'])
        if form is None:
            continue
        seen_records[form.model] += 1
        if form.shoe == form.replaces:
            issues.append(RouteIssue(
                'note', form.model,
                'new shoe id equals shared id; nothing to route'))
        want_old = f'AC_{form.replaces}(Jnt_C_Head)'
        want_new = f'AC_{form.shoe}(Jnt_C_Head)'
        hits = [eoff for eoff, s in rec['elements'] if s in (want_old, want_new)]
        shoe_hits = [eoff for eoff, s in rec['elements']
                     if (n := _ac_id(s)) is not None and n in SHOE_RANGE]
        if not hits:
            if shoe_hits:
                issues.append(RouteIssue(
                    'anomaly', f'{form.model}@{rec["offset"]:#x}',
                    f'shoe element is not {want_old}; record left untouched'))
            else:
                issues.append(RouteIssue(
                    'anomaly', f'{form.model}@{rec["offset"]:#x}',
                    'no shoe accessory on a custom-form record'))
            continue
        for eoff, s in rec['elements']:
            if s == want_new:
                already += 1
            elif s == want_old:
                off = pool_off(want_new)
                # Element stays a relocation; only its target changes.
                assert eoff in table.relset, f'{eoff:#x} is not a relocation'
                struct.pack_into('<Q', out, 0x20 + eoff, table.sb - 0x20 + off)
                changed += 1

    for model, count in seen_records.items():
        if count == 0:
            issues.append(RouteIssue('anomaly', model, 'model not present in table'))
        elif count != models[model].records and models[model].records:
            issues.append(RouteIssue(
                'note', model,
                f'expected {models[model].records} records, found {count} '
                f'(regenerated table; verify before shipping)'))

    if appended:
        out += appended
        struct.pack_into('<I', out, 0, len(out))
    return ApplyResult(raw=bytes(out), changed=changed, already=already, issues=issues)


# ---------------------------------------------------------------------------
# Verification: prove nothing outside the shoe elements changed
# ---------------------------------------------------------------------------

@dataclass
class VerifyResult:
    ok: bool
    changed_elements: int
    per_form: dict[str, dict]    # model -> {'old','new','count'}
    violations: list[str]


def verify_tables(before: AssetTable, after: AssetTable) -> VerifyResult:
    """Compare two tables: identical section counts, labels and relocation
    lists, a purely appended string pool, and record bytes identical except
    relocated shoe elements whose old string became a new AC_xxx string on
    a custom-form (cloth-carrying) model."""
    violations: list[str] = []
    if (before.ds, before.nr, before.nl) != (after.ds, after.nr, after.nl):
        violations.append(
            f'section counts differ: '
            f'{(before.ds, before.nr, before.nl)} != {(after.ds, after.nr, after.nl)}')
        return VerifyResult(False, 0, {}, violations)
    if before.rels != after.rels:
        violations.append('relocation table differs')
    if before.labels != after.labels:
        violations.append('label section differs')
    if not after.pool.startswith(before.pool):
        violations.append('string pool is not a pure append')

    # Map accessory element -> owning record on the input table.
    elem_owner = {}
    rec_model = {}
    for rec in before.records():
        rec_model[rec['offset']] = rec['model']
        for eoff, _ in rec['elements']:
            elem_owner[eoff] = rec['offset']
    plans, _ = derive_routes(before)
    custom_models = set(plans)

    # 1. Every changed relocation must be an accessory element on a
    #    custom-form record whose string goes from a shared 9xx shoe to a
    #    fresh non-8xx 3-digit AC id.
    changed_elements = 0
    per_form: dict[str, dict] = {}
    allowed_qwords = set()
    for ro in before.relset:
        v_old = struct.unpack_from('<Q', before.data, ro)[0]
        v_new = struct.unpack_from('<Q', after.data, ro)[0]
        if v_old == v_new:
            continue
        s_old, s_new = before.read_str(v_old), after.read_str(v_new)
        n_old, n_new = _ac_id(s_old), _ac_id(s_new)
        rec_off = elem_owner.get(ro)
        model = rec_model.get(rec_off)
        if rec_off is None or model not in custom_models or \
                n_old is None or n_old not in SHOE_RANGE or \
                n_new is None or 800 <= n_new <= 899:
            violations.append(
                f'relocation {ro:#x} changed {s_old!r} -> {s_new!r} '
                f'(record {rec_off and hex(rec_off)} model {model})')
            continue
        entry = per_form.setdefault(model, {'old': s_old, 'new': s_new, 'count': 0})
        if entry['old'] != s_old or entry['new'] != s_new:
            violations.append(
                f'{model}: inconsistent shoe remap '
                f'{entry["old"]}->{entry["new"]} then {s_old}->{s_new}')
        entry['count'] += 1
        changed_elements += 1
        allowed_qwords.add(ro)

    # 2. No record's model, name or conditions may change.
    after_rows = {rec['offset']: rec for rec in after.records()}
    for rec in before.records():
        other = after_rows.get(rec['offset'])
        if other is None:
            violations.append(f'record {rec["offset"]:#x} missing in output')
            continue
        if rec['model_raw'] != other['model_raw']:
            violations.append(f'record {rec["offset"]:#x}: model '
                              f'{rec["model_raw"]!r} -> {other["model_raw"]!r}')
        if rec['name'] != other['name']:
            violations.append(f'record {rec["offset"]:#x}: name changed')
        if rec['groups'] != other['groups']:
            violations.append(f'record {rec["offset"]:#x}: conditions changed')

    # 3. Outside the allowed shoe-element qwords, every byte of the data
    #    section must be identical (covers LightSkin, tattoo, animation
    #    pointer, counts and all untouched records).
    prev = 0
    for ro in sorted(before.rels):
        if before.data[prev:ro] != after.data[prev:ro]:
            violations.append(
                f'data section changed at {prev:#x}..{ro:#x} (non-pointer bytes)')
            break
        if ro not in allowed_qwords and \
                before.data[ro:ro + 8] != after.data[ro:ro + 8]:
            violations.append(f'relocation {ro:#x} changed outside shoe elements')
        prev = ro + 8
    if before.data[prev:] != after.data[prev:]:
        violations.append(f'data tail changed at {prev:#x}.. (non-pointer bytes)')

    ok = not violations
    return VerifyResult(ok, changed_elements, per_form, violations)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_romfs_roots() -> list[Path]:
    roots = []
    base = Path(os.environ.get(
        'FEFW_BASE_ROMFS', '/home/shizuku/Games/fefw-recomp/nup_dump/base/romfs'))
    if base.is_dir():
        roots.append(base)
    mods_root = Path(os.environ.get(
        'FEFW_MODS', '/home/shizuku/Games/fefw-recomp/mods'))
    if mods_root.is_dir():
        roots.extend(sorted(p for p in mods_root.glob('*/romfs') if p.is_dir()))
    return roots


def _parse_band(spec: str) -> range:
    lo, hi = spec.split(':')
    return range(int(lo), int(hi))


def _run_scan(args) -> int:
    table = load_table(args.table)
    plans, issues = derive_routes(table)
    roots = [Path(p) for p in args.romfs] or _default_romfs_roots()
    taken = taken_ac_ids(table, roots)
    try:
        ids = allocate_ids([p.code for p in plans.values()], taken,
                           band=_parse_band(args.band))
    except ValueError as e:
        print(f'allocation failed: {e}', file=sys.stderr)
        return 1
    routing = build_routing(plans, ids)
    anomalies = [i for i in issues if i.level == 'anomaly']
    for issue in issues:
        print(issue, file=sys.stderr)
    print(f'{len(plans)} custom forms, '
          f'{sum(p.records for p in plans.values())} records, '
          f'{sum(len(p.shoe_elements) for p in plans.values())} shoe elements')
    for code, form in routing.forms.items():
        print(f'  {code:>4}  {form.model:<8} cloth AC_{form.cloth} '
              f'shoe AC_{form.replaces} -> AC_{form.shoe}  ({form.records} recs)')
    if args.json:
        routing.save(args.json)
        print(f'routing table -> {args.json}')
    return 1 if anomalies and not args.force else 0


def _run_apply(args) -> int:
    table = load_table(args.table_in)
    if args.routes:
        routing = load_routing(args.routes)
        roots = [Path(p) for p in args.romfs] or _default_romfs_roots()
        taken = taken_ac_ids(table, roots)
        for form in routing.forms.values():
            if form.shoe in taken:
                print(f'[note] {form.code}: AC_{form.shoe} already in use '
                      f'(expected only when re-applying a routed table)',
                      file=sys.stderr)
    else:
        plans, issues = derive_routes(table)
        for i in issues:
            print(i, file=sys.stderr)
        roots = [Path(p) for p in args.romfs] or _default_romfs_roots()
        ids = allocate_ids([p.code for p in plans.values()],
                           taken_ac_ids(table, roots),
                           band=_parse_band(args.band))
        routing = build_routing(plans, ids)
    result = apply_routing(table, routing)
    for issue in result.issues:
        print(issue, file=sys.stderr)
    Path(args.table_out).write_bytes(result.raw)
    print(f're-pointed {result.changed} shoe elements'
          + (f' ({result.already} already routed)' if result.already else '')
          + f' -> {args.table_out}')
    if args.routes_out:
        routing.save(args.routes_out)
        print(f'routing table -> {args.routes_out}')
    return 1 if any(i.level == 'anomaly' for i in result.issues) and not args.force else 0


def _run_verify(args) -> int:
    before = load_table(args.table_in)
    after = load_table(args.table_out)
    res = verify_tables(before, after)
    for model, ch in sorted(res.per_form.items()):
        print(f'  {model:<8} {ch["old"]} -> {ch["new"]}  x{ch["count"]}')
    for v in res.violations:
        print(f'VIOLATION: {v}', file=sys.stderr)
    print(f'{res.changed_elements} shoe elements re-pointed; '
          f'{"OK" if res.ok else "FAILED"}')
    return 0 if res.ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--band', default=f'{DEFAULT_BAND.start}:{DEFAULT_BAND.stop}',
                        help='candidate id band, e.g. 600:800 (8xx always excluded)')
    common.add_argument('--romfs', action='append', default=[],
                        help='romfs root whose Character/AC dir marks taken ids '
                             '(repeatable; default: base romfs + all installed mods)')
    common.add_argument('--force', action='store_true',
                        help='exit 0 even when anomalies were reported')
    p = sub.add_parser('scan', parents=[common],
                       help='derive routes, allocate ids, optionally write JSON')
    p.add_argument('table')
    p.add_argument('--json')
    p.set_defaults(run=_run_scan)
    p = sub.add_parser('apply', parents=[common],
                       help='re-point shoe records in a scratch table copy')
    p.add_argument('table_in')
    p.add_argument('table_out')
    p.add_argument('--routes', help='approved routing JSON from scan')
    p.add_argument('--routes-out', help='also write the routing JSON used')
    p.set_defaults(run=_run_apply)
    p = sub.add_parser('verify', parents=[common],
                       help='audit an applied table against its input')
    p.add_argument('table_in')
    p.add_argument('table_out')
    p.set_defaults(run=_run_verify)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == '__main__':
    raise SystemExit(main())

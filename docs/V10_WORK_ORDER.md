# V10 Haute Désir · Internal Work Order

This is an internal execution brief for the local agent and Slack Dots. It is not a release product. Do not change the installed V9 while authoring.

## Scope

Create a genuinely new adult glamour wardrobe for every active personal form below. `025`, `039`, `048` early forms remain age-appropriate native daywear. `114`, `114y`, `145`, the elderly disguise and elderly NPC records remain stock: no recolour, portrait, body, shoe, hosiery, or garment override.

Active forms:

- 010 Aurora; 021, 021x Orhel; 041 Niney; 100 Cleobulus; 107, 107q Kouka.
- 024, 024y Anatolia; 022, 022e, 022x, 022y Theodora; 031, 031y Dante; 034, 034y Ursula.
- 099, 099y Alexandra; 054, 054y Halvin; 113 Aswan.
- 037, 037y Fianna; 091, 091y Sophia; 163 Anna; 044, 044y Lilian; 036, 036y Ludia.
- 023, 023q, 023y Leda; 098 Jasmine; 092, 092y Katanya; 090, 090y Noctula; 093, 093y Nydine.
- 050, 050y Olympia; 049, 049y Mikaela; 027, 027y Ultand; 033, 033y Esmeralda; 052, 052y Saran; 097, 097y Inyoni.
- 025y Tiara; 039y Loretta; 048y Mu.

## Design allocation

Each form gets a complete outfit identity, not a shared template with a new dye. Preserve the character's canon prosthesis, head, body identity and animation routing.

| Direction | Forms | Required silhouette language |
|---|---|---|
| Swan / celestial | 010 | layered petal or feather silhouette, asymmetric rear drape |
| Gothic / velvet | 021, 021x, 041, 090, 090y, 093, 093y | open back or asymmetric torso, independent tails or wing-like panels |
| Glass / avant-garde | 100, 049, 049y | hard geometric cuts, offset panels, no floral shorthand |
| Eastern / brocade | 107, 107q, 098, 113 | real crossed fronts, wrap logic, woven trim, no painted faux collars |
| Elemental / leaf / water | 024, 024y, 052 | independently layered organic panels and asymmetric drape |
| Sovereign / court | 022 family, 099 family, 034 family | distinct train, bustle, side pannier or princess construction per form |
| Intellectual / relaxed | 031 family, 027 family | shirt, knit, vest or robe silhouettes; not another bodycon mini |
| Sweet / doll / lolita | 037 family, 091 family, 036 family, 044 family | real tiered skirts, cuffs, bows, socks and closed princess shoes |
| Dance / stage | 023 family, 092 family, 050 family | dance-specific asymmetry, tails, fringe or pleat motion; each form differs |
| Fox / tailored | 054 family, 163 | leather/suede tailoring, apron or utility details without stock pouches |
| Peacock / couture | 033 family, 052y | rear-focused structure or long drape, clean front and distinct lining |
| Tropical / sari | 097 family | tied wrap and hanging cloth with actual knot geometry |
| Adult witch / princess | 039y, 025y, 048y | separate adult design; never reuse the early form's daywear geometry |

The pattern generator needs a complete body surface covering the waist and leg section. A personal `CD_041_Body__Mat_Body` is torso-only and correctly rejects a skirt section at Y=1.010; use the complete `CD_007` donor or first graft a complete target body, then run `blender_fit.refit` to restore the character-specific shape. This is a real limitation, not a hidden fallback.

The table is a direction grouping, not permission to reuse one mesh. Within a family, every form must have at least one changed upper silhouette and one changed lower silhouette. The four 022 forms are four constructions, not four recolours.

## Toolchain contract

Use the internal tools as soon as their patches land:

- `tools/blender_pattern.py`: new skirt/panel geometry. Use styles and parameters, not fixed output meshes.
- `tools/blender_fit.py`: fit a new mesh to a target body, preserve named bone palette and four weights.
- `tools/blender_bow.py`, `blender_plume.py`, `blender_lace.py`, `blender_last.py`, `stocking_studio.py`: independent trim, last and hosiery studies.
- `tools/fabric_bake.py`: BC/NM/MU channel baking for silk, velvet, satin, organza, chiffon, lace, leather, suede, knit, embroidery, hosiery, skin and hair.
- `tools/hair_detail.py`: optional hair wisps and directional atlas detail; do not overwrite shared HR source textures.
- `tools/blender_rig.py`: local skeleton, body collision, pose samples and action checks.
- Existing `tools/fefw-fit.py`, `tools/packed_gate.py`, `tools/drape_probe.py`, `tools/cut_review.py`, `tools/morph.py`: build in a temp RomFS, read back, compare, and report. Never install a partial build.

## Blender delivery interface

Implement `tools/look_NNN.py` with `build(body, level)` returning a list of `(mesh, fabric, hex_rgb, binding)` tuples. Use `from atelier import panel, shell` from the tools directory. `body` is a complete bind-pose dictionary with `p,n,uv,f,j,w,palette`. Meshes use per-vertex `p,n,uv` and triangle `f` arrays, metres, UV [0,1]. `panel(net, level, pleats=0, bulge=0)` takes four rows of three XYZ control points in **millimetres**, from root to hem, bulge in mm. `shell(grid, thickness=.0016)` closes a curved rows × columns × 3 fabric surface in **metres** with a lining and edge walls. Supply your own cut lines and drape. Avoid repeated endpoints within a row. Binding is `fit` for torso, `skirt` for free hems, or a real joint name such as `Jnt_C_Spine2` for a rigid ornament. Up to eight distinct (fabric, six-digit hex without #) pairs. Only opaque pieces enter the shadow. Five total budgets in vertices/triangles: 12455/15027, 9692/11270, 6952/7513, 3757/3756, 1739/1502. Keep the entire outfit in budget at each level.

Reference cross sections in mm (Y: half-width, rear Z, front Z): 750:162,-82,64; 900:159,-115,73; 950:158,-120,84; 1000:139,-101,84; 1050:108,-61,80; 1100:88,-54,87; 1150:103,-71,99; 1200:117,-85,137; 1225:123,-92,147; 1300:150,-92,86; 1350:158,-77,49. Shoulder centre X=±150, Y=1310. The bind pose has lowered arms: Y ≈ 1450 − 0.93 |X|, Z ≈ −19, radius 35–46 mm. Exclude arms when measuring the torso. These dimensions are for garment layout, not a replacement for the local fit pass.

## Hard technical rules

- Game space: metres, +Y up, +Z forward. Bone mapping by name, never by copied palette index.
- Generate visible LOD0-4 and a valid shadow mesh. Stay within the accessory allocation; never truncate. Refined geometry must preserve distant levels unless deliberately authored for that level.
- Valid finite positions, normals, UVs, indices, four nonnegative normalized weights, valid palette and updated bounds. Keep UV seams explicit and provide mip gutters.
- Clothing needs real thickness, lining, hem/binding, contact offsets and overlap order. A colour/texture-only change is not a new outfit.
- Closed-toe footwear only. No sandals, open toes, fish-mouth shoes, metal rings, ankle rings, thigh rings, safety shorts, oversized armour, or leftover stock parts.
- Do not edit AssetTable routing, portrait skin tables, heads, excluded stock forms, or the three early forms during a clothing task.
- Do not claim in-engine cloth physics from offline Blender relaxation. Record it as an offline stress result; actual game animation is a separate gate.

## Human acceptance gates

1. **Black silhouette:** front, 45° and rear must distinguish the design from the old form and its nearest existing form. Colour and pattern do not count.
2. **Clay mesh:** thickness, lining, cuffs, seams, folds, bows, lace holes and shoe construction must be geometric where visible.
3. **Material:** BC/NM/MU maps preserve the original cel-friendly look; no plastic highlight, black transparency halo, flattened lace or cross-leg texture streaks.
4. **Motion:** all five LODs, forward/back 25° leg probes, seam gap, body clearance and pinned-panel sag. Review strain regressions against the V9 baseline.
5. **Game compatibility:** packed gate, CD surface gate, route/portrait preservation, all affected class/story rows, and final whole-mod regression.

Every delivery must include: exact form codes, nearest old design, silhouette differences, material/hosiery/shoe choices, motion risks, commands run, results, untested limits, and the patch. No batch expansion until its pilot passes all gates.

## Production order

First pilot: 041 Niney, 010 Aurora, 037 Fianna, 031 Dante, 098 Jasmine, 090 Noctula, 054 Halvin, 023 Leda. These eight must demonstrate eight different silhouettes before the remaining forms are assigned. After pilot acceptance, parallelize by direction grouping, one Dot per non-overlapping form set. Shared generators and routing remain single-owner changes.

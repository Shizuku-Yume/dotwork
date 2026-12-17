# Z_FemaleGlamour V2 Rework Spec — High-Impact Boudoir Couture & Sleek Silhouette Pass

> Archived V2 brief. Its scope, file ownership and acceptance rules have been superseded by [the current workflow](../README.md).

> **Scope:** Strictly the **59 adult character models** (`couture_materials.ADULT_CODES`).
> **Untouched:** The 3 early-chapter youth models (`025`, `039`, `048`, `YOUTH_CODES`) and `daywear.py` MUST NOT be altered.

## 1. Visual Acceptance Failure Diagnosis (Why V1 Failed Review)

Four-angle 3D renders of all 62 real BFRES models exposed four systematic defects across ~35 of the 59 adult models:

1. **Lumpy hip/waist "pool-floaty / lampshade / diaper" bulges** (`010`, `021/021x`, `024/024y`, `025y`, `033/033y`, `036`, `041`, `044`, `048y`, `052/052y`, `091/091y`, `098`, `099/099y`, `100`, `113`):
   - `short_cuts.skirt()` only ramped radial clamping via `_smooth(t/.32)`, leaving `y ∈ [0.86, 1.04]` wide and bloated (`ell_r = 1.3–2.6`), and left separate waist-peplums / hip-rings / overskirts attached even where stock `Mat_Body` (`body_pelvis >= 90`) or `AC_8xx` FULL (`y <= 0.955`) already provides a sleek anatomical pelvis underneath.
2. **Residual bulky stock armor, puffy sleeves, scarves, pouches & shin greaves** (exact island coordinates & joints recorded in `data/v2_rejection_audit.json`):
   - `163`: 12+ metal knee/shin greave islands (`y=[0.16, 0.61]` on `L/R_Knee, L/R_Leg1/2`; stock `Mat_Body` already has `calves=320, thighs=124, pelvis=206` underneath!) + bulky neck collar (`y=[1.30, 1.46]`).
   - `024y`: giant white shoulder armor plates, spiky waist peplum flaps, and leg ribbon strips.
   - `037y`: giant puffy Michelin-man outer arm balloons (`body_arms=(292/142/14)`).
   - `050`: giant puffy white sleeves (contrast sleek `050y`; `050` has `ua=120, fa=116`).
   - `054y`: giant dangling bell sleeves (`Fl/Fr/El/Er` + flared cuff islands).
   - `027y`: bulky silver shoulder cowl/capelet + puffy black outer sleeves.
   - `039y`: bulky shoulder hood/collar (`y >= 1.28`) + giant puffy purple sleeves (`body_arms=(248/158/80)`).
   - `091y`: giant puffy off-shoulder white pillow/sleeves (`body_arms=(294/170/116)`).
   - `093y`: giant feathered bird-wing left shoulder pauldron (`body_arms=(206/85/65)`).
   - `097y` & `097`: giant bulky jeweled hip belt with round green/gold medallions (`097y`) + asymmetrical side hip flap (`097`).
   - `098`: bulky shoulder collar + chunky beige leather belt blocks.
   - `114` & `114y`: furry neck collar (`114`) + `R_ShoulderArmor` & collar (`114y`).
   - `145`: giant bulky beige neck scarf/hood (`y=[1.28, 1.44]`; stock `neck=112, arms=174/174/120`).
   - `049y`: two boxy square black hip pouches.
   - `041`: spiky white shoulder fins sticking up behind the neck (`y > 1.32`).
   - `010`: bloated waist-flounce / diaper ring around hips (`bridge` + flounce).
   - `036` & `044`: protruding tan waist-ring / peplum bulge around hips.
   - `022e / 022x / 022y`: protruding outer shoulder/cape plates (`R_CapeBack0`, `SkirtC0`/`SkirtF0` hip flaps, protruding outer arm plates where bare arm underlies). Note: keep canon inner right prosthetic forearm on `022x/022e/022y` where `Mat_Body` has no right forearm, and note `022` is canonically right-armless (`即位前/右腕無し`).
3. **Conservative, boxy, low-contrast & washed-out V1 materials (`couture_materials.py`)**:
   - 11 models (`010`, `024/024y`, `037/037y`, `052/052y`, `091/091y`, `099/099y`) used flat opaque white / cream / baby-blue that disappears into `LIGHTSKIN_RGB` and reads like bandages or a nurse uniform (`052/052y`).
   - Almost all bodices were 100% opaque solid blocks with zero translucent sheer chiffon/mesh layering, timid necklines (e.g. tiny 3 cm heart badge on `107/107q`, covered chest on `033`, `052`, `145`, `163`, `098`), and boxy full-coverage shorts/skirts from behind instead of sculpted cheeky / T-back high-cut silhouettes and garter straps.
4. **Chalky pale stockings (`hosiery.py`)**:
   - `sheer_white_20d`/`25d` read too chalky/opaque on fair skin; needs genuinely sheer translucent glossy 12D–18D pearl/smoke/black/wine/plum hosiery with crisp lace stay-up tops and backseams.

---

## 2. Shared Cross-Track Contract (Unchanged Interfaces — Zero Merge Conflicts)

- `Z_FemaleGlamour/couture_materials.py` keeps the exact public exports:
  - `ADULT_CODES` (59 codes), `YOUTH_CODES` (`025`, `039`, `048`), `LIGHTSKIN_RGB` (62 codes)
  - `shade_adult(code: str, xyz: np.ndarray, rgb: np.ndarray, skin_rgb: tuple[int,int,int] | None = None) -> np.ndarray`
  - `shade_brief(code: str, xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray`
- **Track A (`@dot2`) owns ONLY:**
  - `Z_FemaleGlamour/wardrobe.py`
  - `Z_FemaleGlamour/short_cuts.py`
  - `Z_FemaleGlamour/light_outerwear.py`
  - `Z_FemaleGlamour/stockings.py`
  - `Z_FemaleGlamour/hosiery.py`
  - `Z_FemaleGlamour/evening.py`
  - `Z_FemaleGlamour/make_female_glamour.py`
  - `tests/test_geometry_and_hosiery.py`
- **Track B (`@dot4`) owns ONLY:**
  - `Z_FemaleGlamour/couture_materials.py`
  - `tests/test_couture_materials.py`
- **Forbidden for BOTH tracks:**
  - NEVER edit `daywear.py`, `portraits.py`, `couture_shoes.py`, `data/*.json`, or `tools/verify_mod.py`.
  - NEVER add `try/except` swallowing, fallback defaults, or defensive skip logic.

---

## 3. Track A (`@dot2`) Detailed Requirements — Sleek Hourglass Geometry, Full Junk Stripping & Ultra-Sheer Hosiery

### A1. Silhouette Overhaul (`short_cuts.py` & `wardrobe.py`)
1. **Expand `BODY` (true skirtless high-cut bikini / bodysuit silhouette) from 17 → 49 models, keeping ONLY 10 models as ultra-tight `MICRO_SLIT` skirts:**
   - **Kept as `MICRO_SLIT` (10 models ONLY — ultra-tight vacuum-fitted micro-mini `hem = 0.80–0.82` with hip-high side slit up to `y = 0.945`, ZERO barrel/bustle bulge):**
     `021`, `021x`, `034`, `034y`, `093`, `093y`, `107`, `107q`, `145`, `163`.
   - **All other 49 adult models → `BODY` (skirtless / high-cut bodysuit / micro-bikini):**
     Includes promoting `022/022e/022x/022y`, `024/024y`, `025y`, `027/027y`, `031/031y`, `033/033y`, `036/036y`, `037/037y`, `041`, `044/044y`, `048y`, `052/052y`, `091/091y`, `097/097y`, `098`, `099/099y`, `100`, `113` into `BODY`!
   - **CRITICAL HOLE-FREE INVARIANT when promoting to `BODY`:**
     - If an outer skirt / peplum / hip-sash island is separable below the waist (`hi[1] <= 1.12`) AND the model has underlying pelvis coverage (`full == True` OR `body_cov['pelvis'] >= 80`), **DELETE** the outer skirt/peplum island cleanly so the sleek high-cut brief + legs show directly!
     - If a model's skirt is welded into a continuous torso-to-skirt shell (`hi[1] > 1.12`, e.g., `052/052y`, `091/091y`, `025y`, `041`, `113`, `049`, `050`, etc.), NEVER delete the torso — instead classify as `'facing'` (or `'hem'` for `113` with monotone `slit_limit_113`) and **vacuum-fit + arch it into a razor-tight high-cut V-leotard / micro-bikini bottom (`hem ≈ 0.81–0.84` at center, curving cleanly up to `0.945` at outer hips!)**.
     - For `113`: keep its monotone projective `_drape_113` math so all 5 LODs + Shadow keep 100% positive normal dots, while tightening its radial scale and raising its hem + slit into a sleek, close-fitting high-cut silhouette (NO wide balloon cabbage skirt!).
2. **Eliminate ALL waist/hip "pool-floaty / lampshade / diaper" radial bulges across ALL 59 adult models:**
   - In `short_cuts.skirt()` and `short_cuts.bridge()`:
     - Start radial compression immediately below `pivot = 1.07` using a fast smooth ramp (`_smooth((pivot - y) / 0.10)`) so waist peplums, hip-rings, and upper skirt flounces at `y ∈ [0.84, 1.04]` are pulled **tight against the hourglass body contour**!
     - Use an anatomical hourglass ellipse limit: narrowest at the waist (`y = 1.04`, `limit ≈ 0.83`), gently curved at the hip (`y = 0.90`, `limit ≈ 0.93` on `x/0.165, z/0.125`), tapering cleanly inward on the upper thigh (`y = 0.78`, `limit ≈ 0.85`).
     - Tighten the soft-clamp compression (`excess / (1 + 18 * excess)`) while keeping the derivative strictly positive (`> 0`) so nested cloth layers NEVER invert or self-intersect across any LOD!
   - Also apply this radial hourglass vacuum-fit to any retained lower-torso/waist-ring island (`lo[1] < 1.04`, `ell_r > 1.05`, non-arm, non-body) on `010`, `025y`, `033`, `036`, `044`, `048y`, `052/052y`, `091/091y`, `099`, `100` so ZERO pool-floaty/diaper rings survive!

### A2. Complete Removal of Residual Stock Armor / Puffy Sleeves / Scarves / Pouches / Shin Greaves (`light_outerwear.py` & `wardrobe.py`)
Use exact bounding boxes and joint sets from `data/v2_rejection_audit.json` to strip every audited defect while preserving complete arms/hands/necks (never creating floating hands or holes):
- `163`: Remove ALL knee/shin greave islands (`y1 < 0.65` with `Leg`/`Knee` joints) AND bulky neck/shoulder scarf (`y0 >= 1.29` collar islands where `body_cov['neck']=214`).
- `024y`: Remove shoulder armor plates (`y0 >= 1.26`), spiky hip peplum flaps, and dangling leg ribbons (`y1 < 0.85`).
- `037y`: Remove giant puffy outer arm balloons (`arm` outer layers; `Mat_Body` covers shoulders & upper arms!). For any bare forearm segment not covered by `Mat_Body`, keep only a slimmed inner glove or compress radius smoothly — NO Michelin-man balloons!
- `050`: Remove giant puffy white outer sleeves (or slim tightly onto the arm axis where `shoulders=0` while `ua=120, fa=116` are bare!).
- `054y`: Remove dangling bell-sleeve outer flares (`Fl/Fr/El/Er` + loose cuff ruffles); if inner forearm has no `Mat_Body`, radially slim forearm sleeve tightly around the arm bone axis instead of leaving hanging bells!
- `027y`: Remove bulky silver shoulder cowl/capelet (`y0 >= 1.25`) + puffy outer black sleeves!
- `039y`: Remove bulky shoulder hood/collar (`y0 >= 1.26`) + puffy outer purple sleeves (`body_arms=248/158/80` bare underneath!).
- `091y`: Remove giant puffy off-shoulder white pillow/sleeves (`body_arms=294/170/116` bare underneath!).
- `093y`: Remove giant feathered bird-wing left shoulder pauldron (`body_arms=206/85/65`).
- `097y` & `097`: Remove bulky jeweled hip belt + green/gold medallions (`097y`) and asymmetrical side hip flap (`097`).
- `098`: Remove bulky shoulder collar + chunky beige leather hip-belt blocks.
- `114` & `114y`: Remove furry neck collar (`114`) + `R_ShoulderArmor` & neck collar (`114y`).
- `145`: Remove bulky beige neck scarf/hood (`y0 >= 1.28`, `body_cov['neck']=112`, `body_arms=174/174/120`).
- `049y`: Remove the two boxy square black hip pouches (`|x| > 0.15`, `y ∈ [0.80, 1.00]`).
- `041`: Remove spiky white shoulder fins sticking up behind neck (`y1 > 1.32`).
- `022e / 022x / 022y`: Remove protruding shoulder cape plates (`R_CapeBack0`) and hip-skirt flaps (`SkirtC0`/`SkirtF0`); keep inner prosthetic right arm intact where `Mat_Body` has no right forearm.
- `010`, `036`, `044`: Remove detached hip-flounce / protruding waist-belt rings.

### A3. Ultra-Sheer Glossy Hosiery Upgrade (`hosiery.py` & `stockings.py`)
- Recalibrate `sheer_white_20d` & `sheer_white_25d` down to genuinely translucent **glossy 12D–16D sheer ivory/pearl** (`opacity 0.24–0.32`, warm LightSkin center glow + crisp lace stay-up band at cuff) so zero models look like chalky opaque leggings!
- Add a **`lace_top` / `garter_cuff`** finish detail at the stocking top (`[top - 0.045, top]`: fine scalloped/darkened lace stay-up band + subtle sheen) across thigh-high stockings!
- Keep `stockings.FULL` at 26 (or add only if a model truly lacks calves and `max_existing_acc_slots + 2 <= 4`), keeping `AC_835` (`100`) intact.
- Update `tests/test_geometry_and_hosiery.py` to test the V2 `BODY` / `MICRO_SLIT` counts, hourglass radial clamp monotonicity & positive Jacobian on synthetic multi-density meshes, and all new stripping rules (including `163` shin greaves, `145` scarf, `049y` pouches, `097y` hip belt, `037y`/`050`/`054y`/`091y`/`039y` puffy sleeves/hoods, `114/114y` collars/pauldrons).

---

## 4. Track B (`@dot4`) Detailed Requirements — Ultra-Seductive Boudoir Couture Shader (`couture_materials.py`)

### B1. New High-Impact Shader Primitives in `couture_materials.py`
Keep `shade_adult(code, xyz, rgb, skin_rgb=None) -> uint8 (N,3)` and `shade_brief(code, xyz, rgb) -> uint8 (N,3)` strictly deterministic, bind-space pure NumPy, uint8, zero NaN, zero high-frequency noise (no random/dither/checkerboard), and exact `LIGHTSKIN_RGB[code]` skin matching (error ≤ 6/255 in open skin zones).

Add these **5 couture/boudoir shader primitives**:
1. **`patent_wet` fabric**: Deep Fresnel darkening (`dark = 0.82 - 0.24 * rim`) + razor-sharp wet-look dual specular ridges (`0.56 * bell(..., 0.007)` + `0.30 * bell(..., 0.0045)`) so black, crimson, cobalt, wine, and violet bodysuits gleam like high-fashion wet latex!
2. **Translucent Sheer Mesh / Chiffon (`sheer: float` in `(0.0, 1.0]`, default `1.0` = opaque)**:
   - When `sheer < 1.0` (e.g., `0.30–0.48`), the sheer bodice region blends darkened, Fresnel-rimmed translucent fabric (`alpha = sheer + (1 - sheer) * 0.42 * rim`) smoothly over `_skin(s, skin, d)` — visibly revealing LightSkin warmth, clavicle, sternum, midriff, and curves through a dark/rose/ivory-noir translucent veil!
   - **Layered opaque lingerie underneath**: Even on a `sheer < 1.0` look, the **sculpted micro-cups / balconette bra, straps, waist/chest harness, and high-cut brief** render in **100% opaque high-gloss satin/latex/velvet** (`alpha = 1.0`) with crisp 2 mm piping — creating unmistakable luxury sheer-over-lingerie depth!
3. **Six Bold Upper-Body Boudoir Silhouettes** (replacing conservative `off-shoulder`, `lapel`, `slip`, and tiny 3 cm `window`):
   - `'micro_bra'`: Sculpted triangle / balconette micro-cups (`y ∈ [1.14, 1.24]`, low cleavage center dip) + thin 7 mm halter/spaghetti straps + **completely bare upper chest, collarbone, ribs, midriff, navel (`y ∈ [0.95, 1.13]`)**, and **deep open back (`y_back = 0.90–0.93`)** with a single thin 10 mm horizontal back clasp strap at `y = 1.17`!
   - `'underboob'`: Ultra-short cropped halter/bustier (`y ∈ [1.18, 1.29]`) with curved **underboob arch exposing the lower bust curve (`y ∈ [1.12, 1.185]`)**, completely bare midriff & ribs down to the low-rise brief, and deep open back!
   - `'deep_sling'`: Ultra-deep V-plunge running all the way down to the navel (`y = 1.03–1.05`) with narrow framing straps (`width 32–42 mm`) revealing bold cleavage + side-boob + bare open back down to `y = 0.91`!
   - `'keyhole_open'`: Dramatic wide teardrop/diamond chest-to-navel cutout (`y ∈ [1.06, 1.27]`, half-width `0.055–0.068 m` — **3x larger & far more daring than V1's tiny sticker!**) + bare side-waist cutouts + deep open back!
   - `'harness_corset'`: Wet-latex or satin demi-cup / underbust corset (`y ∈ [0.95, 1.19]`) with **crisp 10 mm cross-chest & collar harness straps** framing bare cleavage + open spine back (`y_back = 0.91`)!
   - `'sheer_bodysuit'`: Full translucent sheer mesh/chiffon upper (`sheer = 0.32–0.44`) over **opaque micro-bra cups + opaque center-waist/garter lines + deep bare-back keyhole**, turning any one-piece torso mesh into a jaw-dropping see-through boudoir bodysuit!
   - Keep upgraded deep `'plunge'` (`depth = 1.07`) and `'halter'` (`depth = 1.06`) with deeper bare backs (`y_back <= 0.94`) and mandatory bare midriff (`'crop'`) or deep side-rib cutouts (`'side'`).
4. **Sculpted Cheeky & T-Back (`thong`) Lower-Body / Back-View Silhouettes (`back_cut: 'thong' | 'cheeky' | 'high_v'`)**:
   - **Front:** Ultra-high-cut V-brief rising sharply at the outer hips (`y_hip = 0.945–0.960`, front center `y_crotch = 0.795–0.815`) with **thin 11–14 mm side hip-straps** exposing bare hip-bones and upper thighs!
   - **Back (`back_cut='thong'`):** Sculpted T-back / thong cut — outer glutes open high up to `y = 0.950–0.965`, tapering smoothly to a sleek `24–32 mm` center spine triangle (`|x| < 0.018–0.024`) with a crisp thin `11 mm` waist-band!
   - **Back (`back_cut='cheeky'`):** Brazilian cheeky high-cut V rising to `y = 0.945` on the outer glutes and curving smoothly across the center (`|x| < 0.055`), clearly showing lower glute curves from the 3rd-person gameplay camera!
   - **Back (`back_cut='high_v'`):** Classic high-cut bunny/leotard arch (`y_hip = 0.950`, center `y = 0.805`).
5. **Crisp Garter Straps (`garters: bool`)**:
   - When `garters=True`, render razor-sharp `8 mm` vertical satin/latex garter straps (front pair at `|x| ≈ 0.068`, back pair at `|x| ≈ 0.062`) descending cleanly from the brief waistband (`y = 0.92`) down to the lower hem/leg opening (`y = 0.77`), visually linking the lingerie brief to the thigh-high stockings!

### B2. Mandatory 59-Adult Palette & Look Redesign (ZERO Dead White/Beige/Nurse-Blue!)
Every single one of the **59 adult models** MUST be vivid, high-contrast, daring, and distinct — **NO opaque white/cream/silver/baby-blue bodices** and **NO conservative opaque fallback overrides**!

| Codes (59 Adults) | V2 Style & Palette Direction |
|---|---|
| `010` 欧若拉 | **Sheer pearl-smoke mesh (`sheer=0.34`)** over **crimson-rose satin `micro_bra` + gold trim + crimson `thong` brief + `garters`** (replaces white diaper!) |
| `021 021x` 欧露赫露 | **Deep amethyst-noir `sheer_bodysuit` (`sheer=0.36`)** + opaque obsidian-violet `patent_wet` micro-cups + razor-high left-slit micro-mini (`hem=0.81`) revealing plum `cheeky` brief & `garters` |
| `022 022e 022x 022y` 赛奥多拉 | **Jet-black `patent_wet` + antique gold `harness_corset`**, deep navel plunge + bare ribs/back + crimson-lined `thong` brief + `garters` |
| `023 023q 023y` 蕾达 | **Blood-crimson silk + gold-chain `micro_bra`**, completely bare midriff + ultra-low crimson `thong` bikini + `garters` |
| `024 024y` 爱娜特莉亚 | **Sheer gilded-smoke veil (`sheer=0.34`)** + **jet-black `patent_wet` `harness_corset` micro-cups & gold straps**, bare midriff + obsidian `thong` brief + `garters` (replaces white sack!) |
| `025y` 媞雅拉 | **Royal-cobalt `patent_wet` `micro_bra`** + sheer sapphire-smoke accents + bare waist/back + cobalt `cheeky` high-cut brief + `garters` (replaces blue donut!) |
| `027 027y` 乌尔坦德 | **Obsidian `patent_wet` `keyhole_open`** (huge chest-to-navel cutout) + bare side-waists + crimson-trimmed `thong` brief + `garters` |
| `031 031y` 丹提 | **Midnight-orchid `sheer_bodysuit` (`sheer=0.36`)** + opaque violet-satin `underboob` bustier + lavender-gold trim + `cheeky` brief + `garters` |
| `033 033y` 艾丝梅拉尔达 | **Oxblood `patent_wet` `harness_corset`** + cross-chest straps over bare cleavage + bare midriff + oxblood `thong` brief + `garters` (replaces maroon barrel!) |
| `034 034y` 乌修拉 | **Seductive OL/Secretary fetish**: **sheer black silk (`sheer=0.38`)** over opaque **crimson-black `micro_bra`** + bare waist cutout + razor-tight black `patent_wet` micro-mini (`hem=0.81`, high slit) revealing crimson `thong` & `garters` |
| `036 036y` 露露蒂雅 | **Plum-noir satin `underboob`** micro-halter + rose-gold tie + bare belly/back + low-rise plum `thong` brief + `garters` |
| `037 037y` 绯亚娜 | **Translucent violet-noir `sheer_bodysuit` (`sheer=0.35`)** + opaque deep-plum satin `micro_bra` + bare open back + plum `thong` brief + `garters` (replaces silver barrel!) |
| `039y` 罗蕾塔 | **Royal-violet `patent_wet` `deep_sling`** (navel plunge) + bare side-boob & back + orchid-piped `thong` brief + `garters` |
| `041` 妮涅 | **Obsidian-violet velvet + crimson `keyhole_open`** (wide chest-to-navel cutout) + bare ribs + crimson `cheeky` brief + `garters` |
| `044 044y` 莉莉安 | **Deep emerald silk + black `patent_wet` `micro_bra`**, completely bare torso & back + ultra-low black-latex `thong` bikini |
| `048y` 穆 | **Dark forest-emerald velvet + gold `underboob`** micro-halter + bare midriff & open spine + emerald-black `cheeky` brief + `garters` |
| `049 049y` 米迦埃拉 | **Jet-black `patent_wet` + blood-red trim `deep_sling`** + bare hips/back + ultra-high-cut `thong` brief + `garters` |
| `050 050y` 奥琳琵娅 | **Glossy royal-sapphire `patent_wet` bunny `harness_corset`** + silver-blue trim + deep bare back + ultra-high-cut `thong` brief + `garters` |
| `052 052y` 沙兰 | **Wet-look midnight-sapphire `patent_wet` + sheer ice-blue mesh (`sheer=0.36`) `micro_bra`** + bare midriff & open back + sapphire `cheeky` bikini + `garters` (replaces baby-blue nurse uniform!) |
| `054 054y` 哈尔温 | **Wine-crimson velvet + rose-gold `deep_sling`** + bare waist/hips + crimson `thong` bikini + `garters` |
| `090 090y` 诺克裘拉 | **Deep imperial-purple satin + gold `micro_bra`** + completely bare abs/back + ultra-low purple `thong` brief + `garters` |
| `091 091y` 索菲亚 | **Ruby-rose satin + sheer blush-noir lace (`sheer=0.36`) `micro_bra`** + ruby waist harness + bare midriff & open back + crimson `thong` brief + `garters` (replaces white barrel!) |
| `092 092y` 卡塔妮雅 | **Midnight-navy `patent_wet` + silver `underboob`** demi-corset + bare abs/back + navy `thong` brief + `garters` |
| `093 093y` 努蒂奴 | **Hot magenta-wine silk `deep_sling`** + bare side-waists + bias-cut micro-mini (`hem=0.81`) exposing crimson `cheeky` brief & `garters` |
| `097 097y` 易尼奥尼 | **Obsidian-crimson silk `harness_corset`** + asymmetric straps + bare midriff/back + crimson `thong` brief + `garters` |
| `098` 嘉丝敏 | **Exotic crimson-gold silk `micro_bra`** (kills beige armor!) + bare abs/back + gold-trimmed crimson `thong` bikini + `garters` |
| `099 099y` 亚历珊德拉 | **Obsidian-silver `patent_wet` `deep_sling`** (navel plunge) + silver piping + bare side-boob & open back + obsidian `thong` brief + `garters` (replaces silver diaper!) |
| `100` 克雷欧布洛斯 | **Jet-black velvet + gold-chain `keyhole_open`** + sheer black waist mesh (`sheer=0.35`) + crimson-lined `thong` brief + `garters` |
| `107 107q` 红花 | **Glossy crimson-lacquer `patent_wet` + sheer black-mesh (`sheer=0.36`) cheongsam `keyhole_open`** (huge chest-to-navel diamond cutout + bare side ribs) + razor-high double hip slits (`hem=0.80`) revealing obsidian-gold `thong` brief & `garters` |
| `113` 亚丝望 | **Emerald-gold silk + sheer emerald-noir tulle (`sheer=0.36`) `deep_sling`** + bare waist/back + emerald-gold `cheeky` brief + `garters` |
| `114 114y` 塔霍尼亚 | **Obsidian `patent_wet` + dusty-rose trim `harness_corset`** + bare lower hips/back + ultra-high-cut `thong` brief + `garters` |
| `145` 特洛伊亚 | **Midnight-violet `sheer_bodysuit` (`sheer=0.36`)** + opaque dark-plum satin `deep_sling` + micro-slit (`hem=0.80`) revealing plum `thong` brief & `garters` |
| `163` 安娜 | **Glossy ruby-red `patent_wet` + sheer black mesh (`sheer=0.36`) `underboob`** micro-corset + bare waist/open back + micro-slit (`hem=0.80`) revealing black-lace `thong` brief & `garters` |

### B3. Verification & Visual Proof Required from Both Tracks
- **Track A (`@dot2`)**:
  - Run `python3 tools/verify_mod.py a` AND `python3 tests/test_geometry_and_hosiery.py`.
  - Render updated `hosiery-swatches-v2.png` + `silhouette-profiles-v2.png` (showing the new hourglass radial clamp profile vs V1!) and attach with `track-a-v2.patch` (based on the new V2 commit SHA).
- **Track B (`@dot4`)**:
  - Run `python3 tools/verify_mod.py b` AND `python3 tests/test_couture_materials.py` (updating tests to assert: ALL 59 adult models have vivid high-contrast palettes with zero flat white/beige/ice-blue opaque blocks, sheer mesh translucency math works cleanly, all 6 upper silhouettes & `thong`/`cheeky` back cuts & `garters` render cleanly with zero NaN and exact `LIGHTSKIN_RGB` open-skin fidelity).
  - Render updated `materials-sheet-a-v2.png` + `materials-sheet-b-v2.png` (front + back cylindrical views for ALL 59 adult models + 3 youth models!) and attach with `track-b-v2.patch` (based on the new V2 commit SHA).

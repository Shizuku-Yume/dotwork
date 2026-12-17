# Z_FemaleGlamour 59-Adult + 3-Youth Costume Overhaul Plan

> Historical catalog only. Use [the current workflow](../README.md) for active IDs, assignments and review rules.

## 1. Roster & Scope (62 Personal Models across 33 Female Characters)

Verified against `GameData/Profile.bin` birth years:
- **Early-chapter youth models (3 ONLY — keep classic age-appropriate daywear)**:
  - `025` (Tiara / 媞雅拉, Part 1, age 16)
  - `039` (Loretta / 罗蕾塔, Part 1, age 14)
  - `048` (Mu / 穆, Part 1, age 15)
- **Adult personal models (59 — full haute-glamour overhaul)**:
  All remaining 59 personal `CD_*` models across all 33 characters, including:
  - Time-skip adult versions `025y`, `039y`, `048y`
  - Ancient / ageless characters (`041` Niney 472yo, `107/107q` Kouka 926yo, `010` Aurora, `021/021x` Orhel, `024/024y` Anatolia, `100` Cleobulus, `145` Troja, `163` Anna)
  - Confirmed 18+ Part 1 models (`033`, `036`, `044`, `054`, etc.)

Full numeric geometry, `Mat_Body` bare-skin zones, `Mat_Dress` connected islands, bone lists, and exact LightSkin RGB values for all 62 models are pre-extracted in:
- `data/model_geometry_audit.json`
- `data/model_summary.txt`

---

## 2. Four Mandatory Aesthetic & Engineering Rules (Violations Rejected)

1. **Zero Clutter / Zero Procedural Fishnet Noise**:
   - Completely retire `nocturne.py`, `formalwear.py`, `evening.DRESSES`, and `evening.WAISTS`.
   - NEVER draw busy procedural fishnet grids, messy crisscross bodice lacing, or thick muddy borders onto `Mat_Dress` or stockings.
   - Use clean, anime-consistent cel-friendly material blocks: smooth silk/satin speculars, deep plush velvet fold shading, sleek patent/latex rim highlights (for bodysuit/leotard archetypes), crisp narrow piping (1–3mm), and delicate narrow lace ONLY at hem/brief/cuff edges.

2. **Real Exposed Skin First, Seamless LightSkin Cutouts Second**:
   - Strip bulky capes, shoulder armor, oversized/puffy sleeves, high collars, and detached `PartsA`/`PartsB` panels wherever `Mat_Body` underneath has bare arms/shoulders/chest/back/waist (see `data/model_geometry_audit.json`).
   - Where `Mat_Dress` must remain over a neckline plunge, keyhole chest cutout, bare back, or waist side-cutout, blend smoothly to the model's exact `couture_materials.LIGHTSKIN_RGB[code]` with subtle anatomical shadow + soft cloth-edge ambient occlusion so transitions look natural rather than painted-on.
   - Never use `Mat_Body` dark/stock colors: always match `LIGHTSKIN_RGB[code]`.

3. **Zero Stiff Flared Umbrella Skirts — Only Three Lower-Body Silhouettes**:
   - **Type 1 — Skirtless High-Cut Bodysuit / Leotard / High-Cut Brief (`18 models`)**:
     Remove outer skirt panels cleanly; sculpt or graft high-cut V-hip brief/leotard panels hugging the pelvis tightly without gaps or floating seams. Keep light flowing front/back ribbon panels ONLY on `010`, `023`, `023q`, `023y`.
   - **Type 2 — Fitted Hip-Hugging Bodycon Micro-Skirt (`33 models`)**:
     Pull skirt `(x, z)` radius smoothly INWARD toward the anatomical hip/pelvic ellipse as `y` rises (fixing the stiff wide saucer flare caused by pure vertical compression!). Hem in `0.78–0.85m`, with clean high-cut satin/velvet brief underneath (ZERO safety shorts).
   - **Type 3 — High-Slit Cheongsam / Fitted Evening Gown (`8 models`)**:
     Contract waist/hip radially to a close body-hugging line; preserve/sculpt clean hip-high side or double-side slits exposing the upper thigh/stocking line and high-cut brief without triangle flips.

4. **Clean Cylindrical-Fresnel Sheer Hosiery + Fixed Blacklist**:
   - **Blacklist (strictly forbidden everywhere)**: NO open-toe footwear, NO iron/metal rings or ankle/thigh rings, NO safety shorts, NO heavy armor/battle-suit styling.
   - **6 Missing Legless Models Promoted to `stockings.FULL`**:
     - Promote existing calf-height slots `809` (`034`), `801` (`041`), `808` (`107 107q`) to `FULL` (`top = 0.955`)
     - Add new slot `833` for `021 021x` (`FULL`, `top = 0.955`) — verified `max_existing_acc = 1` (4-slot safe).
   - **Cylindrical-Fresnel Sheer Hosiery Finish** (both `stockings.py` for `AC_8xx` structural stockings AND `hosiery.py` for `Mat_Body` native masks):
     - Smooth cylindrical optical falloff: center front/back facing camera lets LightSkin tone glow through cleanly; grazing outer edges darken naturally into sheer denier depth; subtle glossy highlight strip along the shin/front thigh; soft micro-pinch shadow right above thigh-high cuff (for thigh-high styles); optional clean narrow lace/velvet cuff or minimalist single garter strap where specified.
     - Supported denier/finishes: `sheer_black_15d` (glossy), `sheer_black_20d`, `backseam_black_20d` (clean crisp back seam line only), `sheer_white_20d` / `sheer_white_25d` / `milk_white_30d` (pearl/ivory sheer white), `sheer_plum_15d` / `sheer_charcoal_15d`, `sheer_caramel_15d`.

---

## 3. Shared Interface Contract (DO NOT BREAK)

`Z_FemaleGlamour/couture_materials.py` defines the exact boundary between Track A (geometry + hosiery) and Track B (garment shaders + youth daywear):

```python
ADULT_CODES: frozenset[str]  # exact 59 adult model codes
YOUTH_CODES: frozenset[str]  # exact {'025', '039', '048'}
LIGHTSKIN_RGB: dict[str, tuple[int, int, int]]  # exact LightSkin RGB for all 62 models

def shade_adult(
    code: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    skin_rgb: tuple[int, int, int] | None = None,
) -> np.ndarray: ...

def shade_brief(
    code: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> np.ndarray: ...
```

- `xyz`: float32 array `(N, 3)` in bind-space metres (`x` left/right, `y` height ~0.0–1.7, `z` front > 0 / back < 0).
- `rgb`: uint8 array `(N, 3)` original baked `Mat_Dress` albedo (preserving subtle fold luminance).
- Return: uint8 array `(N, 3)` of same shape `(N, 3)`.
- `wardrobe.py` calls `couture_materials.shade_adult(code, xyz, colors, skin_rgb)` for all `code in couture_materials.ADULT_CODES`, and `daywear.shade(code, xyz, colors)` ONLY for `code in couture_materials.YOUTH_CODES`.
- For `short_cuts` / `full_length` grafted brief panels (`CD_031y` donor brief), `wardrobe.py` / `short_cuts.py` calls `couture_materials.shade_brief(code, xyz, colors)`.

---

## 4. Complete 62-Model Design Table

### Group 1 — High-Cut Bodysuit / Leotard / High-Cut Brief (Type 1: Skirtless)
| Models | Character | Silhouette & Upper | Lower & Brief | Palette (Primary / Accent / Brief) | Hosiery (Style / Type / Top) |
|---|---|---|---|---|---|
| `050`, `050y` | 奥琳琵娅 | Strip huge white puff sleeves & shawl; sweetheart strapless glossy royal-blue patent bodysuit, bare shoulders/back | Skirtless ultra-high-cut V-hip leotard | `#182b68` patent / `#c8d6f5` trim / `#142254` | `sheer_black_15d` pantyhose (FULL `0.955`) |
| `049`, `049y` | 米迦艾拉 | Strip heavy sleeves & shoulder trim; glossy black-crimson deep-V halter corset bodysuit, bare arms/shoulders/deep back | Skirtless high-cut black patent brief + slim waist trim | `#19141b` patent / `#8e1b2d` trim / `#171219` | `sheer_black_20d` thigh-high w/ crimson velvet narrow cuff (FULL `0.955` painted thigh-high @ `0.73`) |
| `054`, `054y` | 哈尔温 | Strip lantern sleeves & tassels; deep-V halter wine-velvet bodysuit with large side-waist cutouts | Skirtless high-cut wine-velvet brief, narrow back contour | `#5a162b` velvet / `#e2a87a` gold / `#4a1023` | `sheer_plum_15d` glossy pantyhose |
| `090`, `090y` | 诺克裘拉 | Strip all shoulder armor & cape; minimalist deep-V halter dark-purple satin bra top, bare waist & full back | Skirtless slim-strap high-cut dark-purple satin brief | `#351b45` satin / `#d9a66b` gold / `#2e153d` | `sheer_black_20d` thigh-high (`0.72`) |
| `114`, `114y` | 塔霍尼雅 | Strip outer robe & thick arm guards; razor-cut halter jet-black velvet/latex bodysuit, deep-V back to lower spine | Skirtless ultra-high-cut leotard | `#1c1820` velvet-gloss / `#b86b82` rose / `#17131a` | `sheer_charcoal_15d` glossy pantyhose |
| `092`, `092y` | 卡塔妮雅 | Strip giant white arm guards & shoulder plates; strapless sweetheart deep-navy velvet bodysuit, full bare arms & shoulders | Skirtless ultra-high-cut velvet leotard + single ultra-slim garter line | `#1b2652` velvet / `#b8c6ef` silver / `#162047` | `sheer_black_20d` thigh-high (`0.72`, narrow lace cuff) |
| `039y` | 罗蕾塔(成年) | Strip oversized purple puff sleeves & hood; deep-V slim-strap dark-violet velvet bustier, bare shoulders & arms | Skirtless high-cut violet satin brief | `#3b1d52` velvet / `#d9b8f0` lilac / `#301544` | `sheer_plum_15d` thigh-high (`0.73`, single slim garter) |
| `010` | 欧若拉 | Strip heavy shoulder ornaments & wide sleeves; pearl-white gold-piped deep-V strapless bodice, bare back & side waist | Remove stiff umbrella skirt! High-cut pearl-white gold-trimmed leotard brief + narrow front/back soft ribbon panels | `#f2eee9` silk / `#d8b66c` gold / `#f5f1ec` | `sheer_white_25d` pearl thigh-high (FULL `0.955` painted thigh-high @ `0.73`, narrow lace cuff + subtle pinch) |
| `023`, `023q`, `023y` | 蕾达 | Strip excess cape drapes; wine-red gold-piped deep-V strapless dancer bra top, full bare midriff & back | Strip cluttered hangings; ultra-short sheer bias front drape over wine-red high-cut satin brief | `#6b1628` silk / `#e2b669` gold / `#5c1021` | `sheer_black_20d` thigh-high w/ wine narrow lace cuff (`0.73`) |

### Group 2 — Fitted Hip-Hugging Bodycon Micro-Skirt (Type 2)
| Models | Character | Upper Cut & Removal | Lower (Hip-Hugging Micro-Skirt + Brief) | Palette (Primary / Accent / Brief) | Hosiery |
|---|---|---|---|---|---|
| `022y` | 赛奥朵拉(5y) | Strip heavy cape/pauldrons; black-gold velvet deep-V strapless, bare back | Tight hip-hugging micro-skirt (`hem 0.80`) + crimson satin brief | `#1f1924` velvet / `#dfb866` gold / `#6c1627` | `sheer_black_15d` glossy pantyhose |
| `034`, `034y` | 乌修拉 | Strip heavy coat & high collar; sleek jet-black fitted deep-V OL micro-blouse | Ultra-tight black OL pencil micro-skirt (`hem 0.80`) + wine lace-edge brief | `#1d1c22` sleek / `#a6233a` wine / `#6d1527` | `sheer_black_15d` glossy pantyhose (`034` promoted to FULL `809`) |
| `031`, `031y` | 丹提 | Strip large robe sleeves & cloak; sleek dark-plum mock-neck with large heart chest keyhole + full bare back | Ultra-fitted knit micro-skirt (`hem 0.79`) + deep-violet velvet brief | `#2d2038` knit / `#c7a2d9` lilac / `#2a1638` | `backseam_black_20d` pantyhose (clean crisp back seam) |
| `021`, `021x` | 欧露赫露 | Strip thick priestess robe & heavy sleeves; black-violet velvet deep-V halter backless top | Fitted high-slit micro-skirt (`hem 0.81`) + dark-violet brief | `#231a2f` velvet / `#b698df` silver-lilac / `#2b1840` | `sheer_charcoal_15d` pantyhose (NEW FULL `833`) |
| `100` | 克雷欧布洛斯 | Strip thick cloak & wide sleeves; black-gold velvet sweetheart strapless corset top, bare arms/shoulders | Fitted black velvet micro-skirt (`hem 0.81`) + wine brief | `#201826` velvet / `#deb667` gold / `#6b1829` | `sheer_black_20d` thigh-high (`0.72`, narrow lace + single slim garter) |
| `097`, `097y` | 易尼奥尼 | Strip quiver armor & cape; asymmetric one-shoulder deep-V black-crimson silk top, bare half-shoulder & side waist | Fitted side-slit micro-skirt (`hem 0.82`) + crimson satin brief | `#211722` silk / `#9e1e32` crimson / `#731426` | `sheer_black_15d` glossy pantyhose |
| `098` | 嘉丝敏 | Strip all large pauldrons & heavy arm guards; dark-red satin deep-V cropped camisole, bare collarbone/midriff/back | Fitted hip-hugging high-slit leather micro-skirt (`hem 0.81`) + wine brief | `#681a24` satin / `#dca96e` gold / `#59121e` | `sheer_black_20d` pantyhose (FULL) |
| `093`, `093y` | 努蒂奴 | Strip thick cloak & arm armor; wine-red silk spaghetti-strap deep-V camisole, bare back & side waist | Ultra-short fitted asymmetric bias micro-skirt (`hem 0.82`) + dark-red satin brief | `#64172b` silk / `#e09aa8` rose / `#521022` | `sheer_black_20d` glossy thigh-high (`0.72`; `093y` FULL) |
| `048y` | 穆(成年) | Strip heavy sleeves & shoulder armor; deep-emerald velvet strapless cropped camisole, bare midriff & shoulders | Fitted micro-skirt (`hem 0.82`) + sleek black brief | `#173c32` velvet / `#d8ba76` gold / `#1a181e` | `sheer_black_20d` thigh-high (FULL painted thigh-high @ `0.72` + subtle pinch) |
| `033`, `033y` | 艾丝梅拉尔达 | Strip all heavy armor & pauldrons; deep-V off-shoulder fitted wine-espresso top accentuating curves | Fitted hip-hugging micro-skirt (`hem 0.82`) + deep-wine satin brief | `#4a1c26` satin / `#dba772` bronze / `#541422` | `sheer_caramel_15d` dark-caramel thigh-high (`0.72`; `033y` FULL) |
| `027`, `027y` | 乌尔坦德 | Strip thick cloak & heavy sleeves; pure-contrast nun bodice — keep slim white collar with large heart chest window + full bare back | Fitted black-white micro-skirt (`hem 0.82`) + pure white lace-trim brief | `#221d2b` + `#f2eff5` / `#d4c3e8` / `#f4f1f8` | `sheer_white_25d` pearl thigh-high (`0.72`) |
| `091`, `091y` | 索绯雅 | Strip wide shawl & hood; cream-white & crimson off-shoulder low-cut fitted bodice | Remove stiff puffed skirt; ultra-fitted bodycon micro-skirt (`hem 0.81`) + blush-white satin brief | `#f3ebe8` + `#8f2234` / `#e8b8c0` / `#f6e4e7` | `milk_white_30d` sheer thigh-high (FULL painted thigh-high @ `0.72`) |
| `037`, `037y` | 绯亚娜 | Strip outer cape & long sleeves; minimalist pearl-white silk spaghetti-strap deep-V slip bodice, bare shoulders/back | Fitted sheer-silk micro-skirt (`hem 0.81`) + pure white satin brief | `#f2eff4` silk / `#d8cbe8` pearl / `#f6f3f8` | `sheer_white_20d` pantyhose |
| `052`, `052y` | 沙兰 | Strip stiff collar & shawl; ice-blue silk spaghetti-strap deep-V backless slip bodice | Remove stiff umbrella flare; fitted ice-blue silk micro-skirt (`hem 0.82`) + ice-blue lace-trim brief | `#b7d4ec` silk / `#eef4fa` silver / `#c8e0f4` | `sheer_white_20d` milk-sheer pantyhose (FULL) |
| `099`, `099y` | 亚历珊德拉 | Strip all shawls & pauldrons; pearl-white silver-trimmed strapless off-shoulder fitted bodice, bare arms & collarbone | Fitted white bodycon micro-skirt (`hem 0.82`) + pure white satin brief | `#eff1f6` silk / `#b8c4dc` silver / `#f4f5fa` | `sheer_white_25d` thigh-high (`0.72`) |
| `036`, `036y` | 露露蒂雅 | Strip thick outer jacket; keep petite ribbon tie with strapless off-shoulder black-wine fitted corset top, bare shoulders/midriff | Fitted hip-hugging micro-skirt (`hem 0.83`) + black lace-edge brief | `#241723` + `#681b31` / `#e2b67c` / `#1c141c` | `sheer_black_20d` thigh-high (`0.72` + subtle pinch) |
| `041` | 妮涅 | Strip thick cloak; black-violet velvet low-cut strapless bodice, bare shoulders/collarbone | Fitted mini bodycon skirt (`hem 0.81`) + deep-wine satin brief | `#261b34` velvet / `#b98cd9` violet / `#5e1628` | `sheer_black_20d` thigh-high (`041` promoted to FULL `801`, painted thigh-high @ `0.72`) |
| `044`, `044y` | 莉利安 | Strip cloak & long sleeves; emerald silk spaghetti-strap deep-V cropped top, bare waist & shoulders | Fitted black glossy-leather micro-skirt (`hem 0.81`) + emerald velvet brief | `#184638` silk / `#1c1a20` skirt / `#143d30` | `sheer_black_15d` glossy pantyhose |
| `163` | 安娜 | Strip heavy armor & cape; vivid crimson white-piped strapless fitted top, bare shoulders & trim waist | Fitted crimson bodycon micro-skirt (`hem 0.81`) + crimson satin brief | `#9e1d2f` satin / `#f2ecee` ivory / `#8a1526` | `sheer_black_20d` thigh-high (`0.72`) |
| `025y` | 媞雅拉(成年) | Strip giant back wing-cape & big sleeves; ice-blue velvet strapless deep-V fitted bodice, bare arms & collarbone | Fitted ice-blue bodycon micro-skirt (`hem 0.81`) + pure white brief | `#4d78b8` velvet / `#e8eef8` silver / `#f3f5fa` | `sheer_white_20d` thigh-high (FULL painted thigh-high @ `0.72`) |

### Group 3 — Fitted High-Slit Cheongsam / Evening Gown (Type 3)
| Models | Character | Upper Cut & Removal | Lower (Fitted Waist/Hip + Hip-High Slit + Brief) | Palette (Primary / Accent / Brief) | Hosiery |
|---|---|---|---|---|---|
| `022`, `022e`, `022x` | 赛奥朵拉 | Strip all heavy armor & cape; black-gold velvet deep-V strapless + full bare back | Form-fitting hip-hugging gown with ultra-high side slit to hip (`hem 0.76` w/ deep side rise) + crimson satin brief | `#1d1722` velvet / `#e2ba64` gold / `#741628` | `sheer_black_15d` glossy pantyhose |
| `113` | 亚丝望 | Strip big green puff sleeves & heavy collar; low-cut emerald gold-trimmed strapless crop bra top, bare waist & back | Fitted low-waist double-high-slit silk drape (slit to hip) + black-gold brief | `#194c3c` silk / `#e5be68` gold / `#1c181d` | `sheer_caramel_15d` glossy thigh-high (FULL painted thigh-high @ `0.73`) |
| `145` | 特洛伊亚 | Strip hood & thick cloak; smooth dark-purple silk deep-V off-shoulder fitted bodice (ZERO fishnet!) | Fitted body-hugging high-slit short evening skirt (`hem 0.78` w/ side slit) + dark-violet satin brief | `#361b4a` silk / `#cdb0e8` silver-lilac / `#2a133c` | `sheer_black_20d` thigh-high (FULL painted thigh-high @ `0.73`) |
| `024`, `024y` | 爱娜特莉亚 | Strip thick outer robe; pure-white gold-trimmed sleeveless cheongsam — slim mandarin collar + chest keyhole window + bare back | Form-fitting double-high-slit cheongsam skirt (slit to hip) + pure-white satin brief | `#f2eee8` silk / `#dfb868` gold / `#f7f3ee` | `sheer_white_25d` pearl thigh-high (`0.73`) |
| `107`, `107q` | 红花 | Strip heavy outer sleeves; vermilion gold-embroidered sleeveless off-shoulder keyhole cheongsam top + bare back | Form-fitting double-high-slit short cheongsam (`hem 0.78` w/ hip slits) + black-gold satin brief | `#a61d24` silk / `#e5be66` gold / `#1d171a` | `sheer_black_20d` glossy thigh-high (`107/107q` promoted to FULL `808`, painted thigh-high @ `0.73`) |

### Group 4 — Early-Chapter Youth Models (3 ONLY — Clean Classic Daywear)
| Model | Character | Style (unchanged age-appropriate daywear) |
|---|---|---|
| `025` | 媞雅拉(前期 16岁) | Crisp ice-blue academy dress + white mid-calf socks + mary-jane shoes |
| `048` | 穆(前期 15岁) | Neat dark-emerald light daily tunic + black over-knee socks + low-heel boots |
| `039` | 罗蕾塔(前期 14岁) | Soft lavender classic lolita dress + white tights + mary-jane shoes |

---

## 5. Parallel Track File Ownership (Zero Conflict)

### Track A (`@dot2`, GPT-6.3 Astra Persistent) — Geometry Tailoring & Sheer Hosiery Engine
- **Allowed files**:
  - `Z_FemaleGlamour/wardrobe.py`
  - `Z_FemaleGlamour/short_cuts.py`
  - `Z_FemaleGlamour/stockings.py`
  - `Z_FemaleGlamour/hosiery.py`
  - `Z_FemaleGlamour/light_outerwear.py`
  - `Z_FemaleGlamour/evening.py` (clear `DRESSES = set()` and `WAISTS = {}` to remove legacy clutter; preserve `COSMETICS`)
  - `Z_FemaleGlamour/make_female_glamour.py` (only `LOOKS` hosiery presets / `wardrobe` & `short_cuts` dispatch hooks if needed)
  - `tests/test_geometry_and_hosiery.py` (new)
- **Forbidden**: Do NOT edit `Z_FemaleGlamour/couture_materials.py`, `Z_FemaleGlamour/daywear.py`, `Z_FemaleGlamour/portraits.py`, `Z_FemaleGlamour/couture_shoes.py`.

### Track B (`@dot4`, GPT-6.3 Astra Persistent) — Clean Material & Cutout Shader Engine
- **Allowed files**:
  - `Z_FemaleGlamour/couture_materials.py`
  - `Z_FemaleGlamour/daywear.py`
  - `tests/test_couture_materials.py` (new)
- **Forbidden**: Do NOT edit `wardrobe.py`, `short_cuts.py`, `stockings.py`, `hosiery.py`, `make_female_glamour.py`, `portraits.py`, `couture_shoes.py`.

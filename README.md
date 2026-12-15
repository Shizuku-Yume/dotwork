# dotwork — Z_FemaleGlamour Collaboration Workspace

Workspace for collaborating with Slack Dots (`#shizuku-dots`) on the 59-adult + 3-early-chapter costume overhaul for `Z_FemaleGlamour`.

## Repository Layout
- `docs/PLAN.md` — Full 62-model specification, aesthetic/engineering invariants, shared interface contract, and Track A / Track B file ownership.
- `Z_FemaleGlamour/` — Python mod generator modules (env-configurable paths: `FEFW_BASE_ROMFS`, `FEFW_LIGHTSKIN_AT`, `FEFW_OUT_ROMFS`, `FEFW_ASTCENC`, `FEFW_PORTRAIT_PYTHON`).
- `LightSkin/make_lightskin.py` — Reference LightSkin tone table.
- `data/model_geometry_audit.json` — Pre-extracted numeric geometry audit for all 62 personal models (bone lists, `Mat_Body` bare-skin zones, `Mat_Dress` connected islands & bounding boxes, LightSkin RGB, accessory slot counts). No copyrighted game binaries are stored in this repository.
- `data/model_summary.txt` — Compact pipe-delimited summary of all 62 models.
- `tools/verify_mod.py` — Standalone verification harness (`python3 tools/verify_mod.py [a|b|all]`).

## Verification
```bash
python3 tools/verify_mod.py a   # Track A checks
python3 tools/verify_mod.py b   # Track B checks
python3 tools/verify_mod.py all # Combined checks
```
Full 62-model BFRES build, 5-LOD mesh/winding/bone verification, multi-angle 3D contact sheet rendering, and live `fefw.exe` launch testing run on the local host after integrating patches.

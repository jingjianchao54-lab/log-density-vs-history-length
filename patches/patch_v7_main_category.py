#!/usr/bin/env python3
"""Make the main category configurable (data.main_category in the config).

Default stays "All_Beauty", so every existing All Beauty config behaves exactly as before.
Only src/q2_common.py:prepare_all_beauty is touched: the category name and record cap are
read from the config, and the category is stored in the prepared state.
Usage (project root):  python patch_v7_main_category.py   (backs up src/q2_common.py first)
"""
import shutil
from pathlib import Path

p = Path("src/q2_common.py")
s = p.read_text(encoding="utf-8")
old1 = '''    cap = int(data_cfg.get("max_records_all_beauty", data_cfg["max_records_per_category"]))
    raw, source_flow = core.read_amazon_category("All_Beauty", max_records=cap)'''
new1 = '''    category = str(data_cfg.get("main_category", "All_Beauty"))
    cap = int(data_cfg.get("max_records_main",
                           data_cfg.get("max_records_all_beauty", data_cfg["max_records_per_category"])))
    raw, source_flow = core.read_amazon_category(category, max_records=cap)'''
old2 = '''    state = {
        "raw": raw,'''
new2 = '''    state = {
        "category": category,
        "raw": raw,'''
if s.count(new1) == 1:
    print("already patched", p); raise SystemExit(0)
assert s.count(old1) == 1 and s.count(old2) == 1, "q2_common.py does not match the expected v6 text; stop and tell Claude"
shutil.copy(p, p.with_suffix(".py.bak_v6"))
p.write_text(s.replace(old1, new1).replace(old2, new2), encoding="utf-8")
print("patched", p)

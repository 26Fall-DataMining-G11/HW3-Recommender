"""Render slides/assets.html into PNGs: assets/ (with captions, for the plan) and deck_assets/ (slide widths)."""
from pathlib import Path
from playwright.sync_api import sync_playwright
D = Path(__file__).parent
W = {'T01_task_card': 1100, 'T02_cleaning_why': 820, 'T03_related_how_we_use': 1500, 'T04_gap_matrix': 1250, 'T05_features_why': 1150,
     'T06_metrics': 950, 'T07_main_results': 760, 'T08_val_vs_test': 620, 'T09_reasons_R1R3': 1500, 'T10_cases': 1500, 'T11_cost': 760,
     'T12_challenges': 1500, 'T13_answer_rq': 1200, 'T14_audit_numbers': 760, 'D01_review_batching': 1500, 'D02_big_numbers': 820,
     'D03_kg_triples': 820, 'D04_kg_graph': 820, 'D05_pipeline': 1500, 'D06_split_timeline': 1500, 'D07_leakage_card': 700,
     'D08_phone_mock': 430, 'D09_grouplift_bug': 760}
html = (D / "assets.html").read_text()
css = '.asset h3{display:none}.asset{margin:6px;padding:10px 12px}' + ''.join(f'#{k}{{width:{v}px !important}}' for k, v in W.items())
css += '#D08_phone_mock div{font-size:1.2em}'
deck = html.replace('</style>', css + '</style>').replace('<svg width="1430"', '<svg style="width:100%;height:auto" width="1430"') \
           .replace('<svg width="760"', '<svg style="width:100%;height:auto" width="760"').replace('width:400px;border:12px', 'width:390px;border:10px')
tmp = D / "_deck_assets.html"; tmp.write_text(deck)
with sync_playwright() as p:
    b = p.chromium.launch()
    for src, out, scale in [(D / "assets.html", D / "assets", 2), (tmp, D / "deck_assets", 2.5)]:
        out.mkdir(exist_ok=True); pg = b.new_page(device_scale_factor=scale, viewport={'width': 1700, 'height': 1000})
        pg.goto(src.as_uri())
        for el in pg.query_selector_all('.asset'): el.screenshot(path=str(out / f"{el.get_attribute('id')}.png"))
    b.close()
tmp.unlink()

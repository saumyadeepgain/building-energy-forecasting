"""Render static study-level aggregates from the checked-in meter summary only."""
import csv
from pathlib import Path

root = Path(__file__).parent
rows = list(csv.DictReader((root / "meter_summary.csv").open(encoding="utf-8")))
n = sum(int(r["hours"]) for r in rows)
labels = [("Previous hour", "last_hour"), ("Yesterday", "last_day"), ("Previous week", "last_week"), ("Gradient boosting", "boost")]
errors = {k: sum(int(r["hours"]) * float(r[k]) for r in rows) / n for _, k in labels}
peak, true, alert = (sum(int(r[k]) for r in rows) for k in ("actual_peaks","true_alerts","alerts"))
wins = sum(min(errors, key=lambda k: float(r[k])) == "boost" for r in rows)
bars = "".join(f'<div class="bar"><span>{name}</span><meter min="0" max="{max(errors.values()):.4f}" value="{errors[k]:.4f}" aria-label="{name} mean absolute error {errors[k]:.4f}"></meter><strong>{errors[k]:.4f}</strong></div>' for name,k in labels)
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Meterdesk · historical benchmark summary</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f6f7;color:#132c32;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:960px;margin:auto;padding:clamp(20px,5vw,52px)}} h1{{font-size:clamp(1.85rem,5vw,3rem);line-height:1.1;margin:.4em 0}} h2{{font-size:1.35rem}} .label{{color:#155765;text-transform:uppercase;letter-spacing:.08em;font-weight:bold;font-size:.85rem}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:12px}} article,section{{background:white;border:1px solid #c5d5d8;border-radius:12px;padding:20px}} article b{{display:block;font-size:1.8rem}} section{{margin-top:20px}} .bar{{display:grid;grid-template-columns:minmax(105px,1fr) minmax(55px,2fr) auto;gap:10px;align-items:center;margin:12px 0}} meter{{width:100%;height:22px;accent-color:#147a80}} .fine{{font-size:.93rem}} a{{color:#005568}} footer{{margin-top:22px}} @media(max-width:400px){{.bar{{font-size:.82rem;gap:6px}} article,section{{padding:14px}}}}
</style></head><body><main><p class="label">Historical research · aggregate only</p><h1>How well can hourly demand be forecast?</h1><p>Building Data Genome 1, December 2014–November 2015 UTC. Reported quantities are retrospective errors, not energy savings or live operational results.</p>
<div class="grid"><article><span>Matched held-out meter-hours</span><b>{n:,}</b></article><article><span>Pseudonymized meter series</span><b>{len(rows)}</b></article><article><span>MAE reduction vs previous hour</span><b>{(1-errors["boost"]/errors["last_hour"])*100:.1f}%</b></article><article><span>Series with boosting lowest MAE</span><b>{wins}/{len(rows)}</b></article></div>
<section><h2>Mean absolute error</h2><p>Original meter units; weighted by eligible hours. Lower is better.</p>{bars}</section>
<section><h2>Retrospective peak alerts</h2><div class="grid"><article>True alerts<b>{true:,}</b></article><article>Actual peaks<b>{peak:,}</b></article><article>False alerts<b>{alert-true:,}</b></article></div><p class="fine">Saved full-precision aggregate counts; rounded-row replay differs slightly. Thresholds use the training 95th percentile per meter series.</p></section>
<footer><p>These series are not confirmed distinct physical sites. No actual energy savings or operational effectiveness measured. Separate from the 6,000-hour synthetic Meterdesk demo.</p><p class="fine">Source: Clayton Miller and Forrest Meggers, <a href="https://github.com/buds-lab/the-building-data-genome-project">Building Data Genome 1</a> · <a href="https://doi.org/10.1016/j.egypro.2017.07.400">dataset article</a> · upstream software license: MIT, Copyright (c) 2016, Clayton Miller. Verify data-specific redistribution rights before expanding use. No source readings included.</p></footer></main></body></html>
'''
(root / "historical_summary.html").write_text(html, encoding="utf-8")

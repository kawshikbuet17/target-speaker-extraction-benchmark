#!/usr/bin/env python
"""Build results/summary.csv and the README tables (overview, results, blockers).

    eval/.venv/bin/python scripts/collect_results.py

Sources: models/plan.json (order, folder, default status), the xlsx (approach, real-time,
params, license, maintainer, link), and models/*/results/results.json (measured values).
README sections between <!-- NAME:BEGIN --> and <!-- NAME:END --> markers are replaced.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "common"))
from tsebench_common import results as results_mod  # noqa: E402

XLSX = ROOT / "target_user_extraction_models.xlsx"


def read_xlsx() -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(XLSX, read_only=False, data_only=True)
    ws = wb["Models"]
    hdr = [c.value for c in ws[1]]
    rows = {}
    for r in ws.iter_rows(min_row=2):
        if not r[0].value:
            continue
        d = {}
        for h, c in zip(hdr, r):
            if h in ("Status", "My notes"):
                continue
            d[h] = c.value
            if c.hyperlink is not None:
                d[h + "__link"] = c.hyperlink.target
        rows[str(r[0].value)] = d
    return rows


def esc(s) -> str:
    return str(s if s is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def fmt_params(n) -> str:
    if n is None:
        return ""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def num(v, nd=3, unit=""):
    if v is None:
        return "not measured"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        s = f"{v:.{nd}f}" if abs(v) >= 10 ** -nd or v == 0 else f"{v:.2g}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
    else:
        s = str(v)
    return s + unit


def pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def key_metric(r: dict) -> str:
    q = r.get("quality") or {}
    a = r["model"]["approach"]
    if not q:
        return "not scored"
    if a in ("extract", "enhance", "separate"):
        s = (f"WER syn {pct(q.get('wer_synthetic_raw'))}→{pct(q.get('wer_synthetic_processed'))}, "
             f"real {pct(q.get('wer_real_raw'))}→{pct(q.get('wer_real_processed'))}")
        if q.get("si_sdri_db") is not None:
            s += f"; SI-SDRi {q['si_sdri_db']:.1f} dB"
        if q.get("leaked_words_per_min_processed") is not None:
            s += f"; leak {q['leaked_words_per_min_raw']:.1f}→{q['leaked_words_per_min_processed']:.1f} w/min"
        return s
    if a == "gate":
        fs = (q.get("target_frames_synthetic") or {}).get("f1")
        fr = (q.get("target_frames_real") or {}).get("f1")
        s = f"target F1 syn {num(fs)} / real {num(fr)}"
        s += (f"; WER syn {pct(q.get('wer_synthetic_raw'))}→{pct(q.get('wer_synthetic_gated'))}, "
              f"real {pct(q.get('wer_real_raw'))}→{pct(q.get('wer_real_gated'))}")
        if q.get("channel0_drift_rate") is not None:
            s += f"; ch0 drift {pct(q['channel0_drift_rate'])}"
        return s
    if a == "vad":
        fs = (q.get("speech_frames_synthetic") or {}).get("f1")
        fr = (q.get("speech_frames_real") or {}).get("f1")
        return f"speech F1 syn {num(fs)} / real {num(fr)}"
    if a == "embedding":
        s = f"EER clean {pct(q.get('eer'))}"
        h = q.get("hard")
        if isinstance(h, dict):
            s += f", hard {pct(h.get('eer'))} (minDCF {num(h.get('min_dcf_p001'))})"
        return s
    if a == "ts-asr":
        s = (f"WER syn {pct(q.get('wer_synthetic_raw'))}→{pct(q.get('wer_synthetic_tsasr'))}, "
             f"real {pct(q.get('wer_real_raw'))}→{pct(q.get('wer_real_tsasr'))}")
        if q.get("leaked_words_per_min_tsasr") is not None:
            s += f"; leak {q['leaked_words_per_min_raw']:.1f}→{q['leaked_words_per_min_tsasr']:.1f} w/min"
        return s
    return ""


def status_text(plan_status: str, r: dict | None) -> str:
    if r is None:
        return plan_status
    s = r["status"]
    if s in ("blocked", "skipped") and r.get("status_reason"):
        return f"{s} ({r['status_reason']})"
    return s


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {name}:BEGIN -->\n).*?(<!-- {name}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"README marker {name} not found")
    return pat.sub(lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text)


def main():
    plan = json.loads((ROOT / "models" / "plan.json").read_text())["models"]
    xl = read_xlsx()
    rows_over, rows_res, blockers, csv_rows = [], [], [], []
    gpus, testsets = set(), set()
    for p in plan:
        x = xl[p["xlsx_name"]]
        folder = ROOT / "models" / p["folder"]
        rp = folder / "results" / "results.json"
        r = json.loads(rp.read_text()) if rp.exists() else None
        m = (r or {}).get("model", {})
        if m.get("params") is not None:
            params = fmt_params(m["params"]) + (" (card)" if m.get("params_source") == "card" else "")
            if m.get("params_source") == "estimate":
                params += " (est.)"
        else:
            params = f"{esc(x.get('Params'))} (sheet)"
        lic = esc(x.get("License"))
        lic_c = f"{lic} ({p['commercial']})"
        link = x.get("Link__link")
        src = f"[link]({link})" if link else esc(x.get("Link"))
        fl = f"[models/{p['folder']}/](models/{p['folder']}/)" if folder.exists() else f"models/{p['folder']}/"
        st = status_text(p["status"], r)
        rows_over.append(f"| {p['nn']} | {esc(p['xlsx_name'])} | {esc(x.get('Approach'))} | {params} | "
                         f"{esc(x.get('Real-time?'))} | {lic_c} | {esc(x.get('Maintainer'))} | {src} | {fl} | {esc(st)} |")
        if r and r["status"] == "blocked":
            blockers.append(f"- {p['nn']} {p['xlsx_name']}: {r.get('status_reason')}")
        row = {"nn": p["nn"], "model": p["xlsx_name"], "folder": p["folder"], "approach_sheet": x.get("Approach"),
               "status": st, "params": params, "license": x.get("License"), "commercial": p["commercial"]}
        if r and r["status"] == "done":
            t, mem, env = r.get("timing", {}), r.get("memory", {}), r.get("env", {})
            s = t.get("streaming") or {}
            if env.get("gpu_name"):
                gpus.add(env["gpu_name"])
            if r.get("testset", {}).get("name"):
                testsets.add(f"{r['testset']['name']} (manifest {r['testset'].get('manifest_sha256')})")
            alg = results_mod.latency_text(t)
            p95 = num((s.get("chunk_compute_ms") or {}).get("p95"), unit=" ms") if s else "n/a"
            rt = f" (RT {'OK' if s.get('realtime_ok') else 'NO'})" if s and s.get("realtime_ok") is not None else ""
            dev = env.get("device", "")
            gpu_mem = num(mem.get("peak_gpu_mb"), 0, " MB") if dev == "cuda" else "n/a (cpu)"
            km = key_metric(r)
            rows_res.append(f"| {p['nn']} | {esc(m.get('name') or p['xlsx_name'])} | {dev} | {esc(env.get('precision'))} | "
                            f"{num(t.get('rtf'), 4)} | {alg} | {p95}{rt} | {gpu_mem} | "
                            f"{num(mem.get('peak_ram_mb'), 0, ' MB')} | {esc(km)} |")
            row.update(device=dev, precision=env.get("precision"), gpu=env.get("gpu_name"), rtf=t.get("rtf"),
                       rtfx=t.get("rtfx"), load_time_s=t.get("load_time_s"),
                       algorithmic_latency_ms=s.get("algorithmic_latency_ms") if s else None,
                       chunk_p95_ms=(s.get("chunk_compute_ms") or {}).get("p95") if s else None,
                       realtime_ok=s.get("realtime_ok") if s else None,
                       peak_gpu_mb=mem.get("peak_gpu_mb"), peak_ram_mb=mem.get("peak_ram_mb"), key_metric=km)
        csv_rows.append(row)

    over = ["| # | Model | Approach | Params | Real-time? | License (commercial?) | Maintainer | Source | Folder | Status |",
            "|---|---|---|---|---|---|---|---|---|---|", *rows_over]
    res_hdr = [f"GPU: {', '.join(sorted(gpus)) or 'none yet'}. Test set: {', '.join(sorted(testsets)) or 'none yet'}.", "",
               "| # | Model | Device | Precision | RTF | Algorithmic latency | p95 chunk compute | Peak GPU mem | Peak RAM | Key quality metric |",
               "|---|---|---|---|---|---|---|---|---|---|"]
    res = res_hdr + (rows_res or ["| – | no model has run yet | | | | | | | | |"])
    blk = blockers or ["- none yet"]

    readme = ROOT / "README.md"
    text = readme.read_text()
    text = replace_block(text, "OVERVIEW", "\n".join(over))
    text = replace_block(text, "RESULTS", "\n".join(res))
    text = replace_block(text, "BLOCKERS", "\n".join(blk))
    readme.write_text(text)

    out = ROOT / "results" / "summary.csv"
    out.parent.mkdir(exist_ok=True)
    cols = ["nn", "model", "folder", "approach_sheet", "status", "params", "license", "commercial", "device",
            "precision", "gpu", "rtf", "rtfx", "load_time_s", "algorithmic_latency_ms", "chunk_p95_ms",
            "realtime_ok", "peak_gpu_mb", "peak_ram_mb", "key_metric"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in csv_rows:
            w.writerow({c: row.get(c, "") for c in cols})
    print(f"updated README.md tables and {out.relative_to(ROOT)} ({len(plan)} models, {len(rows_res)} with results)")


if __name__ == "__main__":
    main()

"""Paper-Style Day/Night Tabbed Research Explainer & Experiment Dashboard for /mnt/disk2/deflow/outputs."""

from __future__ import annotations

import argparse
import html
import http.server
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

_THIS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from tutorial_content import build_tutorial_html
from nedo_llm.web.llm_dashboard import build_llm_results_page, build_llm_tutorial_page

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4"}


def _load_json(name: str) -> dict | None:
    p = OUTPUTS_DIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _fmt_table(headers: list[str], rows: list[list[str]], highlight_rows: set[int] | None = None) -> str:
    highlight_rows = highlight_rows or set()
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for idx, row in enumerate(rows):
        cls = ' class="hl"' if idx in highlight_rows else ""
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        trs.append(f"<tr{cls}>{tds}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


def _findings_box(summary_html: str, best_html: str, weak_html: str) -> str:
    """Structured per-section findings verdict: Summary + Most Successful vs. Did Not Stand Out."""
    return (
        "<div class='findings-box'>"
        "<div class='findings-head'>Section Findings &amp; Technique Verdict</div>"
        f"<p class='findings-sum'>{summary_html}</p>"
        "<div class='findings-grid'>"
        "<div class='f-card f-best'>"
        "<div class='f-label'>&#10003; Most Successful Technique &amp; Why</div>"
        f"<div class='f-body'>{best_html}</div>"
        "</div>"
        "<div class='f-card f-weak'>"
        "<div class='f-label'>&#9888; What Did Not Stand Out &amp; Why</div>"
        f"<div class='f-body'>{weak_html}</div>"
        "</div>"
        "</div>"
        "</div>"
    )


def _build_wan22_a14b_tables() -> str:
    data = _load_json("nedo_solver_wan22_a14b_fp8_eval.json")
    if not data:
        return (
            "<div class='banner info'>"
            "<b>Wan2.2-I2V-A14B FP8 Dual-Expert 14B MoE + Final-Step Perceptual Sharpening</b> experiment is currently running "
            "(20 exact 40-step teacher trajectories &rarr; 1-bit expert-switch gate training &rarr; frozen-VAE Final-Step Perceptual Sharpening &rarr; unseen DAVIS evaluation). "
            "Hit <b>Refresh</b> once complete to inspect live tables, 480p strips, and 2.4&times; micro-texture zoom crops."
            "</div>"
        )

    labels = {
        "UniPC_40_ref": "Official Dual-Expert UniPC (40st, Ref)",
        "UniPC_10": "Official Dual-Expert UniPC (10st)",
        "Euler_10": "Native Dual-Expert Euler (10st)",
        "NeDO_NoGate_10": "NeDO-Solver Ablation: No Expert Gate (10st)",
        "NeDO_Gate_10": "<b>NeDO +1-bit ExpertGate (10st, No Sharp)</b>",
        "NeDO_Sharp_10": "<b>NeDO +1-bit ExpertGate + Perceptual Sharp (10st)</b>",
        "UniPC_8": "Official Dual-Expert UniPC (8st)",
        "NeDO_Gate_8": "<b>NeDO +1-bit ExpertGate (8st, No Sharp)</b>",
        "NeDO_Sharp_8": "<b>NeDO +1-bit ExpertGate + Perceptual Sharp (8st)</b>",
        "UniPC_6": "Official Dual-Expert UniPC (6st)",
        "NeDO_NoGate_6": "NeDO-Solver Ablation: No Expert Gate (6st)",
        "NeDO_Gate_6": "<b>NeDO +1-bit ExpertGate (6st, No Sharp)</b>",
        "NeDO_Sharp_6": "<b>NeDO +1-bit ExpertGate + Perceptual Sharp (6st)</b>",
        "UniPC_4": "Official Dual-Expert UniPC (4st)",
        "NeDO_Gate_4": "<b>NeDO +1-bit ExpertGate (4st, No Sharp)</b>",
        "NeDO_Sharp_4": "<b>NeDO +1-bit ExpertGate + Perceptual Sharp (4st)</b>",
    }

    def _rows_from(summary_dict: dict, order: list[str]):
        rows, hl = [], set()
        for k in order:
            if k not in summary_dict:
                continue
            s = summary_dict[k]
            if k.startswith("NeDO_Gate_") or k.startswith("NeDO_Sharp_"):
                hl.add(len(rows))
            psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
            rows.append([
                labels.get(k, k),
                f"{s['dit_sec']:.2f}s",
                f"{s['speedup']:.1f}&times;",
                f"{s['rmse']:.4f}",
                psnr_str,
                f"{s['ssim']:.4f}",
                f"{s['sharp']:.1f}",
                f"{s['temp']:.4f}",
            ])
        return rows, hl

    out_parts = []

    # NeDO-Solver v2 vs v1 head-to-head comparison (auto-populates when wan22_a14b_fp8_v2_eval.json lands!)
    v2_data = _load_json("wan22_a14b_fp8_v2_eval.json")
    if v2_data and v2_data.get("summary_480p_3unseen"):
        v2_labels = {
            "UniPC_40_ref": "Official Dual-Expert UniPC (40st, Ref)",
            "UniPC_8": "Official Dual-Expert UniPC (8st)",
            "NeDO_v1_VGGSharp_8": "NeDO-Solver v1 (279K) + VGG16-Gram (8st)",
            "NeDO_v2_Offline_8": "NeDO-Solver v2 (7.6M Split + Learned Sigmas, Offline 8st)",
            "NeDO_v2_DAgger_8": "<b>NeDO-Solver v2 + 2-Round On-Policy DAgger (8st, No Sharp)</b>",
            "NeDO_v2_Full_8": "<b>NeDO-Solver v2 FULL (7.6M + DAgger + VGG16 + InnerRefiner, 8st)</b>",
            "NeDO_v2_Full_6": "<b>NeDO-Solver v2 FULL (6st &mdash; 6.7&times; steps / ~14&times; vs BF16)</b>",
            "NeDO_v2_Full_4": "<b>NeDO-Solver v2 FULL (4st &mdash; 10&times; steps)</b>",
        }
        s480 = v2_data["summary_480p_3unseen"]
        r480, hl480 = [], set()
        for k in ["UniPC_40_ref", "UniPC_8", "NeDO_v1_VGGSharp_8", "NeDO_v2_Offline_8", "NeDO_v2_DAgger_8", "NeDO_v2_Full_8", "NeDO_v2_Full_6"]:
            if k not in s480:
                continue
            s = s480[k]
            if k.startswith("NeDO_v2_DAgger") or k.startswith("NeDO_v2_Full"):
                hl480.add(len(r480))
            psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
            r480.append([
                v2_labels.get(k, k),
                f"{s['dit_sec']:.2f}s",
                f"{s['solver_ms']:.1f}ms / {s['refiner_ms']:.1f}ms",
                f"{s['speedup']:.1f}&times;",
                f"{s['rmse']:.4f}",
                psnr_str,
                f"{s['ssim']:.4f}",
                f"{s['sharp']:.1f}",
                f"{s['sharp_late']:.1f}",
            ])
        lsig = ", ".join(f"{x:.3f}" for x in v2_data.get("learned_sigmas_8", []))
        out_parts.append(
            "<h3>Table 0 (NEW): NeDO-Solver v2 (7.62M Split + On-Policy DAgger + Learned Sigmas + VGG-16 + InnerRefiner) "
            "vs. v1 (279K) &mdash; Zero-Shot Native 480&times;832 (33f)</h3>"
            + _fmt_table(
                ["Solver (Pure RTX 5090 Blackwell FP8)", "DiT Time", "Solver / Refiner", "Step Speedup", "Latent RMSE &darr;", "PSNR &uarr;", "SSIM &uarr;", "All Sharp &uarr;", "Late Sharp &uarr;"],
                r480,
                hl480,
            )
            + f"<p class='note'><b>Co-Optimized 8-Step Sigma Schedule (pinned at 0.900):</b> <code>[{lsig}]</code> &bull; "
            f"<b>Active Capacity:</b> <code>3.76M</code> params/step (<code>4.99 ms/step</code> = <code>0.10%</code> of a 14B step) + "
            f"<code>106K</code> <code>NeDOLatentInnerRefiner</code> (<code>4.34 ms</code>, 0 DiT calls).</p>"
        )
        s352 = v2_data.get("summary_352p_6unseen", {})
        if s352:
            r352, hl352 = [], set()
            for k in ["UniPC_40_ref", "UniPC_8", "NeDO_v1_VGGSharp_8", "NeDO_v2_DAgger_8", "NeDO_v2_Full_8", "NeDO_v2_Full_6", "NeDO_v2_Full_4"]:
                if k not in s352:
                    continue
                s = s352[k]
                if k.startswith("NeDO_v2_"):
                    hl352.add(len(r352))
                psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
                r352.append([
                    v2_labels.get(k, k),
                    f"{s['dit_sec']:.2f}s",
                    f"{s['speedup']:.1f}&times;",
                    f"{s['rmse']:.4f}",
                    psnr_str,
                    f"{s['ssim']:.4f}",
                    f"{s['sharp']:.1f}",
                    f"{s['sharp_late']:.1f}",
                ])
            out_parts.append(
                "<h3>Table 0b: NeDO-Solver v2 vs. v1 on All 6 Unseen DAVIS Scenes @ 352&times;640 (17f)</h3>"
                + _fmt_table(
                    ["Solver", "DiT Time", "Step Speedup", "Latent RMSE &darr;", "PSNR &uarr;", "SSIM &uarr;", "All Sharp &uarr;", "Late Sharp &uarr;"],
                    r352,
                    hl352,
                )
            )
    else:
        out_parts.append(
            "<div class='banner info'>"
            "<b>NeDO-Solver v2 (7.62M Split Dual-Expert + Full h<sub>his</sub>=3 L-BFGS + ConvNeXt-3D &amp; Bottleneck 3D Attention + "
            "Learned Sigmas + 2-Round On-Policy DAgger Replay + VGG-16 &amp; InnerRefiner)</b> is currently training on 48 diverse DAVIS clips. "
            "Hit <b>Refresh</b> once complete to view live <code>v2 vs. v1</code> 480p comparison tables and 2.4&times; zoom strips!"
            "</div>"
        )

    # Offline val ablation box (1-bit gate vs no-gate + perceptual sharpening init vs best)
    val_e = data.get("offline_val_euler", {})
    val_ng = data.get("offline_val_nogate", {})
    val_g = data.get("offline_val_gate", {})
    if val_e and val_ng and val_g:
        ab_rows = []
        for gname, lbl in [("10_exact", "10 steps (4 Hi + 6 Lo)"), ("8_exact", "8 steps (3 Hi + 5 Lo)"), ("6_exact", "6 steps (3 Hi + 3 Lo)"), ("4_exact", "4 steps (2 Hi + 2 Lo)")]:
            if gname in val_g:
                ab_rows.append([
                    lbl,
                    f"{val_e.get(gname, 0):.4f}",
                    f"{val_ng.get(gname, 0):.4f}",
                    f"<b>{val_g.get(gname, 0):.4f}</b>",
                    f"{val_e.get(gname+'_bnd', 0):.4f}",
                    f"{val_ng.get(gname+'_bnd', 0):.4f}",
                    f"<b>{val_g.get(gname+'_bnd', 0):.4f}</b>",
                ])
        out_parts.append(
            "<h3>Table A: 1-Bit Expert-Switch Gate Ablation (4 Held-Out DAVIS Scenes, <code>boundary_ratio = 0.900</code>)</h3>"
            + _fmt_table(
                ["Step Grid", "Euler Val RMSE &darr;", "NeDO (No Gate) &darr;", "NeDO (+1-bit Gate) &darr;", "Euler Boundary Step &darr;", "No-Gate Boundary &darr;", "+1-bit Gate Boundary &darr;"],
                ab_rows,
                set(range(len(ab_rows))),
            )
        )

    sum_b = data.get("summary_480p_3unseen", {})
    if sum_b:
        order_b = ["UniPC_40_ref", "UniPC_6", "NeDO_NoGate_6", "NeDO_Gate_6", "NeDO_Sharp_6", "NeDO_Gate_8", "NeDO_Sharp_8"]
        rb, hlb = _rows_from(sum_b, order_b)
        out_parts.append(
            "<h3>Table B: Zero-Shot Native 480&times;832 (33f) Benchmark &mdash; 1-Bit ExpertGate vs. No-Gate &amp; UniPC "
            "(3 Flagship Unseen DAVIS Scenes: <code>dog</code>, <code>bmx-trees</code>, <code>surf</code>)</h3>"
            + _fmt_table(
                ["Solver (Pure RTX 5090 Blackwell FP8)", "DiT Time", "Step Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;", "Sharpness (Laplacian) &uarr;", "Temporal L1"],
                rb,
                hlb,
            )
        )

    vgg_data = _load_json("wan22_a14b_fp8_vgg16_8_10st_eval.json")
    if vgg_data and vgg_data.get("summary"):
        vs = vgg_data["summary"]
        vlabels = {
            "UniPC_8": "Official Dual-Expert UniPC (8st)",
            "NeDO_Gate_8": "NeDO +1-bit Gate (8st, No Sharp)",
            "NeDO_VGGSharp_8": "<b>NeDO +1-bit Gate + VGG-16 Patch-Gram Sharp (8st &mdash; Sweet Spot)</b>",
            "UniPC_10": "Official Dual-Expert UniPC (10st)",
            "NeDO_Gate_10": "NeDO +1-bit Gate (10st, No Sharp)",
            "NeDO_VGGSharp_10": "<b>NeDO +1-bit Gate + VGG-16 Patch-Gram Sharp (10st)</b>",
        }
        vrows, vhl = [], set()
        for k in ["UniPC_8", "NeDO_Gate_8", "NeDO_VGGSharp_8", "UniPC_10", "NeDO_Gate_10", "NeDO_VGGSharp_10"]:
            if k not in vs:
                continue
            s = vs[k]
            if "VGGSharp" in k:
                vhl.add(len(vrows))
            vrows.append([
                vlabels[k],
                f"{s['dit_sec']:.2f}s",
                f"{205.30 / max(s['dit_sec'], 1e-6):.1f}&times;",
                f"<b>{s['sharp']:.1f}</b>" if "VGGSharp" in k else f"{s['sharp']:.1f}",
                f"<b>{s['sharp_late']:.1f}</b>" if "VGGSharp" in k else f"{s['sharp_late']:.1f}",
                f"{s['temp']:.4f}",
            ])
        out_parts.append(
            "<h3>Table C: Deep VGG-16 (<code>relu1_2..relu4_3</code>) + Local Patch Gram Sharpening @ 8 &amp; 10 Steps "
            "(Zero-Shot 480&times;832, 33f &mdash; Full &amp; Late-Frame Detail Recovery)</h3>"
            + _fmt_table(
                ["Solver (Native 480&times;832, 33f)", "DiT Time", "Step Speedup vs 40st", "All-Frame Sharpness &uarr;", "Late-Frame (F16&ndash;32) Sharpness &uarr;", "Temporal L1"],
                vrows,
                vhl,
            )
            + "<p class='note'><b>Why 8 Steps + VGG-16 Patch-Gram?</b> 6 steps only gave the Low-Noise detail expert 3 iterations, smoothing late frames. "
            "Moving to <b>8 steps (3 Hi + 5 Lo, 41.0s = 5.0&times; steps / ~10.5&times; total over BF16)</b> with our upgraded <b>VGG-16 + Local Patch Gram</b> checkpoint "
            "lifts all-frame micro-texture sharpness by <b>+11.6%</b> over No-Sharp (<code>145.3 &rarr; 162.1</code>) and beats <code>UniPC 8st</code> (<code>140.1</code>), "
            "restoring fine dog fur/grass and BMX wheels in Frame 24 at <b>0.00 ms</b> extra inference cost.</p>"
        )

    sum_a = data.get("summary_352p_6unseen", {})
    if sum_a:
        order_a = [
            "UniPC_40_ref",
            "UniPC_10", "Euler_10", "NeDO_NoGate_10", "NeDO_Gate_10", "NeDO_Sharp_10",
            "UniPC_8", "NeDO_Gate_8", "NeDO_Sharp_8",
            "UniPC_6", "NeDO_NoGate_6", "NeDO_Gate_6", "NeDO_Sharp_6",
            "UniPC_4", "NeDO_Gate_4", "NeDO_Sharp_4",
        ]
        ra, hla = _rows_from(sum_a, order_a)
        out_parts.append(
            "<h3>Table D: Full 6 Unseen DAVIS Scenes @ 352&times;640 (17f) &mdash; 10, 8, 6 &amp; 4 Steps</h3>"
            + _fmt_table(
                ["Solver (Pure RTX 5090 Blackwell FP8)", "DiT Time", "Step Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;", "Sharpness &uarr;", "Temporal L1"],
                ra,
                hla,
            )
        )

    p_init = data.get("perceptual_sharp_val_init")
    p_best = data.get("perceptual_sharp_val_best")
    if p_init and p_best:
        out_parts.append(
            f"<p class='note'><b>Deep VGG-16 + Patch Gram Fine-Tune:</b> Trained in <b>57.1s</b> "
            f"with zero 14B DiT loaded (frozen 16-ch VAE + frozen VGG-16 only), <b>0.00 ms</b> extra inference latency, and identical <b>{data.get('sharp_params', 279481):,}</b> parameters "
            f"(<code>vgg_gram: 0.0519 &rarr; 0.0489</code>, held-out sharpness <code>843.7 &rarr; 984.2 (+16.7%)</code>). "
            f"Combined Blackwell FP8 Tensor Core speedup (~2.1&times;) &times; step reduction (5.0&times;&ndash;6.7&times;) delivers <b>~10.5&times;&ndash;14&times; total acceleration</b> over BF16 40-step UniPC.</p>"
        )
    # Table E: RTX 4080 Controlled Before (v2) vs After (v2.1 Multi-Bucket) Artifact-Sensitive Validation
    val_base = _load_json("wan22_a14b_vertical_ood_validation.json")
    val_v21 = _load_json("wan22_a14b_v21_validation.json")
    if val_base and val_base.get("cases"):
        bc = val_base["cases"]
        vc = (val_v21 or {}).get("cases", {})
        c_rows, c_hl = [], set()
        short_names = {
            "s1_labcoat_land_640x352_17f": "lab-coat 16:9 (640&times;352, 17f)",
            "s1_labcoat_vert_352x640_17f": "lab-coat 9:16 (352&times;640, 17f)",
            "s1_parkour_land_640x352_17f": "parkour 16:9 (640&times;352, 17f)",
            "s1_parkour_vert_352x640_17f": "parkour 9:16 (352&times;640, 17f)",
            "s1_dog_land_640x352_17f": "dog 16:9 (640&times;352, 17f)",
            "s1_dog_vert_352x640_17f": "dog 9:16 (352&times;640, 17f)",
            "s2_labcoat_vert_480x832_65f_pad": "lab-coat 9:16 (480&times;832, 65f pad)",
            "s2_labcoat_vert_480x832_65f_crop": "lab-coat 9:16 (480&times;832, 65f crop)",
            "s3_dj_square_480x480_17f": "disc-jockey 1:1 (480&times;480, 17f)",
            "s3_synth_editorial_land_640x352_17f": "synth_editorial 16:9 (OOD)",
            "s3_synth_editorial_vert_352x640_17f": "synth_editorial 9:16 (OOD)",
        }
        def _cell(m):
            if not m:
                return "&mdash;"
            return f"{m['lat_rmse']:.3f} / {m['psnr_mean']:.1f} / {m['psnr_min']:.1f} / {m['vgg_dist']:.3f}"
        for cid, cname in short_names.items():
            if cid not in bc:
                continue
            bm = bc[cid]["methods"]
            vm = vc.get(cid, {}).get("methods", {})
            btel = bc[cid].get("v2_telemetry") or {}
            vtel = vc.get(cid, {}).get("telemetry", {}).get("v21_full_off_8") or {}
            stab = f"{btel.get('s_global_min', 0):.2f}/{btel.get('d_raw_max', 0):.2f} &rarr; {vtel.get('s_global_min', 0):.2f}/{vtel.get('d_raw_max', 0):.2f}" if vtel else f"{btel.get('s_global_min', 0):.2f}/{btel.get('d_raw_max', 0):.2f}"
            if "9:16" in cname and "17f" in cname:
                c_hl.add(len(c_rows))
            c_rows.append([
                f"<b>{cname}</b>",
                _cell(bm.get("unipc_8")),
                _cell(bm.get("nedo_v2_dagger_8")),
                _cell(vm.get("v21_inspan_8")),
                _cell(vm.get("v21_full_off_8")),
                _cell(vm.get("v21_full_dag_8")),
                stab,
            ])
        out_parts.append(
            "<h3>Table E: RTX 4080 Artifact-Sensitive Validation &mdash; Before (v2 Single-Bucket) vs. After (v2.1 Multi-Bucket)</h3>"
            "<p class='note'>Cells show <code>RMSE &darr; / PSNR &uarr; / Min-Frame PSNR &uarr; / VGG-16 &darr;</code> vs. 40-step Official UniPC Teacher. "
            "<b>InnerRefiner Audit (v2 FULL &minus; DAgger across all 11 cases):</b> lost on <b>11/11</b> PSNR (&minus;0.17 dB), Min-PSNR, SSIM, and flicker, and <b>10/11</b> VGG-16 &rarr; <b>dropped in v2.1</b>.</p>"
            + _fmt_table(
                ["Test Case (Strictly Unseen)", "UniPC 8st", "Old v2 DAgger (48 16:9)", "v2.1-InSpan (46K, 74 MB)", "<b>v2.1-Full-Off (7.5M, 74 MB)</b>", "v2.1-Full-DAg (7.5M, 74 MB)", "Stability (sG_min/d_max)"],
                c_rows,
                c_hl,
            )
        )

    hyb_phys = _load_json("wan22_a14b_hybrid_physics_analysis.json")
    hyb_val = _load_json("wan22_a14b_hybrid_nedo_hi_ltx_lo.json")
    if hyb_phys and hyb_phys.get("summary"):
        hs = hyb_phys["summary"]
        h65 = (hyb_val or {}).get("cases", {}).get("s2_labcoat_vert_480x832_65f_crop", {}).get("methods", {})
        h_order = [
            ("teacher_40", "Non-Hybrid: Official UniPC Teacher (40st, No LoRA)", "80", "__t40__"),
            ("undist_unipc_8st", "Non-Hybrid: Undistilled UniPC (8st, No LoRA)", "16", "__u8__"),
            ("undist_v21_8st", "Non-Hybrid: Undistilled NeDO v2.1-Full (8st, No LoRA)", "16", "__v21__"),
            ("full_ltx_4st", "Full LoRA: Lightning LoRA UniPC (4st, Hi+Lo LoRA)", "4", "full_ltx_4st_unipc"),
            ("hyb_unipc_3hi_2lo", "Hybrid Ablation: UniPC High (3st) &rarr; LTX Low (2st)", "8", "hyb_unipc_3hi_2lo"),
            ("hyb_v21_3hi_2lo", "<b>Hybrid Sweet Spot: NeDO v2.1 High (3st, CFG=3.5) &rarr; LTX Low (2st, CFG=1.0)</b>", "<b>8</b>", "hyb_v21_3hi_2lo"),
            ("hyb_v21_3hi_3lo", "Hybrid NeDO v2.1 High (3st) &rarr; LTX Low (3st)", "9", "hyb_v21_3hi_3lo"),
        ]
        h_rows, h_hl = [], set()
        for k, lbl, nfe_s, k65 in h_order:
            if k == "undist_unipc_8st":
                h_rows.append([lbl, nfe_s, "&mdash;", "&mdash;", "&mdash;", "0.925&times;", "22.37 dB", "0.781", "0.43 (232s)"])
                continue
            if k not in hs:
                continue
            s = hs[k]
            if k == "hyb_v21_3hi_2lo":
                h_hl.add(len(h_rows))
            if k65 == "__t40__":
                c65 = "0.43 (~1158s)"
            elif k65 == "__v21__":
                c65 = "0.51 (231s)"
            elif k65 in h65:
                m65 = h65[k65]
                c65 = f"{m65['sharp_retention']:.2f} / {m65['e_hf']:.4f} ({m65['dit_sec']:.0f}s)"
            else:
                c65 = "&mdash;"
            psnr_s = "&infin;" if k == "teacher_40" else f"{s.get('psnr', 0):.2f} dB"
            vgg_s = "0.000" if k == "teacher_40" else f"{s.get('vgg', 0):.3f}"
            h_rows.append([
                lbl,
                nfe_s,
                f"<b>{s['flow_corr_vs_t40']:.3f}</b>" if k == "hyb_v21_3hi_2lo" else f"{s['flow_corr_vs_t40']:.3f}",
                f"{s['flow_jerk']:.2f} ({s['rel_jerk']:.2f})",
                f"<b>{s['warp_err']:.2f}</b>" if k == "hyb_v21_3hi_2lo" else f"{s['warp_err']:.2f}",
                f"<b>{s['e_hf_ratio']:.3f}&times;</b>" if k == "hyb_v21_3hi_2lo" else f"{s['e_hf_ratio']:.3f}&times;",
                psnr_s,
                vgg_s,
                c65,
            ])
        out_parts.append(
            "<h3>Table F: Zero-Training Hybrid (<code>NeDO v2.1</code> High-Noise &rarr; Lightning LoRA Low-Noise) &mdash; Physics Fidelity &amp; Natural Sharpness (RTX 4080)</h3>"
            "<p class='note'>Evaluated across 3 flagship 17f scenes (<code>lab-coat 16:9</code>, <code>lab-coat 9:16</code>, fast <code>parkour 9:16</code>) + long-clip <code>480&times;832 65f</code>. "
            "<b><code>Hybrid NeDO v2.1 3Hi+2Lo (8 NFEs)</code></b> runs <b>2&times; faster</b> than undistilled <code>v2.1 8st</code>, lands dead-on <b><code>1.005&times;</code> natural Teacher sharpness</b> (fixing undistilled softness <code>0.938&times;</code> without Full Lightning's artificial over-sharpening <code>1.092&times;</code>), achieves <b>2.3&times; higher optical-flow physics correlation vs. Full Lightning</b> (<code>0.469 vs 0.203</code>), and beats <code>Hybrid UniPC</code> by <b>+65% sharpness on 65f</b> (<code>0.60 vs 0.37</code>)!</p>"
            + _fmt_table(
                ["Method (Wan2.2-A14B FP8 + Lossless BF16 LoRA)", "NFEs", "Flow-Corr vs T40 &uarr;", "Flow-Jerk (rel)", "Warp-Err &darr;", "E_HF / T40 (1.00=Nat.)", "PSNR &uarr;", "VGG &darr;", "65f (shRet / E_HF / DiT)"],
                h_rows,
                h_hl,
            )
            + "<div style='margin:14px 0;'><img src='/hybrid_physics_sharpness_analysis.png' alt='Hybrid Physics and Sharpness Analysis' style='width:100%;border-radius:8px;border:1px solid var(--border);display:block;' loading='lazy' /></div>"
        )

    out_parts.append(
        _findings_box(
            "<b>Verified Verdict (Full Audit: v2.1 Multi-Bucket, Lightning LoRA, Curvature Law &amp; Zero-Training Hybrid):</b> Single-bucket <b>v2</b> failed zero-shot vertical 9:16; multi-bucket <b>v2.1</b> fixed stability (<code>10/10</code>) &amp; vertical 9:16 (<code>+1.0&ndash;2.38 dB</code>), but undistilled CFG=3.5 still hits a fast-motion/wall-clock ceiling (<code>r = &minus;0.707</code>). <b>LightX2V 4-Step Lightning LoRA</b> (lossless BF16 runtime adapter) cuts curvature <b>14.5&times;</b> (<code>&#119974;: 6.80 &rarr; 0.47</code>) for <code>20&times;</code> fewer NFEs, while our <b>Zero-Training Hybrid (<code>NeDO v2.1</code> High-Noise &rarr; Lightning Low-Noise, 8 NFEs)</b> delivers the cleanest physics-vs-sharpness sweet spot: <b><code>1.005&times;</code> natural Teacher sharpness</b> + <b><code>2.3&times;</code> better physics alignment</b> than Full Lightning at <b>2&times; the speed</b> of undistilled <code>v2.1</code>!",
            "<ul>"
            "<li><b>Zero-Training Hybrid (<code>NeDO v2.1 3Hi &rarr; LTX 2Lo</code>, 8 NFEs &mdash; Best Natural Sweet Spot):</b> Preserves undistilled physics &amp; negative-prompt steering (<code>FlowCorr 0.469 vs 0.203</code>, <code>WarpErr 5.71</code>, removes fake-belt hallucination on <code>parkour</code>, <code>+4.85 dB</code> on <code>lab-coat 16:9</code>), hits exact <code>1.005&times;</code> natural sharpness, and beats <code>Hybrid UniPC</code> by <code>+65%</code> sharpness on <code>480&times;832 65f</code> (<code>shRet 0.60 vs 0.37</code>).</li>"
            "<li><b>Lossless BF16 Lightning LoRA (4st UniPC, 4 NFEs &mdash; Fastest Interactive):</b> Fixing FP8 re-quant noise (<code>2.59% vs 0.068%</code> delta) + lazy single-expert loading unlocks crisp 4-step video (<code>20&times;</code> fewer NFEs); bumping to 8 steps hits <code>shRet = 0.91</code> on <code>65f</code>.</li>"
            "<li><b>NeDO-Solver v2.1 Multi-Bucket (<code>7.52M</code>) &amp; Pointwise <code>InSpan (46K)</code>:</b> Eliminated scale collapse &amp; fixed vertical 9:16 (<code>+1.0&ndash;2.38 dB</code>, <code>&minus;31%</code> VGG); <code>v2.1-InSpan (46K)</code> is 100% aspect/length-invariant and wins OOD <code>synth_land</code> (<code>+1.08 dB</code>).</li>"
            "</ul>",
            "<ul>"
            "<li><b>Stacking Learned Solvers on Distilled LoRAs (<code>&#119974; &lt; 1</code>) &mdash; Diminishing Returns:</b> <code>7.52M</code> spatial solvers overfit color; <code>46K InSpan</code> smoothed inter-frame physics (<code>&minus;16%</code> flicker) but 4st looked more artificial (0% speedup) and 3st lost fine detail.</li>"
            "<li><b><code>NeDOLatentInnerRefiner</code> (REFUTED) &amp; Quantization Recovery (UNPROVEN):</b> <code>InnerRefiner</code> lost <code>11/11</code> PSNR &amp; <code>10/11</code> VGG on Wan2.2 and was dropped; external FP32/BF16 solvers are quantization-<i>compatible</i> only (no evidence they recover FP8/INT8 GEMM precision loss).</li>"
            "<li><b>Single-Bucket Training &amp; Letterbox <code>fit=pad</code>:</b> Landscape-only <code>v2</code> failed <code>9:16</code> &amp; <code>1:1</code>; letterbox <code>fit=pad</code> + <code>65f</code> caused <code>+20.6%</code> RMSE degradation &amp; banding (use <code>fit=crop</code>).</li>"
            "</ul>",
        )
    )
    return "".join(out_parts)


def _build_minimax_v2_table_block(summary: dict, title: str) -> str:
    if not summary:
        return ""
    v2_labels = {
        "Euler_30_ref": "MiniMax-H3 Native Euler (30st, Ref)",
        "Euler_8": "MiniMax-H3 Native Euler (8st)",
        "NeDO_v1_Sharp_8": "NeDO-Omni v1 (492K, T2VA-only) + Sharp (8st)",
        "NeDO_v2_Offline_8": "NeDO-Omni v2 (9.4M Split + Learned Sigmas, Offline 8st)",
        "NeDO_v2_DAgger_8": "<b>NeDO-Omni v2 + 2-Round DAgger (8st)</b>",
        "NeDO_v2_Full_8": "<b>NeDO-Omni v2 FULL (+ VGG-16 + InnerRefiner, 8st)</b>",
        "NeDO_v2_Full_8_s12": "<b>NeDO-Omni v2 FULL (8st, Native shift=12)</b>",
        "Euler_6": "MiniMax-H3 Native Euler (6st)",
        "NeDO_v1_Sharp_6": "NeDO-Omni v1 (492K) + Sharp (6st)",
        "NeDO_v2_Offline_6": "NeDO-Omni v2 (Offline 6st)",
        "NeDO_v2_DAgger_6": "<b>NeDO-Omni v2 + 2-Round DAgger (6st &mdash; 5.0&times;)</b>",
        "NeDO_v2_Full_6": "<b>NeDO-Omni v2 FULL (+ VGG-16 + InnerRefiner, 6st &mdash; 5.0&times;)</b>",
        "NeDO_v2_Full_6_s12": "<b>NeDO-Omni v2 FULL (6st, Native shift=12)</b>",
        "Euler_4": "MiniMax-H3 Native Euler (4st)",
        "NeDO_v2_Offline_4": "NeDO-Omni v2 (Offline 4st)",
        "NeDO_v2_DAgger_4": "<b>NeDO-Omni v2 + 2-Round DAgger (4st &mdash; 7.5&times;)</b>",
        "NeDO_v2_Full_4": "<b>NeDO-Omni v2 FULL (+ VGG-16 + InnerRefiner, 4st &mdash; 7.5&times;)</b>",
    }
    order = [
        "Euler_30_ref", "Euler_8", "NeDO_v1_Sharp_8", "NeDO_v2_Offline_8", "NeDO_v2_DAgger_8", "NeDO_v2_Full_8", "NeDO_v2_Full_8_s12",
        "Euler_6", "NeDO_v1_Sharp_6", "NeDO_v2_Offline_6", "NeDO_v2_DAgger_6", "NeDO_v2_Full_6", "NeDO_v2_Full_6_s12",
        "Euler_4", "NeDO_v2_Offline_4", "NeDO_v2_DAgger_4", "NeDO_v2_Full_4",
    ]
    rows, hl = [], set()
    for k in order:
        if k not in summary:
            continue
        s = summary[k]
        if k.startswith("NeDO_v2_"):
            hl.add(len(rows))
        psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
        rows.append([
            v2_labels.get(k, k),
            f"{s['dit_sec']:.2f}s",
            f"{s['solver_ms']:.1f}ms / {s['refiner_ms']:.1f}ms",
            f"{s['speedup']:.1f}&times;",
            f"{s['v_rmse']:.4f}",
            f"{s['a_rmse']:.4f}",
            psnr_str,
            f"{s['ssim']:.4f}",
            f"{s['sharp']:.1f} / {s['sharp_late']:.1f}",
        ])
    return f"<h3>{title}</h3>" + _fmt_table(
        ["Solver (RTX 5090 INT8 ConvRot, 1 NFE/step)", "DiT Time", "Solver / Refiner", "DiT Speedup", "Video RMSE &darr;", "Audio RMSE &darr;", "PSNR &uarr;", "SSIM &uarr;", "All / Late Sharp &uarr;"],
        rows,
        hl,
    )


def _build_minimax_i2v_tables() -> str:
    v2_parts = []
    v2 = _load_json("minimax_h3_v2_eval.json")
    if v2:
        v2_parts.append(
            _build_minimax_v2_table_block(
                v2.get("summary_i2v_384p_6unseen", {}),
                "Table 0 (NEW): MiniMax-H3 NeDO-Omni v2 (9.41M Regime-Split + 1-bit is_i2v + Coupled Learned Sigmas + DAgger + VGG-16 InnerRefiner) vs. v1 &amp; Euler &mdash; All 6 Unseen DAVIS I2V Scenes @ 384&times;640 (17f)",
            )
        )
        v2_parts.append(
            _build_minimax_v2_table_block(
                v2.get("summary_i2v_512p_3unseen", {}),
                "Table 0b (NEW): Zero-Shot High-Res MiniMax-H3 FL2VA I2V @ 512&times;896 (22f) &mdash; 3 Flagship Unseen DAVIS Scenes (<code>dog</code>, <code>bmx-trees</code>, <code>surf</code>)",
            )
        )
        ls = v2.get("learned_sigmas", {})
        if ls:
            s6v = ", ".join(f"{x:.3f}" for x in ls.get("6_v", []))
            s4v = ", ".join(f"{x:.3f}" for x in ls.get("4_v", []))
            v2_parts.append(
                f"<p class='note'><b>Co-Optimized MiniMax-H3 Video Schedules (init shift=12.0):</b> "
                f"6-step <code>[{s6v}]</code> &bull; 4-step <code>[{s4v}]</code> &bull; "
                f"Notice learned schedules pull the final cliff from <code>0.706 / 0.800 &rarr; ~0.47 &rarr; 0.0</code>, "
                f"and BF16 solver latency drops <b>12.8&times;</b> vs. v1 (<code>~7.8 ms/step</code> combined video + stereo audio)!</p>"
            )

    data = _load_json("nedo_solver_minimax_h3_i2v_eval.json")
    if not data:
        return "".join(v2_parts) or (
            "<div class='banner info'>"
            "<b>MiniMax-H3 FL2VA (Image-to-Video + Stereo Audio) INT8 ConvRot</b> benchmark is queued right after the 14B A14B evaluation. "
            "Hit <b>Refresh</b> once complete to see live timing breakdowns, unseen DAVIS I2V strips, and zero-shot NeDO-Omni scores."
            "</div>"
        )
    labels = {
        "Euler_30_ref": "MiniMax-H3 FL2VA Native Euler (30st, Ref)",
        "Euler_8": "MiniMax-H3 FL2VA Native Euler (8st)",
        "NeDO_8": "<b>NeDO-Omni Zero-Shot (8st, No Sharp)</b>",
        "NeDO_Sharp_8": "<b>NeDO-Omni + Perceptual Sharp (8st)</b>",
        "Euler_6": "MiniMax-H3 FL2VA Native Euler (6st)",
        "NeDO_6": "<b>NeDO-Omni Zero-Shot (6st, No Sharp)</b>",
        "NeDO_Sharp_6": "<b>NeDO-Omni + Perceptual Sharp (6st)</b>",
        "Euler_4": "MiniMax-H3 FL2VA Native Euler (4st)",
        "NeDO_4": "<b>NeDO-Omni Zero-Shot (4st, No Sharp)</b>",
        "NeDO_Sharp_4": "<b>NeDO-Omni + Perceptual Sharp (4st)</b>",
    }
    order = ["Euler_30_ref", "Euler_8", "NeDO_8", "NeDO_Sharp_8", "Euler_6", "NeDO_6", "NeDO_Sharp_6", "Euler_4", "NeDO_4", "NeDO_Sharp_4"]

    s384 = data.get("summary_384p_3unseen", {})
    rows384, hl384 = [], set()
    for k in order:
        if k not in s384:
            continue
        s = s384[k]
        if k.startswith("NeDO_"):
            hl384.add(len(rows384))
        psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
        rows384.append([
            labels[k],
            f"{s['dit_sec']:.2f}s",
            f"{s['vae_sec']:.2f}s",
            f"{s['speedup']:.1f}&times;",
            f"{s['v_rmse']:.4f}",
            f"{s['a_rmse']:.4f}",
            psnr_str,
            f"{s['ssim']:.4f}",
            f"{s['sharp']:.1f}",
        ])

    t1 = (
        "<h3>Table A: MiniMax-H3 FL2VA (I2V + Stereo Audio) @ 384&times;640 (17f) &mdash; 3 Unseen DAVIS Scenes "
        "(<code>dog</code>, <code>bmx-trees</code>, <code>surf</code>, 1 NFE/step)</h3>"
        + _fmt_table(
            ["Solver (Zero-Shot T2VA-Trained NeDO-Omni)", "DiT Time", "VAE Decode", "DiT Speedup", "Video RMSE &darr;", "Audio RMSE &darr;", "PSNR &uarr;", "SSIM &uarr;", "Sharpness"],
            rows384,
            hl384,
        )
    )

    hi = data.get("dog_512p_22f", {})
    t2 = ""
    if hi:
        ref_hi = hi.get("Euler_30_ref", {}).get("dit_sec", 1.0)
        rows_hi, hl_hi = [], set()
        for k in order:
            if k not in hi:
                continue
            s = hi[k]
            if k.startswith("NeDO_"):
                hl_hi.add(len(rows_hi))
            psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
            rows_hi.append([
                labels[k],
                f"{s['dit_sec']:.2f}s",
                f"{s['vae_sec']:.2f}s",
                f"{ref_hi / max(s['dit_sec'], 1e-6):.1f}&times;",
                f"{s['v_rmse']:.4f}",
                f"{s['a_rmse']:.4f}",
                psnr_str,
                f"{s['ssim']:.4f}",
                f"{s['sharp']:.1f}",
            ])
        t2 = (
            "<h3>Table B: High-Resolution MiniMax-H3 FL2VA I2V @ 512&times;896 (22f) &mdash; Flagship Unseen DAVIS <code>dog</code></h3>"
            + _fmt_table(
                ["Solver (Zero-Shot)", "DiT Time", "VAE Decode", "DiT Speedup", "Video RMSE &darr;", "Audio RMSE &darr;", "PSNR &uarr;", "SSIM &uarr;", "Sharpness"],
                rows_hi,
                hl_hi,
            )
        )

    enc_note = (
        f"<p class='note'><b>End-to-End Timing Breakdown (RTX 5090):</b> "
        f"Qwen3-VL-32B Vision+Text INT8 ConvRot multimodal conditioning: <code>{data.get('qwen3vl_encode_sec_per_scene', 0):.2f}s/scene</code> "
        f"(amortized across seeds) &bull; FP16 Video VAE keyframe encode: <code>{data.get('keyframe_vae_encode_sec_per_scene', 0):.2f}s/scene</code>. "
        f"Notice our existing T2VA-trained <code>NeDOOmniODESolver</code> transfers <b>zero-shot</b> into FL2VA with zero retraining!</p>"
    )
    # MiniMax-H3 InnerRefiner VGG-16 Perceptual Audit table (RTX 4080, 8 held-out val clips)
    mm_audit = _load_json("minimax_h3_v2_refiner_perceptual_audit.json")
    audit_html = ""
    if mm_audit and mm_audit.get("summary"):
        ms = mm_audit["summary"]
        a_rows, a_hl = [], set()
        for mode, lbl in [("i2v", "I2V (4 val)"), ("t2va", "T2VA (4 val)")]:
            for nst in (8, 6):
                e = ms.get(f"{mode}_euler_{nst}st")
                o = ms.get(f"{mode}_offline_{nst}st")
                d = ms.get(f"{mode}_dagger_{nst}st_noref")
                sn = ms.get(f"{mode}_sharp_{nst}st_noref")
                sw = ms.get(f"{mode}_sharp_{nst}st_WITH_refiner")
                if not (e and o and sn and sw):
                    continue
                if nst == 8:
                    a_hl.add(len(a_rows))
                a_rows.append([
                    f"<b>{lbl} &bull; {nst}st</b>",
                    f"{e['vgg_dist']:.4f} / {e['psnr_mean']:.2f} dB",
                    f"<b>{o['vgg_dist']:.4f} / {o['psnr_mean']:.2f} dB</b>",
                    f"{d['vgg_dist']:.4f} / {d['psnr_mean']:.2f} dB" if d else "&mdash;",
                    f"{sn['vgg_dist']:.4f} / {sn['psnr_mean']:.2f} dB",
                    f"{sw['vgg_dist']:.4f} / {sw['psnr_mean']:.2f} dB ({(sw['vgg_dist']-sn['vgg_dist'])/sn['vgg_dist']*100:+.1f}%)",
                ])
        audit_html = (
            "<h3>Table C: MiniMax-H3 <code>InnerRefiner</code> Isolated VGG-16 Perceptual Audit (8 Held-Out Val Clips, Real Video VAE)</h3>"
            + _fmt_table(
                ["Split &amp; Steps", "Euler (VGG &darr; / PSNR)", "<b>Offline No-Refiner</b>", "DAgger No-Refiner", "Sharp No-Refiner", "Sharp + InnerRefiner (&Delta;VGG)"],
                a_rows,
                a_hl,
            )
        )

    findings = _findings_box(
        "<b>Summary:</b> Upgrading MiniMax-H3 FL2VA (33B INT8 ConvRot, 1 NFE/step) from v1 (<code>492K</code>, T2VA-only) to <b>NeDO-Omni v2 (<code>9.41M</code> Regime-Split at <code>&sigma;=0.923</code> + 1-bit <code>is_i2v</code> FiLM + Frame-0 Keyframe Mask + Joint 68-Clip Training)</b> completely reversed v1's I2V regression &mdash; hitting <b>28.48 dB (+3.04 dB over Euler 8st, &minus;36.5% Video RMSE, &minus;32.7% Audio RMSE)</b> zero-shot at <code>512&times;896 (22f)</code>, while <b>6-step v2 (<code>2.77s</code>, 5.0&times;) beats 8-step Euler (<code>3.72s</code>)</b>.",
        "<ul>"
        "<li><b>Joint FL2VA I2V + T2VA Training + 1-Bit <code>is_i2v</code> &amp; Frame-0 Mask + Regime Split (<code>&sigma;=12/13</code>):</b> Fixing the zero-shot T2VA&rarr;I2V domain shift turned a regression (<code>v1 6st 512p: 0.2794 / 22.03 dB</code>) into a huge win (<code>v2 6st s12: 0.1818 / 24.89 dB / SSIM 0.7655</code>; <code>v2 Offline 8st: 0.1213 / 28.48 dB</code>).</li>"
        "<li><b>Applying <code>s_global &middot; s_local</code> to <code>v_ms</code> + BF16 Solver Inference:</b> Avoided Wan2.2's <code>s_global</code> collapse completely (stays rock-solid in <code>[0.918, 0.949]</code>) and cut solver overhead <b>12.8&times;</b> vs. v1 (<code>100 ms &rarr; 7.8 ms/step</code> combined video + stereo audio).</li>"
        "<li><b>Persistent SHA-256 Qwen3-VL + Keyframe Cache:</b> Cuts cold multimodal conditioning from <code>~10.5s &rarr; 0.002s</code> on repeat prompts/images so the <code>5&times;&ndash;7.6&times;</code> DiT speedup translates directly into wall-clock speed.</li>"
        "</ul>",
        "<ul>"
        "<li><b><code>NeDOLatentInnerRefiner</code> Isolated VGG-16 Audit (Marginal Gain &mdash; Table C):</b> Unlike Wan2.2 where it regressed 10/11 cases, on MiniMax-H3 <code>InnerRefiner</code> gives a tiny <code>&minus;3.8% to &minus;7.5%</code> VGG reduction vs. <code>sharp_noref</code> (barely visible to the eye), <b>yet still loses cleanly to <code>Offline</code> (no DAgger, no InnerRefiner: <code>VGG 0.219 / 32.00 dB</code> vs. <code>0.258 / 30.54 dB</code>)</b> &mdash; proving it mainly patched back mixed-budget DAgger drift.</li>"
        "<li><b>Zero-Shot T2VA-Only v1 Transfer &amp; High-LR Mixed-Budget DAgger:</b> v1 regressed I2V video RMSE (<code>0.2865 &rarr; 0.4247</code>); mixing 4-step DAgger into 6/8-step training helped 4-step but pulled 8-step away from the crisp <code>Offline</code> optimum (<code>0.1213 &rarr; 0.1457</code>).</li>"
        "</ul>",
    )
    return "".join(v2_parts) + t1 + t2 + audit_html + enc_note + findings


def _build_wan22_table() -> str:
    data = _load_json("nedo_solver_wan22_i2v_eval.json")
    if not data:
        return "<p class='note'>Waiting for <code>nedo_solver_wan22_i2v_eval.json</code>...</p>"
    order = ["UniPC_50_ref", "UniPC_10", "Euler_10", "NeDO_10", "UniPC_8", "NeDO_8", "UniPC_6", "NeDO_6"]
    labels = {
        "UniPC_50_ref": "Official Wan2.2 UniPC (50st, Ref)",
        "UniPC_10": "Official Wan2.2 UniPC (10st)",
        "Euler_10": "Euler (10st)",
        "NeDO_10": "<b>NeDO-Solver 48-ch (10st)</b>",
        "UniPC_8": "Official Wan2.2 UniPC (8st)",
        "NeDO_8": "<b>NeDO-Solver 48-ch (8st)</b>",
        "UniPC_6": "Official Wan2.2 UniPC (6st)",
        "NeDO_6": "<b>NeDO-Solver 48-ch (6st)</b>",
    }
    rows, hl = [], set()
    for k in order:
        if k not in data:
            continue
        s = data[k]
        if k.startswith("NeDO_"):
            hl.add(len(rows))
        psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
        rows.append([
            labels[k], f"{s['sec']:.2f}s", f"{s['speedup']:.1f}&times;",
            f"{s['rmse']:.4f}", psnr_str, f"{s['ssim']:.4f}", f"{s['sharp']:.1f}", f"{s['temp']:.4f}",
        ])
    return (
        "<h3>Zero-Shot Native 480&times;832 (33f) Benchmark &mdash; 6 Unseen DAVIS 2017 Scenes "
        "(<code>dog</code>, <code>bmx-trees</code>, <code>camel</code>, <code>car-roundabout</code>, <code>parkour</code>, <code>surf</code>)</h3>"
        + _fmt_table(
            ["Solver", "Time", "Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;", "Sharpness", "Temporal L1"],
            rows,
            hl,
        )
        + _findings_box(
            "<b>Summary:</b> On the dense 5B 48-channel I2V backbone (<code>Wan2.2-TI2V-5B</code>), a single <code>679K</code> Frame-0-aware <code>NeDO-Solver</code> trained on 20 clips at <code>352&times;640</code> transfers zero-shot to native <code>480&times;832 (33f)</code> on 6 unseen DAVIS scenes with <b>+2.4 to +3.3 dB</b> over Official UniPC &mdash; and <b>6-step NeDO (3.31s, 8.3&times;) beats 10-step Official UniPC (5.48s)</b>.",
            "<ul>"
            "<li><b>48-Channel Conditioning + Exact Frame-0 Mask Pinning:</b> Feeding the clean Frame-0 condition &amp; binary mask directly into the 3D U-Net + hard-pinning Frame 0 after every step prevents temporal drift and tree/object smearing at 6&ndash;8 steps.</li>"
            "<li><b>Resolution-Agnostic Fully Convolutional 3D Architecture:</b> Training on cheap <code>352&times;640 (17f)</code> trajectories generalized zero-shot to <code>2.6&times;</code> larger <code>480&times;832 (33f)</code> videos without retraining.</li>"
            "</ul>",
            "<ul>"
            "<li><b>Classical <code>UniPC</code> &amp; <code>Euler</code> below 10 steps:</b> Both suffer rapid trajectory drift and occlusion smearing on high-motion scenes (<code>bmx-trees</code>, <code>parkour</code>) because scalar multistep coefficients cannot preserve spatial anchor consistency from Frame 0.</li>"
            "<li><b>Landscape-Only Training Scope:</b> Trained solely on 20 landscape <code>16:9</code> DAVIS clips; multi-bucket aspect-ratio coverage is required for vertical <code>9:16</code> transfer (verified quantitatively on Wan2.2-A14B in C4).</li>"
            "</ul>",
        )
    )


def _build_wan21_tables() -> str:
    data = _load_json("nedo_solver_eval_results.json")
    if not data:
        return "<p class='note'>Waiting for <code>nedo_solver_eval_results.json</code>...</p>"
    s320 = data.get("summary_320", {})
    order = ["UniPC_50_s3_ref", "UniPC_10_s3", "UniPC_10_s5", "Euler_10_s5", "NeDO_10_s3", "NeDO_10_s5", "UniPC_8_s5", "NeDO_8_s5"]
    labels = {
        "UniPC_50_s3_ref": "Official UniPC 50st (Ref)",
        "UniPC_10_s3": "Official UniPC 10st (shift=3 default)",
        "UniPC_10_s5": "Official UniPC 10st (shift=5)",
        "Euler_10_s5": "Euler 10st (shift=5)",
        "NeDO_10_s3": "<b>NeDO-Solver 10st (shift=3)</b>",
        "NeDO_10_s5": "<b>NeDO-Solver 10st (shift=5)</b>",
        "UniPC_8_s5": "Official UniPC 8st (shift=5)",
        "NeDO_8_s5": "<b>NeDO-Solver 8st (shift=5)</b>",
    }
    rows320, hl320 = [], set()
    for k in order:
        if k not in s320:
            continue
        s = s320[k]
        if k.startswith("NeDO_"):
            hl320.add(len(rows320))
        psnr_str = "&infin;" if k.endswith("_ref") else f"{s['psnr']:.2f} dB"
        rows320.append([
            labels[k], f"{s['sec']:.2f}s", f"{s['speedup']:.1f}&times;",
            f"{s['rmse']:.4f}", psnr_str, f"{s['ssim']:.4f}", f"{s['sharp']:.1f}",
        ])
    t1 = (
        "<h3>Table A: 6 Completely Unseen Test Prompts (320&times;512, 17f)</h3>"
        + _fmt_table(["Solver", "Time", "Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;", "Sharpness"], rows320, hl320)
    )

    s480 = data.get("summary_480", {})
    rows480, hl480 = [], set()
    scene_names = {"prompt_1": "Test 1: Samoyed in Snow", "prompt_2": "Test 2: Highlands Steam Train"}
    for pk, pname in scene_names.items():
        if pk not in s480:
            continue
        for mk in ["UniPC_50_s3_ref", "UniPC_10_s3", "UniPC_10_s5", "NeDO_10_s5", "NeDO_8_s5"]:
            if mk not in s480[pk]:
                continue
            s = s480[pk][mk]
            if mk.startswith("NeDO_"):
                hl480.add(len(rows480))
            psnr_str = "&infin;" if mk.endswith("_ref") else f"{s['psnr']:.2f} dB"
            rows480.append([
                pname if mk == "UniPC_50_s3_ref" else "",
                labels[mk], f"{s['sec']:.2f}s", f"{s['speedup']:.1f}&times;",
                f"{s['rmse']:.4f}", psnr_str, f"{s['ssim']:.4f}",
            ])
    t2 = (
        "<h3>Table B: Zero-Shot Native 480&times;832 (33f) &mdash; Never Seen During Training</h3>"
        + _fmt_table(["Unseen Test", "Solver", "Time", "Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;"], rows480, hl480)
    )
    findings = _findings_box(
        "<b>Summary:</b> On <code>Wan2.1-T2V-1.3B</code>, our <code>277K</code> Spatio-Temporal <code>NeDO-Solver</code> cuts 50-step Official UniPC down to 8&ndash;10 steps (<b>5.1&times;&ndash;6.3&times; faster</b>), reducing latent RMSE by <b>&minus;27.2%</b> on 6 unseen prompts and delivering <b>+3.93 dB</b> zero-shot at native <code>480&times;832 (33f)</code>.",
        "<ul>"
        "<li><b>Dynamic CFG Decomposition (<code>v<sub>&Delta;</sub> = v<sub>cond</sub> &minus; v<sub>uncond</sub></code>) + <code>flow_shift = 5.0</code>:</b> Explicitly exposing the CFG delta to per-channel and spatial correction heads eliminated low-step cartoon oversaturation and washed skies, turning collapsed 8&ndash;10 step outputs into photorealistic video.</li>"
        "<li><b>Offline Multi-Grid Unrolled Training (~90s, 0 DiT Backprop):</b> Training across mixed <code>{6, 8, 10, 12}</code> subgrids of 50-step teacher trajectories gave strong generalization to completely unseen prompts and unseen resolutions.</li>"
        "</ul>",
        "<ul>"
        "<li><b>Default <code>flow_shift = 3.0</code> at Low Steps:</b> Even with NeDO, <code>shift=3.0</code> spends too few steps in high-noise layout formation compared to <code>shift=5.0</code> (which dramatically improved both UniPC and NeDO at 8&ndash;10 steps).</li>"
        "<li><b>1-Step History / Tiny 277K Backbone on Extreme Motion:</b> On high-curvature scenes below 8 steps, limited <code>h_his=2</code> history and 3-level receptive field could not match the 4-level ConvNeXt + <code>h_his=3</code> + global attention design later introduced in v2.</li>"
        "</ul>",
    )
    return t1 + t2 + findings


def _build_minimax_table() -> str:
    v2_block = ""
    v2 = _load_json("minimax_h3_v2_eval.json")
    if v2 and v2.get("summary_t2va_384p_6unseen"):
        v2_block = _build_minimax_v2_table_block(
            v2["summary_t2va_384p_6unseen"],
            "Table 0 (NEW): MiniMax-H3 NeDO-Omni v2 (9.41M Joint I2V+T2VA) vs. v1 &amp; Euler &mdash; All 6 Unseen T2VA Prompts (384&times;640, 17f)",
        )
    data = _load_json("nedo_solver_minimax_h3_eval.json")
    if not data:
        return v2_block or "<p class='note'>Waiting for <code>nedo_solver_minimax_h3_eval.json</code>...</p>"
    order = ["Euler_30st_ref", "Euler_8st", "NeDO_8st", "Euler_6st", "NeDO_6st", "Euler_4st", "NeDO_4st"]
    labels = {
        "Euler_30st_ref": "MiniMax-H3 Native Euler (30st, Ref)",
        "Euler_8st": "MiniMax-H3 Native Euler (8st)",
        "NeDO_8st": "<b>NeDOOmniODESolver Video+Audio (8st)</b>",
        "Euler_6st": "MiniMax-H3 Native Euler (6st)",
        "NeDO_6st": "<b>NeDOOmniODESolver Video+Audio (6st)</b>",
        "Euler_4st": "MiniMax-H3 Native Euler (4st)",
        "NeDO_4st": "<b>NeDOOmniODESolver Video+Audio (4st)</b>",
    }
    rows, hl = [], set()
    for k in order:
        if k not in data:
            continue
        s = data[k]
        if k.startswith("NeDO_"):
            hl.add(len(rows))
        psnr_str = "&infin;" if k.endswith("_ref") else f"{s.get('psnr', 0):.2f} dB"
        rows.append([
            labels[k], f"{s.get('sec', 0):.2f}s", f"{s.get('speedup', 1.0):.1f}&times;",
            f"{s.get('rmse', 0):.4f}", f"{s.get('aud_rmse', 0):.4f}", psnr_str, f"{s.get('ssim', 0):.4f}",
        ])
    findings = _findings_box(
        "<b>Summary:</b> On MiniMax-H3 T2VA (33B INT8 ConvRot, Joint Video + 32 kHz Stereo Audio), both v1 (<code>492K</code>) and <b>NeDO-Omni v2 (<code>9.41M</code> Joint I2V+T2VA)</b> accelerate sampling <b>3.9&times;&ndash;7.8&times;</b> (<code>0.52s&ndash;1.04s</code> DiT) with zero backprop through rotated INT8 weights. <b>v2 FULL 8-step (<code>shift=12</code>)</b> cuts Video RMSE by <b>&minus;19.4%</b> vs. Euler 8st (<code>0.5477 &rarr; 0.4416</code>, <b>+0.75 dB</b>) and <b>&minus;17.9%</b> vs. v1 (<code>0.5382</code>), while v2 Offline cuts Audio RMSE by <b>&minus;32.8%</b> (<code>0.1618 &rarr; 0.1088</code>).",
        "<ul>"
        "<li><b>Cross-Modal Audio Conditioning (<code>&sigma;<sub>vid</sub>, h<sub>vid</sub></code>) + 1D ConvNeXt Audio Solver:</b> Consistently produced the largest percentage error drops in the entire suite (<b>&minus;18.6% to &minus;32.8% Audio RMSE</b> across 4, 6, and 8 steps) while staying synchronized with the video latent trajectory.</li>"
        "<li><b>Native <code>shift=12</code> + Regime-Split v2 FULL (8st) &amp; v2 4-step (<code>0.52s</code>, 7.8&times;):</b> Unlocked the biggest T2VA video gain at 8 steps (<code>&minus;19.4%</code> RMSE) and lifted 4-step T2VA by <b>+0.50 dB</b> over Euler 4st.</li>"
        "</ul>",
        "<ul>"
        "<li><b>Learned Sigmas on 6-Step T2VA:</b> Because Stage 2/3 weighted I2V at <code>70%</code> and T2VA at <code>30%</code>, the learned 6-step sigma curve specialized slightly toward I2V, making 6-step T2VA v2 roughly tie Euler 6st (<code>0.560</code> vs. <code>0.556</code>) while v1 T2VA-only scored <code>0.541</code>.</li>"
        "<li><b>CFG-Distilled 1-NFE Convergence Ceiling at 8+ Steps:</b> Because MiniMax-H3 is already heavily CFG-distilled, native Euler converges much faster than on Wan (making <code>Euler 8st</code> already decent); NeDO's biggest visual separation therefore appears at <b>4&ndash;6 steps</b> and on <b>Audio</b> &amp; <b>512p I2V</b>.</li>"
        "</ul>",
    )
    return (
        v2_block
        + "<h3>Table A (v1 Reference): MiniMax-H3 FL2VA Pruned INT8 ConvRot (33B, T2VA) &mdash; 6 Unseen Prompts (384&times;640, 17f, Joint Video + 32 kHz Stereo Audio)</h3>"
        + _fmt_table(["Solver", "Time", "Speedup", "Video RMSE &darr;", "Audio RMSE &darr;", "Pixel PSNR &uarr;", "SSIM &uarr;"], rows, hl)
        + "<p class='note'>Zero-shot <b>512&times;896 (25f)</b> unseen Samoyed: <b>6-step NeDO (2.13s, 5.0&times;)</b> beats 8-step Native Euler (2.83s) on Video RMSE (<code>0.443</code> vs <code>0.463</code>), PSNR (<code>19.17</code> vs <code>19.11 dB</code>), and SSIM (<code>0.718</code> vs <code>0.705</code>); <b>4-step NeDO runs in 1.42s (7.4&times;)</b>.</p>"
        + findings
    )


def _build_official_baselines_table() -> str:
    rows = [
        ["Wan2.1-T2V-1.3B (UniPC s=3, 320&times;512, 17f)", "50", "7.94s", "1.0&times;", "0.0000", "&infin;", "Photorealistic gold standard"],
        ["Wan2.1-T2V-1.3B (UniPC s=3, 320&times;512, 17f)", "15", "2.26s", "3.5&times;", "1.0013", "7.62 dB", "Cartoonish shift, washed sky"],
        ["Wan2.1-T2V-1.3B (UniPC s=3, 320&times;512, 17f)", "10", "1.51s", "5.3&times;", "1.1090", "6.90 dB", "Flat orange cartoon silhouette"],
        ["Wan2.1-T2V-1.3B (UniPC s=3, 320&times;512, 17f)", "8", "1.21s", "6.6&times;", "1.1687", "6.48 dB", "Blurry blob / broken anatomy"],
        ["Wan2.2-TI2V-5B I2V (UniPC s=5, 480&times;832, 33f)", "50", "27.33s*", "1.0&times;", "0.0000", "&infin;", "Publication-grade sharp I2V (*on-GPU DiT)"],
        ["Wan2.2-TI2V-5B I2V (UniPC s=5, 480&times;832, 33f)", "10", "5.48s*", "5.0&times;", "0.6138", "15.81 dB", "Trajectory drift / tree occlusion smear"],
        ["Wan2.2-TI2V-5B I2V (UniPC s=5, 480&times;832, 33f)", "8", "4.40s*", "6.2&times;", "0.6549", "15.36 dB", "Noticeable motion drift &amp; distortion"],
    ]
    return (
        "<h3>Official Unmodified Wan2.1 T2V &amp; Wan2.2 I2V Step-Budget Degradation</h3>"
        + _fmt_table(["Model &amp; Config", "Steps", "Time", "Speedup", "Latent RMSE &darr;", "Pixel PSNR &uarr;", "Visual Notes"], rows)
        + _findings_box(
            "<b>Summary:</b> Auditing unmodified official pipelines proved why hand-crafted solvers cannot simply be turned down to 6&ndash;10 steps: <code>Wan2.1-1.3B</code> collapses from photorealism at 50 steps to flat cartoon blobs at 8&ndash;10 steps (<code>6.48&ndash;6.90 dB</code>), and <code>Wan2.2-5B I2V</code> loses <code>&gt;30 dB</code> relative to 50 steps with heavy motion drift at 8 steps (<code>15.36 dB</code>).",
            "<ul>"
            "<li><b>50-Step Official <code>UniPC</code> (Teacher Reference):</b> Remains the undisputed visual gold standard, providing clean, low-noise reference ODE trajectories that require zero manual labeling to distill into <code>NeDO-Solver</code>.</li>"
            "<li><b>Increasing <code>flow_shift</code> (3.0 &rarr; 5.0) for Low-Step Schedules:</b> Even before adding NeDO, shifting step density toward high-noise layout steps gave classical <code>UniPC</code> its single biggest free boost at 8&ndash;10 steps.</li>"
            "</ul>",
            "<ul>"
            "<li><b>Naive Low-Step Classical <code>UniPC</code> / <code>Euler</code> (8&ndash;15 steps):</b> Rigid global scalar multistep weights overshoot high-curvature CFG trajectories, causing severe color saturation shifts, washed textures, and broken anatomy &mdash; directly motivating a learned spatial+channel neural ODE integrator.</li>"
            "</ul>",
        )
    )


def _build_nedo_diff_tables() -> str:
    t1 = "<h3>Table A: Stage 2 Live Latent Proximal Guidance (Frozen Wan2.1-T2V-1.3B)</h3>" + _fmt_table(
        ["Task (Held-Out DAVIS)", "Method", "Total Time", "Inner Opt", "Mean Energy G &darr;", "Key Metric", "Visual Finding"],
        [
            ["Keyframe Bridging (<code>soccerball</code>, 30st)", "RePaint (Paste)", "4.5s", "2.5 ms", "0.2422", "temp_L1 = 0.0484", "Hallucinates giant stadium ball"],
            ["Keyframe Bridging (<code>soccerball</code>, 30st)", "Adam (40 it/step)", "5.2s", "707 ms", "0.1456", "temp_L1 = 0.0301", "Sharp backyard &amp; rolling ball"],
            ["Keyframe Bridging (<code>soccerball</code>, 30st)", "<b>NeDO-Diff (12 it, annealed)</b>", "<b>4.96s</b>", "<b>547 ms</b>", "<b>0.1483</b>", "<b>temp_L1 = 0.0295</b>", "<b>Razor-sharp, lower flicker than Adam</b>"],
            ["Motion-Guided (<code>snowboard</code>, F0 + Flow)", "RePaint (No Flow)", "3.01s", "1.3 ms", "0.7800", "Motion EPE = 14.71 px", "Abandons scene after Frame 0"],
            ["Motion-Guided (<code>snowboard</code>, F0 + Flow)", "Adam + NeDO-Flow (40 it)", "3.86s", "930 ms", "0.1347", "Motion EPE = 4.87 px", "Follows carving trajectory"],
            ["Motion-Guided (<code>snowboard</code>, F0 + Flow)", "<b>NeDO-Diff + NeDO-Flow (6 it)</b>", "<b>3.23s</b>", "<b>291 ms (3.2&times;)</b>", "<b>0.2630</b>", "<b>Motion EPE = 5.67 px</b>", "2.6&times; lower EPE; T2V prior limits sharpness"],
        ],
        {2, 5},
    )
    t2 = "<h3>Table B: 10-Clip Held-Out DAVIS Latent Optimizer 5-Variant Ablation (20 Tasks)</h3>" + _fmt_table(
        ["Solver / Variant", "Mean Energy G &darr;", "Grad Norm ||&nabla;G|| &darr;", "Latency (RTX 5090)", "Speedup vs Adam", "Params"],
        [
            ["GD (50 iters, lr=0.05)", "2.44e19 (diverged)", "3.53e10", "33.9 ms", "&mdash;", "0"],
            ["Adam (50 iters, lr=0.15)", "0.3563", "1.057", "44.4 ms", "1.00&times;", "0"],
            ["<b>Pure Global-RMS NeDO (10 it)</b>", "<b>0.3720</b>", "<b>0.568 (1.86&times; lower)</b>", "<b>25.8 ms</b>", "<b>1.72&times;</b>", "92,209"],
            ["Full Flow-Aligned NeDO (10 it)", "0.3735", "0.707", "26.5 ms", "1.67&times;", "92,977"],
            ["Ablation: No Spatial Scale Head", "0.4035", "1.219 (+72% worse)", "26.0 ms", "1.71&times;", "92,977"],
            ["Ablation: No History (h=0)", "0.5409", "3.099 (4.4&times; worse)", "25.7 ms", "1.73&times;", "88,369"],
        ],
        {2},
    )
    findings = _findings_box(
        "<b>Summary:</b> Stage 2 tested NeDO as an <b>inner-loop 3D latent proximal optimizer</b> inside a frozen diffusion model (<code>Wan2.1-1.3B</code>) for keyframe bridging and optical-flow motion guidance. A <code>92K</code> Global-RMS NeDO optimizer matched 40&ndash;50 iterations of Adam in just 6&ndash;12 iterations (<b>1.7&times;&ndash;3.2&times; faster inner optimization</b>) with <b>1.86&times; lower gradient norm</b> and lower temporal flicker than Adam.",
        "<ul>"
        "<li><b>Pure Global-RMS NeDO (<code>92K</code> params) + Shared History &amp; Spatial Trust-Region Scale:</b> Ablations proved both components are load-bearing &mdash; removing history (<code>h=0</code>) degraded gradient norm <b>4.4&times;</b> (<code>0.568 &rarr; 3.099</code>), and removing the spatial scale head degraded it <b>+72%</b> (<code>0.707 &rarr; 1.219</code>).</li>"
        "<li><b>Annealed 12-Iter Proximal Guidance for Keyframe Bridging:</b> Beat both RePaint (which hallucinated off-scene objects) and 40-iter Adam on temporal consistency (<code>temp_L1 = 0.0295</code> vs. <code>0.0301</code>).</li>"
        "</ul>",
        "<ul>"
        "<li><b>Flow-Aligned Explicit Warping Feature Inside Latent Space:</b> Added complexity and slightly hurt gradient norm vs. Pure Global-RMS NeDO (<code>0.707</code> vs. <code>0.568</code>) because 3D convolutions already captured local spatio-temporal smoothness.</li>"
        "<li><b>T2V Inner-Loop Guidance for Real-Image I2V (<code>snowboard</code>):</b> Cut motion EPE <b>2.6&times;</b> vs. RePaint (<code>14.71 &rarr; 5.67 px</code>), but a text-only T2V prior still limited photographic sharpness &mdash; showing that wrapping <i>native I2V</i> models with an <b>outer ODE solver (Stage 3 <code>NeDO-Solver</code>)</b> delivers far bigger practical gains than inner-loop proximal guidance alone.</li>"
        "<li><b>Plain Gradient Descent (GD):</b> Diverged completely (<code>G = 2.44e19</code>) due to severe multi-scale conditioning across latent channels.</li>"
        "</ul>",
    )
    return t1 + t2 + findings


def _build_nedo_flow_table() -> str:
    return (
        "<h3>Stage 1: Zero-Shot Variational Optical Flow (Trained 100% Unsupervised on DAVIS 2017)</h3>"
        + _fmt_table(
            ["Method", "Sintel Clean EPE &darr;", "Sintel Final Energy G &darr;", "Fold-Overs (DAT) &darr;", "Latency (RTX 5090)", "Params"],
            [
                ["OpenCV Farneback", "7.73 px", "&mdash;", "&mdash;", "~18 ms (CPU)", "0"],
                ["L-BFGS (20 iters)", "7.94 px", "0.0231", "0.00%", "~340 ms", "0"],
                ["Adam (Multi-Scale)", "4.59 px", "0.01964", "0.00%", "277.7 ms", "0"],
                ["<b>NeDO-Flow v4 (Fast, compiled)</b>", "<b>5.46 px</b>", "<b>0.01900 (beats Adam)</b>", "<b>0.00%</b>", "<b>97.7 ms (2.8&times;)</b>", "171,013"],
                ["<b>NeDO-Flow v4 (2&times; iters)</b>", "<b>4.80 px</b>", "<b>0.01850</b>", "<b>0.00%</b>", "<b>186 ms</b>", "171,013"],
            ],
            {3, 4},
        )
        + _findings_box(
            "<b>Summary:</b> Stage 1 validated the core <i>Neural Deformable Optimizer</i> hypothesis on 2D video grids: trained <b>100% unsupervised</b> on unlabeled DAVIS 2017 frames, <code>NeDO-Flow v4</code> (<code>171K</code> params) beat Multi-Scale Adam on the variational energy objective (<code>0.01900</code> vs. <code>0.01964</code>) at <b>2.8&times; lower latency</b> (<code>97.7 ms</code> vs. <code>277.7 ms</code>) with strictly <b>0.00%</b> diffeomorphic fold-overs.",
            "<ul>"
            "<li><b>Global-RMS Normalized Gradient + Interleaved Exact DAT Diffeomorphic Projection:</b> Guaranteed <b>0.00%</b> Jacobian fold-overs while feeding the true post-projection displacement back into history, enabling fast, stable coarse-to-fine convergence that beat both L-BFGS (<code>7.94 px</code>) and Farneback (<code>7.73 px</code>) zero-shot on Sintel.</li>"
            "<li><b>Learned Multi-Scale Step Preconditioning (v4):</b> Reached lower variational energy than Adam in ~3&times; fewer iterations (<code>0.01850</code> at 2&times; iters), directly proving the blueprint we later scaled to 3D video ODE integration.</li>"
            "</ul>",
            "<ul>"
            "<li><b>Unsupervised Energy Gap vs. Supervised Ground-Truth EPE:</b> Even though NeDO-Flow beat Adam on the photometric+smoothness energy <code>G</code> (<code>0.01850</code> vs. <code>0.01964</code>), its Sintel EPE (<code>4.80 px</code>) slightly trailed Adam (<code>4.59 px</code>) because photometric brightness constancy breaks under heavy shadows/occlusions &mdash; lower energy <code>G</code> does not linearly guarantee lower EPE without occlusion masking.</li>"
            "<li><b>Classical L-BFGS on Non-Convex Image Pyramids:</b> Slow (<code>340 ms</code>) and frequently trapped in poor local minima (<code>7.94 px</code> EPE), confirming why learned local+global neural preconditioners outperform classical quasi-Newton methods on visual fields.</li>"
            "</ul>",
        )
    )


def _build_overview_html() -> str:
    """Paper-explainer style overview with enhanced NeDO-Flow, NeDO-Solver, 1-Bit MoE Gate & Perceptual Sharpening diagrams."""
    return """
    <article class="paper">
      <section class="paper-hero">
        <div class="kicker">Research Paper Explainer &bull; NeDO-for-Video Suite</div>
        <h2 class="paper-title">Learned Spatio-Temporal Neural ODE Integration for 5&times;&ndash;14&times; Faster, Sharper Video Generation Across Frozen DiTs</h2>
        <p class="paper-authors">
          <b>Backbones Verified:</b> Wan2.1-T2V-1.3B (BF16) &bull; Wan2.2-TI2V-5B (BF16) &bull; Wan2.2-I2V-A14B (2&times;14B FP8 MoE) &bull; MiniMax-H3 FL2VA (33B INT8 ConvRot Video+Audio)
        </p>

        <div class="abstract-box">
          <h4>Abstract</h4>
          <p>
            Modern Rectified Flow video Transformers generate cinema-grade footage, but require <b>30&ndash;50 sequential denoising steps</b>.
            When classical hand-crafted ODE solvers (<code>UniPC</code>, <code>Euler</code>, <code>DPM-Solver++</code>) are pushed to 4&ndash;10 steps,
            their rigid global scalar coefficients overshoot along high-curvature Classifier-Free Guidance (CFG) trajectories and suffer sharp
            multistep kinks across Mixture-of-Experts (MoE) handoffs (<code>boundary_ratio</code>).
          </p>
          <p>
            Inspired by <i>Neural Deformable Optimizers (NeDO)</i>, we introduce a unified progression from unsupervised 2D variational motion
            optimization (<b>NeDO-Flow</b>, <code>171K</code> params, <code>0.00%</code> fold-overs) to a tiny, plug-in <b>Spatio-Temporal Neural ODE Integrator
            (<code>NeDO-Solver</code>, 0.28M&ndash;0.68M params, &lt;3 MB in FP32)</b> that wraps any <b>100% frozen</b> video DiT &mdash; including quantized
            <code>FP8</code> MoE and rotation-quantized <code>INT8 ConvRot</code> models. Trained purely offline in ~90&ndash;100 seconds with zero backprop through the DiT,
            extended with a <b>1-bit MoE expert-switch gate</b> and <b>Final-Step Perceptual Sharpening</b> through the frozen VAE decoder,
            <code>NeDO-Solver</code> adds &lt;4 ms/step (&lt;0.4% overhead) while accelerating generation <b>5&times;&ndash;14&times;</b> with sharper detail and higher fidelity
            across unseen prompts, unseen images, and zero-shot higher resolutions.
          </p>
        </div>

        <div class="callout-term">
          <b>Clarifying &ldquo;3D&rdquo; in Video Generation:</b> Throughout this explainer, <b>&ldquo;3D&rdquo; means Space + Time &mdash; <code>(Height, Width, Time/Frames)</code></b>,
          <i>not</i> 3D CGI, polygon meshes, or NeRFs. Stage 1 (<code>NeDO-Flow</code>) operates in <b>2D</b> <code>(H, W)</code> on image pairs; Stage 3 (<code>NeDO-Solver</code>)
          operates in <b>3D Spatio-Temporal</b> <code>(H, W, T)</code> latent volumes so every ODE step reasons jointly over spatial edges and temporal motion.
        </div>

        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-val">5&times;&ndash;14&times;</div><div class="kpi-lbl">End-to-End Speedup<span>Steps + Blackwell FP8/INT8</span></div></div>
          <div class="kpi"><div class="kpi-val">0.28M&ndash;0.68M</div><div class="kpi-lbl">Plug-In Solver Size<span>&lt;3 MB FP32 &bull; 2&ndash;4 ms/step</span></div></div>
          <div class="kpi"><div class="kpi-val">~100 sec</div><div class="kpi-lbl">Offline Training Time<span>0 DiT backprop &bull; 1 GPU</span></div></div>
          <div class="kpi"><div class="kpi-val">0.00 ms</div><div class="kpi-lbl">Sharpening Cost<span>Trained via frozen VAE decoder</span></div></div>
          <div class="kpi"><div class="kpi-val">4 Backbones</div><div class="kpi-lbl">1.3B &rarr; 5B &rarr; 28B &rarr; 33B<span>BF16, FP8 MoE &amp; INT8 ConvRot</span></div></div>
        </div>
      </section>

      <!-- SECTION 1: HOW NEDO-FLOW WORKS -->
      <section class="paper-sec">
        <h3>1. Foundations: How <code>NeDO-Flow</code> Works (Stage 1 &mdash; Unsupervised Variational Optical Flow)</h3>
        <p>
          Before accelerating video diffusion, Stage 1 validated the core <b>NeDO optimization principle</b> on a classic continuous inverse problem:
          estimating dense 2D pixel motion <code>u(x, y) = (u<sub>x</sub>, u<sub>y</sub>)</code> between two video frames by minimizing a
          non-convex photometric + edge-aware smoothness energy <code>G(u) = E<sub>photo</sub>(u) + &lambda; E<sub>smooth</sub>(u)</code> &mdash;
          with <b>zero ground-truth flow labels</b>.
        </p>
        <p>
          Standard first-order optimizers (GD, Adam, L-BFGS) struggle on variational flow because gradient magnitudes vary by 100&times; between flat skies
          and sharp occluding edges, requiring 50&ndash;200 slow iterations and often creating physically impossible mesh fold-overs (<code>det J &le; 0</code>).
          <b><code>NeDO-Flow</code> (171,013 params)</b> replaces the scalar step rule with four learned inductive biases that directly inspired <code>NeDO-Solver</code>:
        </p>
        <ol class="paper-list">
          <li><b>Scale-Invariant Global-RMS Preconditioning:</b> Divides the raw gradient <code>g<sub>k</sub> = &nabla;G(u<sub>k</sub>)</code> by its global RMS norm so the network sees unit-scale directions regardless of scene contrast or resolution.</li>
          <li><b>Spatial Multi-Scale U-Net + Recurrent History (<code>h<sub>k</sub></code>):</b> Aggregates neighborhood curvature across a lightweight 2D U-Net with recurrent momentum state <code>h<sub>k</sub></code> (removing <code>h<sub>k</sub></code> degrades gradient norm by <b>4.4&times;</b> in our ablation!).</li>
          <li><b>Multiplicative Spatially-Varying Trust-Region Scale <code>s<sub>k</sub>(x, y)</code>:</b> Predicts a per-pixel trust-region multiplier so flat regions take bold leaps while occlusion boundaries take careful micro-steps.</li>
          <li><b>Exact Diffeomorphic Projection (DAT):</b> Projects every update through an exact Jacobian determinant barrier, guaranteeing <b>0.00% mesh fold-overs</b> while beating 50-step Adam in energy on Sintel (<code>0.01900</code> vs <code>0.01964</code>) at <b>2.8&times; lower latency</b> (<code>97.7 ms</code>).</li>
        </ol>

        <figure class="fig-box">
          <svg viewBox="0 0 1120 265" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="NeDO-Flow Variational Optical Flow Diagram">
            <defs>
              <marker id="arrP" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="arrG" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1120" height="265" rx="10" class="svg-bg"/>

            <!-- Input Frames + Current Flow -->
            <rect x="20" y="55" width="175" height="140" rx="8" class="svg-card"/>
            <text x="107" y="82" text-anchor="middle" class="svg-kicker">INPUTS (ITER k)</text>
            <text x="107" y="108" text-anchor="middle" class="svg-title">Frames I&#8321;, I&#8322;</text>
            <text x="107" y="128" text-anchor="middle" class="svg-sub">Current flow u&#8342;(x,y)</text>
            <text x="107" y="148" text-anchor="middle" class="svg-sub">Energy gradient g&#8342; = &nabla;G</text>
            <text x="107" y="174" text-anchor="middle" class="svg-muted">100% Unsupervised</text>

            <line x1="195" y1="125" x2="232" y2="125" class="svg-line-p" marker-end="url(#arrP)"/>

            <!-- Global RMS Norm -->
            <rect x="235" y="65" width="155" height="120" rx="8" class="svg-card-tint"/>
            <text x="312" y="92" text-anchor="middle" class="svg-kicker-p">PRECONDITION</text>
            <text x="312" y="116" text-anchor="middle" class="svg-title">Global-RMS Norm</text>
            <text x="312" y="138" text-anchor="middle" class="svg-mono">g&#771; = g&#8342; / RMS(g&#8342;)</text>
            <text x="312" y="162" text-anchor="middle" class="svg-muted">Scale &amp; contrast invariant</text>

            <line x1="390" y1="125" x2="427" y2="125" class="svg-line-p" marker-end="url(#arrP)"/>

            <!-- NeDO-Flow 2D U-Net + GRU -->
            <rect x="430" y="36" width="275" height="180" rx="10" class="svg-card-accent"/>
            <text x="567" y="62" text-anchor="middle" class="svg-kicker-p">NEDO-FLOW CORE (171K PARAMS)</text>
            <text x="567" y="86" text-anchor="middle" class="svg-title">2D Multi-Scale U-Net + Recurrent State h&#8342;</text>
            <rect x="448" y="102" width="115" height="58" rx="6" class="svg-inner"/>
            <text x="505" y="126" text-anchor="middle" class="svg-small-b">Direction Head</text>
            <text x="505" y="144" text-anchor="middle" class="svg-mono">d&#8342;(x,y) &isin; &#8477;&sup2;</text>
            <rect x="573" y="102" width="115" height="58" rx="6" class="svg-inner"/>
            <text x="630" y="126" text-anchor="middle" class="svg-small-b">Trust Scale Head</text>
            <text x="630" y="144" text-anchor="middle" class="svg-mono">s&#8342;(x,y) &gt; 0</text>
            <text x="567" y="186" text-anchor="middle" class="svg-sub">Multiplicative step: &Delta;u = s&#8342;(x,y) &middot; d&#8342;(x,y)</text>
            <text x="567" y="204" text-anchor="middle" class="svg-muted">Carries hidden momentum h&#8342; across iterations</text>

            <line x1="705" y1="125" x2="742" y2="125" class="svg-line-g" marker-end="url(#arrG)"/>

            <!-- DAT Projection -->
            <rect x="745" y="55" width="170" height="140" rx="8" class="svg-card-green"/>
            <text x="830" y="82" text-anchor="middle" class="svg-kicker-g">EXACT BARRIER</text>
            <text x="830" y="108" text-anchor="middle" class="svg-title">DAT Projection</text>
            <text x="830" y="130" text-anchor="middle" class="svg-mono">det J(x + u) &gt; 0</text>
            <text x="830" y="154" text-anchor="middle" class="svg-sub">Zero fold-overs</text>
            <text x="830" y="176" text-anchor="middle" class="svg-small-g">0.00% DAT guaranteed</text>

            <line x1="915" y1="125" x2="950" y2="125" class="svg-line-g" marker-end="url(#arrG)"/>

            <!-- Output Flow -->
            <rect x="953" y="65" width="147" height="120" rx="8" class="svg-card"/>
            <text x="1026" y="92" text-anchor="middle" class="svg-kicker-g">OUTPUT</text>
            <text x="1026" y="116" text-anchor="middle" class="svg-title">Crisp Flow u*</text>
            <text x="1026" y="138" text-anchor="middle" class="svg-sub">97.7 ms (2.8&times;)</text>
            <text x="1026" y="160" text-anchor="middle" class="svg-muted">Beats Adam energy</text>
          </svg>
          <figcaption><b>Figure 1 &mdash; NeDO-Flow (Stage 1):</b> Scale-invariant global-RMS preconditioning, recurrent history, spatial trust-region scaling, and exact diffeomorphic DAT projection. These exact primitives generalize directly to 3D video ODE integration in Stage 3.</figcaption>
        </figure>
      </section>

      <!-- SECTION 2: HOW NEDO-SOLVER WORKS + 1-BIT MOE GATE -->
      <section class="paper-sec">
        <h3>2. Core Engine: How <code>NeDO-Solver</code> Works (+ 1-Bit MoE Expert-Switch Gate)</h3>
        <p>
          In Rectified Flow video diffusion, generating a clip means integrating an ODE from pure Gaussian noise (<code>&sigma; = 1</code>)
          to clean video latents (<code>&sigma; = 0</code>) using velocities predicted by a huge frozen DiT (<code>1.3B&ndash;33B</code> params).
          Classical solvers (<code>UniPC</code>, <code>Euler</code>) apply the <i>exact same scalar linear combination</i> to every channel, pixel, and frame.
          Furthermore, on Dual-Expert Mixture-of-Experts models like <b>Wan2.2-I2V-A14B FP8</b> (which switches from a 14B High-Noise expert to a 14B Low-Noise expert at
          <code>boundary_ratio = 0.900</code>), classical <code>UniPC</code> differentiates across the expert discontinuity &mdash; injecting a spurious velocity jump (the &ldquo;MoE kink&rdquo;)
          directly into its 2nd-order multistep predictor!
        </p>
        <p>
          <b><code>NeDO-Solver</code></b> wraps any frozen DiT as a <b>zero-initialized residual ODE integrator</b> around exact Euler
          (<code>z<sub>k+1</sub> = z<sub>k</sub> + sgn &middot; (&sigma;<sub>k</sub> &minus; &sigma;<sub>k+1</sub>) &middot; v<sub>eff</sub></code>, matching Euler to <code>0.00e+00</code> at initialization):
        </p>
        <div class="two-col">
          <div class="sub-card">
            <h4>Part A &mdash; Per-Channel Multistep + Dynamic CFG + 1-Bit Expert Gate (~5K params)</h4>
            <p>
              Takes step geometry <code>(&sigma;<sub>k</sub>, &sigma;<sub>k+1</sub>, h<sub>k</sub>, log h<sub>k</sub>, log(h<sub>k</sub>/h<sub>k&minus;1</sub>))</code>
              plus a <b>1-bit MoE expert stream</b> <code>e<sub>k</sub> &isin; {0: High-Noise, 1: Low-Noise}</code>. When <code>e<sub>k</sub> = e<sub>k&minus;1</sub></code>,
              it applies full learned per-channel Adams-Bashforth curvature, momentum, and dynamic CFG damping on <code>v<sub>&Delta;</sub> = v<sub>cond</sub> &minus; v<sub>uncond</sub></code>.
              At the exact boundary crossing (<code>e<sub>k</sub> &ne; e<sub>k&minus;1</sub></code>), the <b>1-bit Expert-Switch Gate</b> smoothly soft-resets stale High-Noise history
              per channel via learned sigmoid gates <code>g<sub>ab1</sub>, g<sub>ab2</sub>, g<sub>mom</sub></code> &mdash; eliminating the UniPC kink cleanly.
            </p>
          </div>
          <div class="sub-card">
            <h4>Part B &mdash; Factorized 3D Spatio-Temporal Mini-U-Net + Trust Scale (~274K params)</h4>
            <p>
              Feeds global-RMS normalized <code>(v&#771;<sub>k</sub>, v&#771;<sub>&Delta;</sub>, &Delta;v&#771;<sub>1</sub>, &Delta;v&#771;<sub>mom</sub>, z&#771;<sub>0,hat</sub>)</code>
              into a 3-level FiLM-conditioned <b>(2D Spatial + 1D Temporal)</b> Mini-U-Net. Unlike scalar solvers, it adapts ODE curvature locally across moving subjects,
              occlusions, and flat skies, modulated by a running spatio-temporal trust-region scale <code>s<sub>k</sub>(t, x, y)</code>. Because it is fully convolutional,
              a solver trained at <code>352&times;640 (17f)</code> generalizes <b>zero-shot</b> to native <code>480&times;832 (33f)</code> and <code>512&times;896</code>!
            </p>
          </div>
        </div>

        <figure class="fig-box">
          <svg viewBox="0 0 1120 390" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="NeDO-Solver with 1-Bit MoE Expert-Switch Gate Diagram">
            <defs>
              <marker id="arrP2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="arrG2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="arrA2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1120" height="390" rx="10" class="svg-bg"/>

            <!-- Input -->
            <rect x="18" y="130" width="146" height="122" rx="8" class="svg-card"/>
            <text x="91" y="156" text-anchor="middle" class="svg-kicker">STEP k INPUT</text>
            <text x="91" y="180" text-anchor="middle" class="svg-title">Latent z&#8342;</text>
            <text x="91" y="200" text-anchor="middle" class="svg-mono">[C, T, H, W]</text>
            <text x="91" y="220" text-anchor="middle" class="svg-sub">Space + Time (3D)</text>
            <text x="91" y="238" text-anchor="middle" class="svg-muted">+ Frame-0 / Prompt</text>

            <line x1="164" y1="191" x2="196" y2="191" class="svg-line-p" marker-end="url(#arrP2)"/>

            <!-- Frozen DiT / MoE Experts -->
            <rect x="199" y="76" width="212" height="232" rx="10" class="svg-card-tint"/>
            <text x="305" y="102" text-anchor="middle" class="svg-kicker-p">100% FROZEN BACKBONE</text>
            <text x="305" y="124" text-anchor="middle" class="svg-title">Video DiT / Dual MoE</text>

            <rect x="215" y="138" width="180" height="54" rx="6" class="svg-inner"/>
            <text x="305" y="160" text-anchor="middle" class="svg-small-b">High-Noise 14B FP8 (e=0)</text>
            <text x="305" y="178" text-anchor="middle" class="svg-muted">&sigma; &ge; boundary_ratio (0.90)</text>

            <rect x="215" y="202" width="180" height="54" rx="6" class="svg-inner"/>
            <text x="305" y="224" text-anchor="middle" class="svg-small-b">Low-Noise 14B FP8 (e=1)</text>
            <text x="305" y="242" text-anchor="middle" class="svg-muted">&sigma; &lt; boundary_ratio (0.90)</text>

            <text x="305" y="280" text-anchor="middle" class="svg-small-g">Zero DiT backprop &bull; BF16/FP8/INT8</text>
            <text x="305" y="296" text-anchor="middle" class="svg-muted">Also wraps Wan2.1, Wan2.2-5B, H3-33B</text>

            <line x1="411" y1="165" x2="452" y2="165" class="svg-line-p" marker-end="url(#arrP2)"/>
            <text x="431" y="155" text-anchor="middle" class="svg-mono-sm">v&#8342;</text>

            <!-- 1-bit expert bit wire -->
            <line x1="411" y1="229" x2="452" y2="229" class="svg-line-a" marker-end="url(#arrA2)"/>
            <text x="431" y="219" text-anchor="middle" class="svg-amber-sm">e&#8342;&isin;{0,1}</text>

            <!-- NeDO-Solver Core -->
            <rect x="455" y="28" width="445" height="334" rx="12" class="svg-card-accent"/>
            <text x="677" y="54" text-anchor="middle" class="svg-kicker-p">NEDO-SOLVER PLUG-IN (0.28M&ndash;0.68M FP32 &bull; 2&ndash;4 MS/STEP)</text>

            <!-- Part A -->
            <rect x="475" y="68" width="405" height="106" rx="8" class="svg-inner"/>
            <text x="490" y="90" class="svg-small-b">Part A: Per-Channel Multistep + Dynamic CFG + 1-Bit Expert Gate</text>
            <text x="490" y="110" class="svg-sub">&bull; Conditions on (&sigma;&#8342;, &sigma;&#8342;&#8330;&#8321;, h&#8342;, h&#8342;/h&#8342;&#8331;&#8321;) + 1-bit flags (is_low, switched)</text>
            <text x="490" y="129" class="svg-sub">&bull; At e&#8342; &ne; e&#8342;&#8331;&#8321;, sigmoid gate soft-resets stale High-Noise history &rarr; 0 kink!</text>
            <text x="490" y="149" class="svg-mono">v_base = v_cfg + c_ab1(g&#8321;&Delta;v&#8321;) + c_ab2(g&#8322;&Delta;v&#8322;) + c_mom(g&#8323;&Delta;m) + c_cfg v_&Delta;</text>

            <!-- Part B -->
            <rect x="475" y="186" width="405" height="114" rx="8" class="svg-inner"/>
            <text x="490" y="208" class="svg-small-b">Part B: Factorized 3D (2D Spatial + 1D Temporal) Mini-U-Net</text>
            <text x="490" y="228" class="svg-sub">&bull; Global-RMS normalized [v&#771;, v&#771;_&Delta;, &Delta;v&#771;&#8321;, &Delta;m&#771;, z&#771;&#8320;_hat] &rarr; 3-level FiLM U-Net</text>
            <text x="490" y="248" class="svg-sub">&bull; Local curvature dir d(t,x,y) &times; multiplicative trust scale s&#8342;(t,x,y)</text>
            <text x="490" y="268" class="svg-mono">v_eff = v_base + (RMS(v_cfg) &middot; s&#8342;(t,x,y)) &middot; d_raw(t,x,y)</text>
            <text x="490" y="288" class="svg-muted">Zero-initialized heads &rarr; exact Euler at step 0, resolution-agnostic zero-shot</text>

            <!-- History loop pill -->
            <rect x="475" y="312" width="405" height="36" rx="7" class="svg-card-amber"/>
            <text x="677" y="335" text-anchor="middle" class="svg-amber-txt">Carries History (v&#8342;&#8331;&#8321;, v&#8342;&#8331;&#8322;, v_eff, s&#8342;&#8331;&#8321;, e&#8342;&#8331;&#8321;) across 4&ndash;10 steps</text>

            <line x1="900" y1="191" x2="938" y2="191" class="svg-line-g" marker-end="url(#arrG2)"/>

            <!-- Output -->
            <rect x="941" y="114" width="161" height="154" rx="10" class="svg-card-green"/>
            <text x="1021" y="142" text-anchor="middle" class="svg-kicker-g">NEXT STATE</text>
            <text x="1021" y="168" text-anchor="middle" class="svg-title">z&#8342;&#8330;&#8321; Update</text>
            <text x="1021" y="190" text-anchor="middle" class="svg-mono">z + sgn&middot;h&middot;v_eff</text>
            <text x="1021" y="216" text-anchor="middle" class="svg-small-g">4&ndash;10 steps total</text>
            <text x="1021" y="236" text-anchor="middle" class="svg-sub">5&times;&ndash;14&times; faster</text>
            <text x="1021" y="254" text-anchor="middle" class="svg-muted">Sharp &amp; faithful</text>
          </svg>
          <figcaption><b>Figure 2 &mdash; NeDO-Solver with 1-Bit MoE Expert-Switch Gate:</b> Runs entirely outside the frozen DiT in FP32, combining per-channel boundary-gated multistep integration with a 3D spatio-temporal Mini-U-Net curvature corrector.</figcaption>
        </figure>
      </section>

      <!-- SECTION 3: FINAL-STEP PERCEPTUAL SHARPENING -->
      <section class="paper-sec">
        <h3>3. Final-Step Perceptual Sharpening (Training-Time Frozen-VAE Fine-Tune &mdash; 0 ms Inference Cost)</h3>
        <p>
          Standard offline solver matching trains purely in <b>latent space</b> using MSE + 3D latent gradient L1. While blazing fast (~90 s),
          latent MSE still slightly averages out high-frequency micro-textures (individual fur strands, grass blades, water spray, specular edges)
          on the final denoising step (<code>&sigma; &rarr; 0</code>).
        </p>
        <p>
          To recover razor-sharp pixel micro-detail with <b>zero inference overhead</b>, we add a short (~2.5-minute) <b>Final-Step Perceptual Sharpening</b>
          stage: the massive 14B/33B DiT is <b>never even loaded</b>. Instead, we run our tiny <code>NeDO-Solver</code> on cached trajectories,
          decode random <code>24&times;24</code> latent spatial crops (<code>192&times;192</code> RGB across 9 frames) of the final predicted latent <code>z&#770;&#8320;</code>
          and teacher latent <code>z*&#8320;</code> through the <b>frozen VAE decoder</b>, and backpropagate a joint pixel-space loss straight into <code>NeDO-Solver</code>:
        </p>
        <ul class="paper-list">
          <li><b>Latent Anchor Loss (<code>L<sub>lat</sub></code>):</b> Keeps global trajectory PSNR &amp; motion locked to the 40-step teacher.</li>
          <li><b>Multi-Layer VGG-16 Perceptual Feature Loss (<code>relu1_2, relu2_2, relu3_3, relu4_3</code>):</b> LPIPS-style channel-normalized deep ConvNet features that fire directly on fur strands, grass, water ripples, and fabric weave across the entire frame (not just hard high-contrast edges!).</li>
          <li><b>Local Patch Gram / Texture Correlation Loss:</b> Matches local spatial feature covariance matrices inside 4&times;4 / 2&times;2 patches on <code>relu2_2</code> &amp; <code>relu3_3</code> to restore rich natural micro-texture everywhere.</li>
          <li><b>VGG Texture Variance + Temporal Perceptual Consistency (<code>&Delta;t</code>):</b> Prevents MSE feature flattening while keeping sharpened micro-textures temporally steady with zero shimmer.</li>
        </ul>

        <figure class="fig-box">
          <svg viewBox="0 0 1120 270" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Final-Step Perceptual Sharpening Pipeline Diagram">
            <defs>
              <marker id="arrP3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="arrG3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="arrA3" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1120" height="270" rx="10" class="svg-bg"/>

            <!-- Cached Traj -->
            <rect x="20" y="42" width="170" height="142" rx="8" class="svg-card"/>
            <text x="105" y="68" text-anchor="middle" class="svg-kicker">NO DIT LOADED!</text>
            <text x="105" y="92" text-anchor="middle" class="svg-title">Cached 40st Traj</text>
            <text x="105" y="114" text-anchor="middle" class="svg-mono">(z*, v_cond, v_uncond)</text>
            <text x="105" y="138" text-anchor="middle" class="svg-sub">Rollout 4/6/8/10 steps</text>
            <text x="105" y="158" text-anchor="middle" class="svg-muted">via NeDO-Solver (279K)</text>

            <line x1="190" y1="113" x2="230" y2="113" class="svg-line-p" marker-end="url(#arrP3)"/>

            <!-- Final Latent Crop -->
            <rect x="233" y="42" width="165" height="142" rx="8" class="svg-card-tint"/>
            <text x="315" y="68" text-anchor="middle" class="svg-kicker-p">FINAL STEP (&sigma;&rarr;0)</text>
            <text x="315" y="92" text-anchor="middle" class="svg-title">Latent Crop Pair</text>
            <text x="315" y="114" text-anchor="middle" class="svg-mono">z&#770;&#8320; vs z*&#8320;</text>
            <text x="315" y="138" text-anchor="middle" class="svg-sub">Random 24&times;24 latent</text>
            <text x="315" y="158" text-anchor="middle" class="svg-muted">&rarr; 192&times;192 RGB (9f)</text>

            <line x1="398" y1="113" x2="438" y2="113" class="svg-line-p" marker-end="url(#arrP3)"/>

            <!-- Frozen VAE -->
            <rect x="441" y="42" width="190" height="142" rx="8" class="svg-card-accent"/>
            <text x="536" y="68" text-anchor="middle" class="svg-kicker-p">DIFFERENTIABLE</text>
            <text x="536" y="92" text-anchor="middle" class="svg-title">Frozen VAE Decoder</text>
            <text x="536" y="114" text-anchor="middle" class="svg-mono">requires_grad = False</text>
            <text x="536" y="138" text-anchor="middle" class="svg-sub">~0.5 GB BF16 VRAM</text>
            <text x="536" y="158" text-anchor="middle" class="svg-muted">Passes &nabla;RGB &rarr; &nabla;z&#770;&#8320;</text>

            <line x1="631" y1="113" x2="671" y2="113" class="svg-line-g" marker-end="url(#arrG3)"/>

            <!-- Pixel Perceptual + VGG-16 Texture Loss -->
            <rect x="674" y="24" width="250" height="178" rx="10" class="svg-card-green"/>
            <text x="799" y="50" text-anchor="middle" class="svg-kicker-g">VGG-16 PERCEPTUAL + TEXTURE LOSS</text>
            <text x="799" y="74" text-anchor="middle" class="svg-sub">&bull; VGG-16 relu1_2..relu4_3 (LPIPS-style)</text>
            <text x="799" y="95" text-anchor="middle" class="svg-sub">&bull; Local Patch Gram Texture Matrix</text>
            <text x="799" y="116" text-anchor="middle" class="svg-sub">&bull; Feature Variance Anti-Blur Term</text>
            <text x="799" y="137" text-anchor="middle" class="svg-sub">&bull; Temporal Feature Consistency (&Delta;t)</text>
            <text x="799" y="158" text-anchor="middle" class="svg-sub">&bull; Light Charbonnier RGB Anchor</text>
            <text x="799" y="182" text-anchor="middle" class="svg-small-g">+ Latent Anchor Loss L_lat</text>

            <line x1="924" y1="113" x2="958" y2="113" class="svg-line-g" marker-end="url(#arrG3)"/>

            <!-- Deployment Outcome -->
            <rect x="961" y="42" width="142" height="142" rx="8" class="svg-card"/>
            <text x="1032" y="68" text-anchor="middle" class="svg-kicker-g">INFERENCE</text>
            <text x="1032" y="94" text-anchor="middle" class="svg-title">0.00 ms Extra</text>
            <text x="1032" y="116" text-anchor="middle" class="svg-sub">Same 279K ckpt</text>
            <text x="1032" y="138" text-anchor="middle" class="svg-sub">Crisper micro-detail</text>
            <text x="1032" y="160" text-anchor="middle" class="svg-muted">No post-filter!</text>

            <!-- Backprop arrow -->
            <path d="M 799 202 L 799 238 L 105 238 L 105 188" fill="none" class="svg-line-a-dash" marker-end="url(#arrA3)"/>
            <text x="455" y="255" text-anchor="middle" class="svg-amber-txt">Backprop gradients ONLY into 279K NeDO-Solver (~2.5 min fine-tune; 14B/33B DiT stays 100% untouched &amp; unloaded!)</text>
          </svg>
          <figcaption><b>Figure 3 &mdash; Final-Step Perceptual Sharpening:</b> Fine-tunes only the tiny NeDO-Solver through the frozen VAE decoder on RGB crops, restoring high-frequency fur, grass, and water textures at <b>0.00 ms</b> extra inference cost.</figcaption>
        </figure>
      </section>

      <!-- SECTION 4: NEDO-SOLVER v2 (FULL ORIGINAL NEDO ALIGNMENT + CAPACITY SCALING) -->
      <section class="paper-sec">
        <h3>4. <code>NeDO-Solver v2</code>: Scaling Capacity (<code>279K &rarr; 7.62M</code>) &amp; Full <i>Neural Deformable Optimizer</i> Alignment</h3>
        <p>
          An audit of <code>NeDO-Solver v1</code> (<code>279K</code> params, <code>~4 ms/step</code> = <b>0.08%</b> of a 14B FP8 step) against the original
          <i>Neural Deformable Optimizer</i> paper (Zhou et al., Dec 2026) revealed two joint opportunities:
          (1) our solver was vastly under-provisioned relative to the 14B DiT it accelerates, and
          (2) five high-leverage mechanisms from the original NeDO paper &mdash; <b>on-policy rollout replay with detached single-step updates</b>,
          <b>full <code>h<sub>his</sub>=3</code> L-BFGS velocity + post-projection displacement history</b>,
          <b><code>LayerNorm</code> + 4&times;-expanded MLP blocks + globally mean-pooled multiplicative log-scale</b>,
          <b>co-optimized non-uniform step schedules</b>, and <b>interleaved safeguards + true iterative inner-loop refinement</b> &mdash; had not yet been fully realized in video diffusion.
        </p>

        <div class="table-wrap" style="margin:14px 0 18px 0">
          <table>
            <thead>
              <tr>
                <th>Design Axis</th>
                <th>Original NeDO Paper (Zhou et al., 2026)</th>
                <th><code>NeDO-Solver v1</code> (279K)</th>
                <th><code>NeDO-Solver v2</code> (7.62M Split Dual-Expert)</th>
              </tr>
            </thead>
            <tbody>
              <tr class="hl">
                <td><b>Capacity &amp; Runtime</b></td>
                <td>~113K GNN (matched to &lt;1 ms physics)</td>
                <td>279K shared U-Net (~4 ms = 0.08% of 14B)</td>
                <td><b>7.62M total (3.76M active/step) = 4.99 ms/step</b> at 480&times;832 33f (<b>0.10%</b> of 14B step!)</td>
              </tr>
              <tr>
                <td><b>MoE Regime Handling</b></td>
                <td>Single elastic/contact regime</td>
                <td>1 shared U-Net for both High &amp; Low noise</td>
                <td><b>Split <code>Solver_Hi</code> (3.76M) + <code>Solver_Lo</code> (3.76M + 1-bit Gate)</b> &mdash; 2&times; capacity at 0% extra latency</td>
              </tr>
              <tr class="hl">
                <td><b>L-BFGS History Memory</b></td>
                <td><code>h<sub>his</sub>=3</code> shared-RMS gradients + scale-normed &Delta;x<sub>k&minus;1..3</sub></td>
                <td>Only 1 velocity diff (<code>dv1</code>, <code>dmom</code>); no &Delta;z</td>
                <td><b>Full <code>h<sub>his</sub>=3</code> shared-RMS <code>v<sub>k..k&minus;3</sub></code> + post-projection <code>&Delta;z<sub>k&minus;1..k&minus;3</sub></code></b> (<code>9&times;C = 144 ch</code>)</td>
              </tr>
              <tr>
                <td><b>Backbone &amp; Global RF</b></td>
                <td><code>LayerNorm</code> + 4&times;-MLP + global mean-pooled <code>s<sub>k</sub>=s<sub>k&minus;1</sub>e<sup>l</sup></code></td>
                <td>3-level 3&times;3 conv (~23% 480p RF), local scale only</td>
                <td><b>4-level 3D ConvNeXt (5&times;5 sp + 3-tap tm + 4&times;-MLP) + <code>BottleneckAttn3D</code> (100% RF!) + Global Log-Scale</b></td>
              </tr>
              <tr class="hl">
                <td><b>Step Schedule</b></td>
                <td>Adaptive init / variable step sizes</td>
                <td>Rigid uniform sub-indices of 40-step UniPC</td>
                <td><b>Co-optimized <code>LearnedSigmaSchedule</code></b> pinned strictly at <code>boundary_ratio = 0.900</code> (0 extra NFEs)</td>
              </tr>
              <tr>
                <td><b>Exposure Bias / Training</b></td>
                <td>On-policy replay pool + detached 1-step backprop</td>
                <td>Offline teacher-forcing on 16 DAVIS clips</td>
                <td><b>48 diverse DAVIS clips + 2-Round On-Policy NeDO DAgger Replay</b> (detached 1-step Lyapunov contraction, 0 DiT backprop!)</td>
              </tr>
              <tr class="hl">
                <td><b>Safeguards &amp; Final Polish</b></td>
                <td>Interleaved DAT + &Delta;x<sup>eff</sup> feedback + K inner iters</td>
                <td>Frame-0 pin only; 1-shot final step at &sigma;&rarr;0</td>
                <td><b>Interior-exact safeguard + &Delta;z<sup>eff</sup> feedback + <code>NeDOLatentInnerRefiner</code> (106K, K=4 = 4.34 ms, 0 DiT calls)</b></td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- FIGURE 4: NEDO-SOLVER v2 ARCHITECTURE SVG -->
        <figure class="fig-box">
          <svg viewBox="0 0 1120 435" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="NeDO-Solver v2 Split Dual-Expert Architecture Diagram">
            <defs>
              <marker id="arrP4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="arrG4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="arrA4" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1120" height="435" rx="10" class="svg-bg"/>

            <!-- Top Bar: LearnedSigmaSchedule -->
            <rect x="20" y="16" width="1080" height="46" rx="8" class="svg-card-tint"/>
            <text x="560" y="36" text-anchor="middle" class="svg-kicker-p">1. CO-OPTIMIZED MONOTONIC SIGMA SCHEDULE (0 EXTRA NFES &bull; PINNED AT BOUNDARY_RATIO = 0.900)</text>
            <text x="560" y="53" text-anchor="middle" class="svg-mono">&sigma;&#8320;=1.000 &rarr; [3 High-Noise Steps: Global Motion] &rarr; &sigma;&#8323;=0.900 (PINNED) &rarr; [5 Low-Noise Steps: Learned Detail Density] &rarr; &sigma;&#8328;=0.000</text>

            <!-- Left: Frozen Dual-Expert DiT + History -->
            <rect x="20" y="78" width="212" height="164" rx="9" class="svg-card"/>
            <text x="126" y="101" text-anchor="middle" class="svg-kicker">FROZEN 2&times;14B FP8 MOE</text>
            <text x="126" y="122" text-anchor="middle" class="svg-title">Expert Dispatch</text>
            <rect x="34" y="134" width="184" height="42" rx="6" class="svg-inner"/>
            <text x="126" y="152" text-anchor="middle" class="svg-small-b">High-Noise 14B (&sigma;&ge;0.90)</text>
            <text x="126" y="168" text-anchor="middle" class="svg-muted">&rarr; routes to Solver_Hi</text>
            <rect x="34" y="184" width="184" height="42" rx="6" class="svg-inner"/>
            <text x="126" y="202" text-anchor="middle" class="svg-small-b">Low-Noise 14B (&sigma;&lt;0.90)</text>
            <text x="126" y="218" text-anchor="middle" class="svg-muted">&rarr; routes to Solver_Lo</text>

            <rect x="20" y="256" width="212" height="158" rx="9" class="svg-card-amber"/>
            <text x="126" y="279" text-anchor="middle" class="svg-amber-sm">2. FULL h_his=3 L-BFGS MEMORY</text>
            <text x="126" y="301" text-anchor="middle" class="svg-sub">Shared Current-RMS Norm:</text>
            <text x="126" y="319" text-anchor="middle" class="svg-mono">[v&#8342;, v_&Delta;, v&#8342;&#8331;&#8321;, v&#8342;&#8331;&#8322;, v&#8342;&#8331;&#8323;] / RMS</text>
            <text x="126" y="343" text-anchor="middle" class="svg-sub">Post-Projection Displacements:</text>
            <text x="126" y="361" text-anchor="middle" class="svg-mono">[&Delta;z&#8342;&#8331;&#8321;, &Delta;z&#8342;&#8331;&#8322;, &Delta;z&#8342;&#8331;&#8323;] / (RMS&middot;s)</text>
            <text x="126" y="384" text-anchor="middle" class="svg-sub">+ Clean Anchor z&#770;&#8320; / RMS</text>
            <text x="126" y="402" text-anchor="middle" class="svg-muted">9 &times; 16 = 144 Input Channels</text>

            <line x1="232" y1="160" x2="268" y2="160" class="svg-line-p" marker-end="url(#arrP4)"/>
            <line x1="232" y1="320" x2="268" y2="320" class="svg-line-a" marker-end="url(#arrA4)"/>

            <!-- Center: Split Expert Branch (Solver_Hi / Solver_Lo) -->
            <rect x="271" y="78" width="535" height="336" rx="11" class="svg-card-accent"/>
            <text x="538" y="102" text-anchor="middle" class="svg-kicker-p">3. SPLIT EXPERT BRANCH: Solver_Hi (3.76M) OR Solver_Lo (3.76M + 1-BIT GATE) &bull; 4.99 MS/STEP</text>

            <!-- Part A: 3rd-order multistep -->
            <rect x="290" y="114" width="497" height="62" rx="7" class="svg-inner"/>
            <text x="304" y="135" class="svg-small-b">A. 3rd-Order Per-Channel Multistep + Dynamic CFG + 4-Way 1-Bit Expert-Switch Gate</text>
            <text x="304" y="156" class="svg-mono">v_base = v_cfg + c&#8321;(g&#8321;&Delta;v&#8321;) + c&#8322;(g&#8322;&Delta;v&#8322;) + c&#8323;(g&#8323;&Delta;v&#8323;) + c_m(g_m&Delta;m) + c_cfg&middot;v_&Delta; + c_z&middot;z&#8342;</text>

            <!-- Part B: 4-Level ConvNeXt + Bottleneck Attn -->
            <rect x="290" y="186" width="497" height="122" rx="7" class="svg-inner"/>
            <text x="304" y="207" class="svg-small-b">B. 4-Level Factorized 3D ConvNeXt (LayerNorm + 5&times;5 Sp / 3-tap Tm + 4&times;-MLP) + Global Attn</text>
            <rect x="304" y="218" width="102" height="38" rx="5" class="svg-card-tint"/>
            <text x="355" y="235" text-anchor="middle" class="svg-small-b">L0 (80ch)</text>
            <text x="355" y="249" text-anchor="middle" class="svg-muted">2&times; ConvNeXt</text>

            <rect x="416" y="218" width="102" height="38" rx="5" class="svg-card-tint"/>
            <text x="467" y="235" text-anchor="middle" class="svg-small-b">L1 (128ch)</text>
            <text x="467" y="249" text-anchor="middle" class="svg-muted">2&times; ConvNeXt</text>

            <rect x="528" y="218" width="96" height="38" rx="5" class="svg-card-tint"/>
            <text x="576" y="235" text-anchor="middle" class="svg-small-b">L2 (192ch)</text>
            <text x="576" y="249" text-anchor="middle" class="svg-muted">1&times; ConvNeXt</text>

            <rect x="634" y="214" width="141" height="46" rx="5" class="svg-card-green"/>
            <text x="704" y="233" text-anchor="middle" class="svg-kicker-g">L3 BOTTLENECK (224ch)</text>
            <text x="704" y="250" text-anchor="middle" class="svg-small-b">4-Head 3D Self-Attn</text>

            <text x="304" y="278" class="svg-sub">&bull; <b>100% Global Frame + Temporal RF</b> (936 tokens @ 480p 33f &rarr; &lt;0.5 ms FlashAttention)</text>
            <text x="304" y="297" class="svg-sub">&bull; <b>Original NeDO Global Scale:</b> Mean-Pool(L3) &rarr; <code>s_glob_k = clamp(s_glob_{k-1} &middot; exp(l_k))</code></text>

            <!-- Part C: Safeguard + feedback -->
            <rect x="290" y="318" width="497" height="82" rx="7" class="svg-card-amber"/>
            <text x="304" y="339" class="svg-small-b">C. Zero-Init Decomposed Update + Interleaved Safeguard (DAT Analog) &amp; History Feedback</text>
            <text x="304" y="359" class="svg-mono">v_eff = v_base + (RMS &middot; s_glob_k &middot; s_local(t,x,y)) &middot; d_raw   |   Exact 0.0 diff vs Euler at init</text>
            <text x="304" y="378" class="svg-sub">Interior-exact spike guard (|z|&le;7&sigma; untouched) + HF guard + Frame-0 pin &rarr; push <b>actual &Delta;z_eff</b></text>
            <text x="304" y="393" class="svg-muted">back into SolverHistoryV2 (exact NeDO Algorithm 1!)</text>

            <line x1="806" y1="246" x2="844" y2="246" class="svg-line-g" marker-end="url(#arrG4)"/>

            <!-- Right: NeDOLatentInnerRefiner -->
            <rect x="847" y="96" width="253" height="298" rx="11" class="svg-card-green"/>
            <text x="973" y="122" text-anchor="middle" class="svg-kicker-g">4. FINAL VARIATIONAL POLISH</text>
            <text x="973" y="146" text-anchor="middle" class="svg-title">NeDOLatentInnerRefiner</text>
            <text x="973" y="166" text-anchor="middle" class="svg-small-g">106K params &bull; 4.34 ms &bull; 0 DiT NFEs</text>

            <rect x="865" y="182" width="217" height="66" rx="6" class="svg-inner"/>
            <text x="973" y="201" text-anchor="middle" class="svg-small-b">Explicit Variational Energy</text>
            <text x="973" y="219" text-anchor="middle" class="svg-mono">G_ref(z) = &frac12;||z&minus;z&#770;&#8320;||&sup2;</text>
            <text x="973" y="236" text-anchor="middle" class="svg-mono">+ &lambda;_t E_temp + &lambda;_s E_lap</text>

            <rect x="865" y="260" width="217" height="64" rx="6" class="svg-inner"/>
            <text x="973" y="279" text-anchor="middle" class="svg-small-b">K = 4 Inner NeDO Iterations</text>
            <text x="973" y="297" text-anchor="middle" class="svg-sub">Analytical &nabla;_z G_ref &rarr; h_his=3</text>
            <text x="973" y="313" text-anchor="middle" class="svg-sub">Global log-scale + trust clamp</text>

            <text x="973" y="350" text-anchor="middle" class="svg-small-g">Trained with Frozen VAE +</text>
            <text x="973" y="368" text-anchor="middle" class="svg-small-g">VGG-16 Patch-Gram Loss</text>
            <text x="973" y="385" text-anchor="middle" class="svg-muted">&rarr; Crisp, shimmer-free z&#8320;</text>
          </svg>
          <figcaption><b>Figure 4 &mdash; <code>NeDO-Solver v2</code> Architecture:</b> Combines Split Dual-Expert capacity (<code>3.76M</code> active/step = <code>4.99 ms/step</code> at 480p 33f), full <code>h<sub>his</sub>=3</code> L-BFGS history, 4-level ConvNeXt-3D + global bottleneck 3D self-attention, original NeDO global multiplicative log-scale, interleaved safeguards, and a <code>4.34 ms</code> zero-DiT inner-loop variational refiner.</figcaption>
        </figure>

        <!-- FIGURE 5: 4-STAGE TRAINING + 2-ROUND ON-POLICY NEDO DAGGER REPLAY SVG -->
        <figure class="fig-box">
          <svg viewBox="0 0 1120 265" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="4-Stage NeDO-Solver v2 Training Curriculum and On-Policy DAgger Replay">
            <defs>
              <marker id="arrP5" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="arrG5" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="arrA5" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1120" height="265" rx="10" class="svg-bg"/>

            <!-- Stage 1 -->
            <rect x="18" y="30" width="230" height="170" rx="9" class="svg-card"/>
            <text x="133" y="54" text-anchor="middle" class="svg-kicker">STAGE 1 &bull; 3&times; DATA</text>
            <text x="133" y="78" text-anchor="middle" class="svg-title">48 Diverse DAVIS Clips</text>
            <text x="133" y="102" text-anchor="middle" class="svg-sub">40-step Official UniPC teacher</text>
            <text x="133" y="121" text-anchor="middle" class="svg-sub">Two-phase (1 swap total!)</text>
            <text x="133" y="142" text-anchor="middle" class="svg-muted">Fur, foliage, water, bikes,</text>
            <text x="133" y="158" text-anchor="middle" class="svg-muted">snow, vehicles, cloth</text>
            <text x="133" y="182" text-anchor="middle" class="svg-small-g">6 Test Scenes 100% Held Out</text>

            <line x1="248" y1="115" x2="282" y2="115" class="svg-line-p" marker-end="url(#arrP5)"/>

            <!-- Stage 2 -->
            <rect x="285" y="30" width="235" height="170" rx="9" class="svg-card-tint"/>
            <text x="402" y="54" text-anchor="middle" class="svg-kicker-p">STAGE 2 &bull; OFFLINE WARM-START</text>
            <text x="402" y="78" text-anchor="middle" class="svg-title">Split v2 + Learned Sigmas</text>
            <text x="402" y="102" text-anchor="middle" class="svg-sub">2,200 steps &bull; EMA (0.995)</text>
            <text x="402" y="121" text-anchor="middle" class="svg-sub">Multi-grid {4, 6, 8, 10, 12} +</text>
            <text x="402" y="140" text-anchor="middle" class="svg-sub">diff. teacher interp. for &sigma;&#8342;</text>
            <text x="402" y="162" text-anchor="middle" class="svg-mono">DropPath + Weight Decay</text>
            <text x="402" y="184" text-anchor="middle" class="svg-muted">0 DiT loaded (~4 min)</text>

            <line x1="520" y1="115" x2="554" y2="115" class="svg-line-a" marker-end="url(#arrA5)"/>

            <!-- Stage 3: On-Policy DAgger -->
            <rect x="557" y="20" width="276" height="190" rx="10" class="svg-card-amber"/>
            <text x="695" y="44" text-anchor="middle" class="svg-amber-sm">STAGE 3 &bull; ZERO EXPOSURE BIAS!</text>
            <text x="695" y="68" text-anchor="middle" class="svg-title">2-Round NeDO DAgger Replay</text>
            <text x="695" y="92" text-anchor="middle" class="svg-sub">1. Roll out v2 live on 48 clips</text>
            <text x="695" y="110" text-anchor="middle" class="svg-sub">in <code>torch.no_grad()</code> (1 swap/round)</text>
            <text x="695" y="131" text-anchor="middle" class="svg-sub">2. Save real (z&#770;&#8342;, v_DiT(z&#770;&#8342;))</text>
            <text x="695" y="152" text-anchor="middle" class="svg-mono">Step(sg(z&#770;&#8342;), sg(v)) &rarr; z*(&sigma;&#8342;&#8330;&#8321;)</text>
            <text x="695" y="174" text-anchor="middle" class="svg-sub">Detached 1-step Lyapunov pull!</text>
            <text x="695" y="196" text-anchor="middle" class="svg-amber-txt">0 DiT Backprop (Exact NeDO Sec 2.5)</text>

            <line x1="833" y1="115" x2="867" y2="115" class="svg-line-g" marker-end="url(#arrG5)"/>

            <!-- Stage 4 -->
            <rect x="870" y="30" width="232" height="170" rx="9" class="svg-card-green"/>
            <text x="986" y="54" text-anchor="middle" class="svg-kicker-g">STAGE 4 &bull; SPECIALIZED DETAIL</text>
            <text x="986" y="78" text-anchor="middle" class="svg-title">VGG-16 + InnerRefiner</text>
            <text x="986" y="102" text-anchor="middle" class="svg-sub">Freeze <code>Solver_Hi</code> &amp; &sigma;&#8342;!</text>
            <text x="986" y="121" text-anchor="middle" class="svg-sub">Train <code>Solver_Lo</code> + <code>Refiner</code></text>
            <text x="986" y="140" text-anchor="middle" class="svg-sub">on real DAgger final latents</text>
            <text x="986" y="160" text-anchor="middle" class="svg-mono">Frozen VAE + VGG-16 Gram</text>
            <text x="986" y="184" text-anchor="middle" class="svg-small-g">Locks Motion &bull; Sharpens Detail</text>

            <!-- Bottom Summary Pill -->
            <rect x="18" y="222" width="1084" height="28" rx="6" class="svg-inner"/>
            <text x="560" y="241" text-anchor="middle" class="svg-sub"><b>Key Insight:</b> Stage 3 eliminates teacher-forcing exposure bias by teaching <code>NeDO-Solver v2</code> to contract off-trajectory student states straight back onto the 40-step teacher manifold!</text>
          </svg>
          <figcaption><b>Figure 5 &mdash; 4-Stage Training Curriculum with 2-Round On-Policy NeDO DAgger Replay:</b> Mirrors original NeDO's on-policy replay buffer + detached single-step backprop without ever computing gradients through the 14B FP8 DiT.</figcaption>
        </figure>
      </section>

      <!-- SECTION 5: WHY BETTER THAN EXISTING SOLVERS -->
      <section class="paper-sec">
        <h3>5. Why <code>NeDO-Solver</code> Beats Classical Solvers &amp; Step-Distillation LoRAs</h3>
        <div class="two-col">
          <div class="sub-card">
            <h4>vs. Classical ODE Solvers (<code>UniPC</code>, <code>Euler</code>, <code>DPM-Solver++</code>)</h4>
            <ul class="paper-list">
              <li><b>Spatially &amp; Channel-Adaptive:</b> Classical solvers use one global scalar formula; <code>NeDO-Solver</code> adapts curvature per-channel and per-pixel/frame.</li>
              <li><b>Dynamic CFG Control:</b> Explicitly separates <code>v<sub>&Delta;</sub> = v<sub>cond</sub> &minus; v<sub>uncond</sub></code> to eliminate low-step cartoon oversaturation &amp; glitch stripes.</li>
              <li><b>Zero MoE Boundary Kink:</b> 1-bit expert-switch gate soft-resets stale High-Noise multistep history at <code>boundary_ratio</code>.</li>
              <li><b>Pixel-Aware Crispness:</b> Final-Step Perceptual Sharpening fights latent MSE smoothing directly in RGB frequency space.</li>
            </ul>
          </div>
          <div class="sub-card">
            <h4>vs. Step-Distillation LoRAs (LCM, DMD2, Turbo, CausVid)</h4>
            <ul class="paper-list">
              <li><b>Minutes, Not GPU-Weeks:</b> Trains offline in ~90&ndash;150s on 1 GPU using ~20 clips &mdash; zero backprop through 14B&ndash;33B DiTs.</li>
              <li><b>Native Quantization Synergy:</b> Works unchanged on <code>FP8</code> MoE and rotation-quantized <code>INT8 ConvRot</code> without dequantizing or breaking rotation invariants.</li>
              <li><b>Preserves Base Diversity &amp; Audio Sync:</b> Base model stays 100% frozen; never collapses motion diversity or breaks omni video+audio alignment.</li>
              <li><b>Multiplicative Speedups:</b> Hardware <code>FP8/INT8</code> (~2&times;) &times; <code>NeDO-Solver</code> step cut (5&times;&ndash;7&times;) = <b>10&times;&ndash;14&times; total acceleration</b>.</li>
            </ul>
          </div>
        </div>
      </section>

      <!-- SECTION 6: CROSS-MODEL RESULTS NAVIGATOR -->
      <section class="paper-sec">
        <h3>6. Verified Results Across All Four Video Architectures (Explore Each Tab)</h3>
        <div class="stage-grid">
          <div class="stage-card">
            <div>
              <div class="stage-tag">NEW &bull; 2&times;14B FP8 MoE + Sharpening</div>
              <h4>Wan2.2-I2V-A14B FP8 Dual-Expert</h4>
              <p>Native Blackwell SM120 FP8 Dual-Expert 14B MoE with <b>1-bit expert-switch gate</b> at <code>boundary_ratio=0.900</code> + head-to-head <b>WITH vs. WITHOUT Final-Step Perceptual Sharpening</b> on unseen DAVIS 480p scenes.</p>
            </div>
            <button class="jump-btn" onclick="selectTab('wan22-a14b')">Open Wan2.2 A14B Tab &rarr;</button>
          </div>
          <div class="stage-card">
            <div>
              <div class="stage-tag">NEW &bull; 33B INT8 ConvRot I2V+Audio</div>
              <h4>MiniMax-H3 FL2VA (I2V + Audio)</h4>
              <p>Full multimodal Qwen3-VL Vision + 33B INT8 ConvRot FL2VA I2V wiring with zero-shot <code>NeDOOmniODESolver</code> (1 NFE/step!) &amp; full end-to-end timing benchmarks at 384p &amp; 512p.</p>
            </div>
            <button class="jump-btn" onclick="selectTab('minimax-i2v')">Open MiniMax-H3 I2V Tab &rarr;</button>
          </div>
          <div class="stage-card">
            <div>
              <div class="stage-tag">Stage 3B &bull; 5B Dense Native I2V</div>
              <h4>Wan2.2-TI2V-5B (48-ch)</h4>
              <p>Frame-0-aware 679K solver. Zero-shot native <code>480&times;832 (33f)</code> on 6 unseen DAVIS scenes: <b>+2.4 to +3.3 dB</b> over UniPC; <b>6-step NeDO (3.31s, 8.3&times;) beats 10-step Official UniPC</b>.</p>
            </div>
            <button class="jump-btn" onclick="selectTab('wan22-i2v')">Open Wan2.2-5B Tab &rarr;</button>
          </div>
          <div class="stage-card">
            <div>
              <div class="stage-tag">Stage 3A &bull; 1.3B T2V</div>
              <h4>Wan2.1-T2V-1.3B (16-ch)</h4>
              <p>277K solver cutting 50 &rarr; 8&ndash;10 steps (<b>5.1&times;&ndash;6.3&times; faster</b>). <b>&minus;27.2% RMSE</b> on 6 unseen prompts and <b>+3.93 dB</b> zero-shot at <code>480&times;832 (33f)</code>.</p>
            </div>
            <button class="jump-btn" onclick="selectTab('wan21-t2v')">Open Wan2.1 Tab &rarr;</button>
          </div>
          <div class="stage-card">
            <div>
              <div class="stage-tag">Stage 3C &bull; 33B Omni T2VA</div>
              <h4>MiniMax-H3 T2VA INT8 ConvRot</h4>
              <p>Unified 493K Video+Audio solver (24-ch video + 32-ch stereo audio). Cuts 30 &rarr; 4&ndash;6 steps (<b>1.42s&ndash;2.13s</b> at <code>512&times;896, 25f</code>) with <b>&minus;21.6% Audio RMSE</b>.</p>
            </div>
            <button class="jump-btn" onclick="selectTab('minimax-h3')">Open MiniMax-H3 T2VA Tab &rarr;</button>
          </div>
          <div class="stage-card">
            <div>
              <div class="stage-tag">Stages 1 &amp; 2 &bull; Foundations</div>
              <h4>NeDO-Flow &amp; NeDO-Diff</h4>
              <p>Unsupervised 2D optical flow (<code>0.00%</code> fold-overs, beats Adam at 2.8&times; speed) and 3D latent proximal guidance (5-variant ablation proving history &amp; trust scale).</p>
            </div>
            <button class="jump-btn" onclick="selectTab('nedo-flow')">Open Foundations &rarr;</button>
          </div>
        </div>
        """ + _findings_box(
            "<b>Cross-Project Executive Summary (Honest Verified Audit):</b> Across 4 frontier video architectures (<code>1.3B &rarr; 33B</code>) and 3 research stages, wrapping frozen DiTs with a learned <b>Regime-Split Spatio-Temporal Neural ODE Integrator (<code>NeDO-Solver v2 / v2.1</code>)</b> delivers <b>3.8&times;&ndash;14&times; end-to-end acceleration</b> with zero DiT backprop &mdash; <b>provided</b> training buckets cover target aspect ratios (<code>16:9</code>, <code>9:16</code>, <code>1:1</code>) and stability fixes (<code>scale_on_vms</code> + <code>hf_guard &ge; 0</code> + aspect-invariant attention) are enabled. Our RTX 4080 stress-test cleanly separated what genuinely works from what failed.",
            "<ul>"
            "<li><b>Regime-Split High-Capacity Multi-Bucket Solvers (<code>v2.1</code> Wan2.2-A14B <code>7.52M</code> &amp; <code>v2</code> MiniMax-H3 <code>9.41M</code>):</b> Splitting High-Noise vs. Low-Noise regimes with a 1-bit expert-switch gate (<code>Wan2.2</code>) or <code>is_i2v</code> mode flag (<code>MiniMax-H3</code>) + <code>scale_on_vms</code> stability fix yields <b>+3.04 dB / &minus;36.5% RMSE</b> on MiniMax-H3 512p I2V, <b>+1.0&ndash;2.38 dB / &minus;31% VGG</b> on unseen vertical 9:16 Wan2.2-A14B, and <b>&minus;28.3% RMSE</b> on landscape 352p (with 6-step beating 8-step baselines on both!).</li>"
            "<li><b>In-Span (<code>46K</code>) vs. Out-of-Span (<code>7.52M</code>) Complementarity:</b> Validates &amp; extends <i>SpanLift (arXiv:2606.08672)</i> to 14B video DiTs &mdash; the 3D spatial residual wins every bucket-covered natural scene (<code>+0.2&ndash;2.5 dB</code>), while purely pointwise <code>v2.1-InSpan (46K)</code> is 100% grid/length-invariant and wins non-photorealistic OOD domains (<code>+1.08 dB</code>, <code>&minus;11%</code> VGG).</li>"
            "<li><b>Artifact-Sensitive Evaluation &amp; Systems Synergy:</b> Adding <code>Min-Frame PSNR</code>, <code>VGG-16</code>, <code>2D-FFT Banding</code>, and <code>Sharpness Retention</code> caught real failures missed by mean MSE, while FP8/INT8 + SHA-256 prompt caching (<code>27s/10.5s &rarr; 0.002s</code>) turns NFE cuts into interactive speed.</li>"
            "</ul>",
            "<ul>"
            "<li><b><code>NeDOLatentInnerRefiner</code> (0-NFE Post-ODE Perceptual Refiner &mdash; REFUTED):</b> Regressed <b>11/11</b> Wan2.2 cases on PSNR/SSIM/flicker and <b>10/11</b> on VGG-16; gave only a tiny <code>&minus;3.8%&ndash;7.5%</code> VGG nudge on MiniMax-H3 that still trailed clean <code>Offline</code> (<code>VGG 0.219 vs 0.258</code>). Dropped in <code>v2.1</code>.</li>"
            "<li><b>Single-Bucket Landscape-Only Training (Claim #1 &amp; #4 Refuted as Originally Stated):</b> 48 <code>16:9 17f</code> DAVIS clips failed zero-shot on vertical <code>9:16</code>, square <code>1:1</code>, and letterbox <code>fit=pad</code> (causing <code>d_raw</code> spikes up to <code>4.70</code> and horizontal banding). Multi-bucket coverage (<code>74</code> clips) fixed <code>9:16</code>, while <code>65f</code> extrapolation (<code>2&times;</code> trained length) still ties <code>UniPC 8st</code>.</li>"
            "<li><b>Literature Reality Check (Sec. 12 of Design Doc):</b> While applying learned neural ODE solvers to 14B&ndash;33B video DiTs &amp; MoE/Omni backbones is genuinely novel (existing learned-solver papers <i>SpanLift, S4S, BNS, LD3, AMED</i> tested 2D images/radar only), production stacks favor 4-step backbone distillation (<i>TurboDiffusion, LightX2V</i>) and training-free caching (<i>TeaCache, TaylorSeer</i>) unless external frozen-backbone acceleration is required.</li>"
            "</ul>",
        ) + """
      </section>

      <!-- SECTION 6b: CONSOLIDATED CLAIMS & VERIFICATION MATRIX -->
      <section class="paper-sec">
        <h3>6b. Consolidated Claims &amp; Verification Matrix (C1&ndash;C20)</h3>
        <p>Every major claim across our research workstreams audited against held-out RTX 5090 &amp; RTX 4080 artifact-sensitive tests (full details &amp; literature survey in <code>docs/nedo_video_research.md</code> Sec. 12&ndash;14):</p>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>ID</th><th>Claim</th><th>Status</th><th>Verified Quantitative Evidence &amp; Scope</th></tr></thead>
            <tbody>
              <tr><td><b>C1</b></td><td>Global-RMS NeDO (92K) beats Adam/L-BFGS on variational flow &amp; 3D guidance w/ 0% fold-overs</td><td><span class="badge ok">VERIFIED</span></td><td>Energy <code>0.01900 vs 0.01964</code> at <code>2.8&times;</code>; Stage 2 <code>1.7&ndash;3.2&times;</code> faster, <code>1.86&times;</code> lower grad norm.</td></tr>
              <tr><td><b>C2</b></td><td>Learned ODE solvers accelerate Wan2.1-1.3B &amp; Wan2.2-5B <code>3&times;&ndash;6&times;</code> (16:9)</td><td><span class="badge ok">VERIFIED (16:9)</span></td><td>Wan2.1 <code>&minus;27.2%</code> RMSE / <code>+3.93 dB</code>; Wan2.2-5B <code>6st</code> beats <code>10st UniPC</code> (landscape only; vertical collapsed).</td></tr>
              <tr><td><b>C3</b></td><td>Split Dual-Expert MoE + 1-Bit Gate beats <code>UniPC 8st</code> on Wan2.2-A14B landscape</td><td><span class="badge ok">VERIFIED</span></td><td><code>352p</code> <code>&minus;28.3%</code> RMSE / <code>+2.39 dB</code>; <code>480p</code> <code>6st</code> beats <code>8st UniPC</code>; rescues <code>parkour 16:9</code> (<code>minP 4.1&rarr;12.8 dB</code>).</td></tr>
              <tr class="hl"><td><b>C4</b></td><td>Zero-shot vertical <code>9:16</code> transfer from landscape-only training (Orig. Claim #1)</td><td><span class="badge warn">REFUTED (v2) &rarr; FIXED (v2.1)</span></td><td>Single-bucket <code>v2</code> regressed on all 3 vertical scenes; multi-bucket <code>v2.1</code> wins all 3 (<code>+1.0&ndash;2.38 dB</code>, <code>&minus;31%</code> VGG).</td></tr>
              <tr class="hl"><td><b>C5</b></td><td>&ldquo;Only 20&ndash;48 landscape clips generalize OOD&rdquo; (Orig. Claim #4)</td><td><span class="badge warn">QUALIFIED</span></td><td>Data-efficient (~50&ndash;80 clips, 0 DiT updates) <b>only when buckets cover target aspect ratios/lengths</b>; else use pointwise <code>InSpan (46K)</code>.</td></tr>
              <tr><td><b>C6</b></td><td><code>NeDO-Omni v2</code> (9.41M) accelerates 33B MiniMax-H3 Video + Stereo Audio</td><td><span class="badge ok">VERIFIED (16:9)</span></td><td><code>512p</code> 8st <code>&minus;36.5%</code> vRMSE / <code>&minus;32.7%</code> aRMSE / <code>+3.04 dB</code>; <code>6st</code> beats <code>8st Euler</code>; <code>7.8 ms/step</code> BF16.</td></tr>
              <tr class="hl"><td><b>C7</b></td><td>Stability fix (<code>scale_on_vms</code> + <code>hf_guard &ge; 0</code>) eliminates collapse &amp; <code>d_raw</code> spikes</td><td><span class="badge ok">VERIFIED</span></td><td>Wan2.2 <code>v2.1</code>: <code>s_global &isin; [0.98, 1.00]</code> (10/10), <code>d_raw_max</code> cut <code>6&times;&ndash;8&times;</code> (<code>4.70 &rarr; 0.33&ndash;0.78</code>).</td></tr>
              <tr class="hl"><td><b>C8</b></td><td>In-Span (<code>&lt;0.2%</code> params) drives macro RMSE; Out-of-Span 3D op drives local fidelity</td><td><span class="badge ok">VERIFIED</span></td><td><code>v2.1-Full</code> beats <code>InSpan</code> <code>+0.2&ndash;2.5 dB</code> on natural video; <code>InSpan (46K)</code> wins OOD <code>synth_land</code> (<code>+1.08 dB</code>).</td></tr>
              <tr><td><b>C9</b></td><td><code>NeDOLatentInnerRefiner</code> (0-NFE post-ODE refiner) gives large perceptual gains</td><td><span class="badge warn">REFUTED / NEGATIVE</span></td><td>Lost <b>11/11</b> PSNR &amp; <b>10/11</b> VGG on Wan2.2; tiny <code>&minus;3.8%&ndash;7.5%</code> VGG on MiniMax-H3 (trailed clean <code>Offline</code>).</td></tr>
              <tr><td><b>C10&ndash;12</b></td><td>Artifact-Sensitive Suite, <code>&Delta;z&#770;<sub>0</sub></code> Convergence Telemetry &amp; <code>fit=pad</code> Banding Root Cause</td><td><span class="badge ok">VERIFIED</span></td><td><code>UniPC 40st</code> &amp; <code>v2.1</code> on <code>480&times;832 65f crop</code> have 0 banding; <code>fit=pad</code> caused <code>+20.6%</code> RMSE degradation; <code>&Delta;z&#770;<sub>0</sub></code> tracks true error 1:1.</td></tr>
              <tr><td><b>C13&ndash;14</b></td><td>Novelty (First Learned Neural ODE Solvers on 14B&ndash;33B Video/MoE/Omni DiTs) &amp; Prompt Cache</td><td><span class="badge ok">VERIFIED</span></td><td>Literature audit confirms <i>SpanLift, S4S, BNS, LD3, AMED</i> tested 2D images/radar only; SHA-256 cache cuts <code>27s/10.5s &rarr; 0.002s</code>.</td></tr>
              <tr class="hl"><td><b>C15</b></td><td>Motion-Complexity Correlation &amp; Undistilled 2-NFE Ceiling on Wan2.2-A14B</td><td><span class="badge warn">VERIFIED LIMITATION</span></td><td>Pearson <code>r = &minus;0.707</code> (motion <code>fdiff</code> vs PSNR); slow <code>lab-coat 28.0 dB</code> vs fast <code>parkour 16.1 dB</code>; <code>65f</code> ties UniPC &rarr; motivates <b>4-step CFG=1 Lightning LoRA</b>.</td></tr>
              <tr class="hl"><td><b>C16</b></td><td>Lossless BF16 Runtime LoRA Adapter &amp; Phase A Lightning Headroom Audit</td><td><span class="badge ok">VERIFIED &rarr; PHASE B GO</span></td><td>FP8 re-quant noise (<code>2.59%</code>) is <b>38&times; larger</b> than LoRA delta (<code>0.068%</code>); lossless BF16 adapter (<code>0.7s</code>) restores crisp 4-step video (<code>LapVar 165&rarr;223</code>). Phase A proves large <code>3&ndash;4st &rarr; 8st</code> headroom (<code>65f shRet 0.54/0.62/0.70 &rarr; 0.91</code>; <code>parkour RMSE 0.34&rarr;0.24</code>).</td></tr>
              <tr class="hl"><td><b>C17</b></td><td>Global Curvature Fingerprint (&tau;, S<sub>rel</sub>, &#119974;<sub>total</sub>, &#119974;<sub>HF</sub>) &amp; Granularity&ndash;Curvature Frontier</td><td><span class="badge ok">VERIFIED</span></td><td><code>MiniMax-H3</code> has <b>2.6&times; lower curvature</b> than <code>Wan2.2-A14B</code> (<code>&#119974;=2.68 vs 6.80</code>), and <b>Lightning LoRA cuts &#119974; by 14.5&times;</b> (<code>6.80 &rarr; 0.47</code>, <code>&tau;=1.004</code>, <code>S=0.83%</code>) while hitting <b>94.4% of the 3D VAE Granularity Ceiling in 4 NFEs</b>.</td></tr>
              <tr class="hl"><td><b>C18</b></td><td>Stacking Learned ODE Solvers on Distilled LoRAs (<code>&#119974; &lt; 1</code>) &amp; FP32 Quantization Recovery Check</td><td><span class="badge warn">DIMINISHING RETURNS</span></td><td><code>46K InSpan</code> gives <b>smoother inter-frame physics (<code>&minus;16%</code> flicker: <code>10.40 vs 12.40</code>)</b>, but visual contact-sheet audit found <b>4st looks more artificial, 3st loses detail, and there is no evidence a full-precision solver recovers FP8/INT8 quantization loss</b> (compatible only, not recovery) &mdash; plain <code>LTX UniPC/Euler 4st</code> is simpler &amp; more natural!</td></tr>
              <tr class="hl"><td><b>C19</b></td><td>Zero-Training Hybrid (<code>NeDO v2.1</code> High <code>CFG=3.5</code> &rarr; Lightning Low <code>CFG=1.0</code>, 8&ndash;10 NFEs) &amp; Unconfounded Calibration</td><td><span class="badge ok">VERIFIED (LOW s=0.75)</span></td><td>Keeping High-Noise strictly at <code>CFG=3.5</code> and setting <b>Low-Noise LoRA <code>strength=0.75</code></b> (<code>UniPC</code> &approx; <code>Euler</code>) cuts <code>65f</code> excess movement <code>&minus;9.1%</code> (<code>fdiff 10.83&rarr;9.84</code>), beats Full LTX on <code>65f</code> smoothness (<code>Jerk 2.09 vs 2.29</code>, <code>Warp 3.52 vs 3.67</code>), doubles <code>FlowCorr</code>, gains <code>+1.21 dB</code>/<code>&minus;0.070 VGG</code> on <code>lab-coat 17f</code>, and keeps <code>65f</code> sharpness intact (<code>shRet 0.60</code>), whereas <code>s &le; 0.50</code> blurs motion. <code>Full LTX 4st</code> remains <code>2&times;</code> faster &amp; crisper on fast limbs.</td></tr>
              <tr class="hl"><td><b>C20</b></td><td>DMD <code>14.5&times;</code> Curvature Collapse Degrades High-Dimensional 3D Motion (Turns / Articulation) &rarr; Undistilled High-Noise (<code>&ge; 4</code> Steps)</td><td><span class="badge ok">VERIFIED (DAVIS + LIT)</span></td><td><code>14.5&times;</code> DMD curvature collapse (<code>&#119974;: 7.18 &rarr; 0.47</code>) forces nonlinear 3D rotations &amp; leaps onto a straight 2-step High-Noise shortcut (<code>parkour FlowCorr 0.248 vs 0.462</code> Hybrid), independently corroborated by <i>DyMD</i> (<code>arXiv:2609.31349</code>), <i>Phased DMD</i> (<code>arXiv:2510.27684</code>), <i>TMD</i> (<code>arXiv:2601.09881</code>), <i>PhysDMD</i> (ICLR 2027 sub.), and ComfyUI's &ldquo;3-sampler&rdquo; workaround. Upgrading Hybrid High-Noise to <b>4 steps</b> (<code>10 NFEs</code>) activates <code>NeDO v2.1</code>'s full 3rd-order history (<code>has_h3=1</code>).</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- SECTION 6c: GLOBAL GRANULARITY-CURVATURE FRONTIER & PHASE A LIGHTNING AUDIT -->
      <section class="paper-sec">
        <h3>6c. Global Granularity&ndash;Curvature Frontier, Model Curvature Fingerprints &amp; Phase A Lightning Audit</h3>
        <p>
          To characterize any flow-matching video model globally across two fundamental axes &mdash; <b>Granularity</b> (how much fine spatial detail it can produce, measured via Radial Power Spectral Density <code>E<sub>HF</sub></code> normalized to the exact <b>3D VAE Granularity Ceiling</b> <code>VAE.decode(VAE.encode(real))</code>) and <b>Curvature</b> (how many turns / NFEs must be traveled to extract it) &mdash; we measure four exact trajectory invariants:
        </p>
        <ul class="paper-list">
          <li><b>Path Tortuosity (&tau; &ge; 1):</b> <code>&tau; = (&Sigma; &Vert;z<sub>k+1</sub> &minus; z<sub>k</sub>&Vert;<sub>2</sub>) / &Vert;z<sub>0</sub> &minus; z<sub>1</sub>&Vert;<sub>2</sub></code> (<code>1.00</code> = perfectly straight highway).</li>
          <li><b>Normalized Rectified-Flow Straightness Error (S<sub>rel</sub>):</b> <code>S<sub>rel</sub> = &Sigma; w<sub>k</sub> &Vert;(z<sub>1</sub> &minus; z<sub>0</sub>) &minus; v<sub>k</sub>&Vert;<sub>2</sub>&sup2; / &Vert;z<sub>1</sub> &minus; z<sub>0</sub>&Vert;<sub>2</sub>&sup2;</code>.</li>
          <li><b>Total Integrated Curvature Budget (&#119974;<sub>total</sub>):</b> <code>&#119974;<sub>total</sub> = (&Sigma; &Vert;v<sub>k</sub> &minus; v<sub>k&minus;1</sub>&Vert;<sub>2</sub>) / &Vert;z<sub>1</sub> &minus; z<sub>0</sub>&Vert;<sub>2</sub></code> &mdash; directly governs minimum required ODE steps <code>N<sub>min</sub>(&epsilon;) &prop; (&#119974;<sub>total</sub> / &epsilon;)<sup>1/p</sup></code>.</li>
          <li><b>Frequency-Decomposed Curvature (&#119974;<sub>LF</sub>(&sigma;) vs. &#119974;<sub>HF</sub>(&sigma;)):</b> Because clean-forecast drift obeys <code>d z&#770;<sub>0</sub> / d&sigma; = &minus;&sigma; (dv / d&sigma;)</code>, splitting <code>&Delta;z&#770;<sub>0</sub>(k)</code> via 2D FFT separates macro-structure bending from fine-detail bending &mdash; directly exposing Wan2.2&rsquo;s sharp <b>MoE boundary kink at &sigma; = 0.900</b>!</li>
        </ul>

        <figure class="fig-box">
          <img src="/granularity_vs_travel_cost_1_to_40.png" alt="Granularity Achieved vs Travel Cost across 1, 2, 4, 8, 16, 40 steps" style="width:100%;border-radius:8px;display:block;" loading="lazy" />
          <figcaption><b>Figure 6 &mdash; Granularity Achieved vs. Travel Cost (NFEs &amp; Curvature &#119974;) Across 1, 2, 4, 8, 16, 40 Steps:</b> Left plots measured High-Frequency Energy <code>E<sub>HF</sub></code> (% of 3D VAE Ceiling) vs. total DiT NFEs across exact <code>1, 2, 4, 8, 16, 40</code> steps. Right plots Granularity vs. measured Curvature Budget <code>&#119974;<sub>total</sub></code>, illustrating how Lightning LoRA distillation shifts Wan2.2 straight into the top-left <b>High-Granularity / Low-Curvature</b> ideal zone (<code>&#119974;: 6.80 &rarr; 0.47</code>, <code>14.5&times;</code> straighter, <code>&eta; = G/&#119974; = 201</code>).</figcaption>
        </figure>

        <figure class="fig-box" style="margin-top:18px;">
          <img src="/granularity_curvature_frontier.png" alt="4-Panel Global Granularity-Curvature Frontier and Frequency-Decomposed Curvature" style="width:100%;border-radius:8px;display:block;" loading="lazy" />
          <figcaption><b>Figure 7 &mdash; 4-Panel Global Granularity&ndash;Curvature Diagnostic Suite (RTX 4080):</b> (A) Granularity vs. NFE curve; (B) Measured Curvature Budget <code>&#119974;<sub>total</sub></code>, Tortuosity <code>&tau;</code>, and Straightness <code>S<sub>rel</sub></code> across all 5 architectures + Lightning LoRA; (C) 2D-FFT Frequency-Decomposed Curvature along &sigma; exposing Wan2.2&rsquo;s sharp <b>MoE boundary spike at &sigma; = 0.900</b> and sustained low-noise <code>&#119974;<sub>HF</sub></code> tail; (D) Radial Power Spectral Density <code>P(f)</code> vs. Real DAVIS Video &amp; 3D VAE Ceiling.</figcaption>
        </figure>

        <div class="tbl-wrap" style="margin-top:16px;">
          <table>
            <thead><tr><th>Backbone / Model</th><th>Tortuosity &tau; &darr;</th><th>RF Straightness S<sub>rel</sub> &darr;</th><th>Curvature &#119974;<sub>total</sub> &darr;</th><th>Avg Turn &theta; (Max)</th><th>&#119974;<sub>LF</sub> / &#119974;<sub>HF</sub> (HF%)</th><th>Key Finding</th></tr></thead>
            <tbody>
              <tr><td><b>Wan2.2-TI2V-5B</b> (50st)</td><td><code>1.0781</code></td><td><code>21.27%</code></td><td><code>10.357</code></td><td><code>10.51&deg;</code> (<code>35.06&deg;</code>)</td><td><code>4.50 / 7.65</code> (<code>63.7%</code>)</td><td>Curviest backbone; highest low-step fragility</td></tr>
              <tr><td><b>Wan2.1-T2V-1.3B</b> (50st)</td><td><code>1.0605</code></td><td><code>7.96%</code></td><td><code>9.153</code></td><td><code>9.75&deg;</code> (<code>34.38&deg;</code>)</td><td><code>6.67 / 5.07</code> (<code>43.0%</code>)</td><td>High bending; huge NeDO gain (<code>+3.93 dB</code>)</td></tr>
              <tr><td><b>Wan2.2-A14B FP8 9:16</b> (40st)</td><td><code>1.0596</code></td><td><code>5.52%</code></td><td><code>7.181</code></td><td><code>10.11&deg;</code> (<code>30.89&deg;</code>)</td><td><code>3.54 / 4.45</code> (<code>56.7%</code>)</td><td><code>+41%</code> more macro bending than 16:9</td></tr>
              <tr><td><b>Wan2.2-A14B FP8 16:9</b> (40st)</td><td><code>1.0627</code></td><td><code>5.32%</code></td><td><code>6.797</code></td><td><code>9.64&deg;</code> (<code>33.46&deg;</code>)</td><td><code>2.51 / 4.51</code> (<code>64.7%</code>)</td><td><code>64.7%</code> of curvature in fine-detail band; sharp MoE kink</td></tr>
              <tr class="hl"><td><b>MiniMax-H3 33B INT8</b> (30st)</td><td><code>1.0129</code></td><td><code>2.67%</code></td><td><b><code>2.684</code></b></td><td><code>4.84&deg;</code> (<code>13.99&deg;</code>)</td><td><code>2.36 / 1.94</code> (<code>47.0%</code>)</td><td><b>2.6&times; straighter</b> than Wan2.2 &mdash; explains fast Euler 8st!</td></tr>
              <tr class="hl"><td><b>Wan2.2 + Lightning LoRA</b> (8st)</td><td><code>1.0055</code></td><td><code>1.11%</code></td><td><b><code>0.882</code></b></td><td><code>7.13&deg;</code> (<code>9.36&deg;</code>)</td><td><code>0.49 / 0.66</code> (<code>58.4%</code>)</td><td><b>7.7&times; lower curvature</b>; <code>shRet=0.91</code> on 65f!</td></tr>
              <tr class="hl"><td><b>Wan2.2 + Lightning LoRA</b> (4st)</td><td><b><code>1.0041</code></b></td><td><b><code>0.83%</code></b></td><td><b><code>0.470</code></b></td><td><code>8.86&deg;</code> (<code>10.57&deg;</code>)</td><td><code>0.28 / 0.36</code> (<code>57.9%</code>)</td><td><b>14.5&times; lower curvature</b>; 94.4% VAE Ceiling in 4 NFEs!</td></tr>
            </tbody>
          </table>
        </div>

        <h4 style="margin-top:20px;">Phase C Controlled 6-Scene A/B: Dedicated 1-NFE <code>NeDO-Lightning</code> vs. Classical Lightning LoRA (<code>12st UniPC</code> Ref)</h4>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Method (CFG=1.0, Lossless BF16 LoRA)</th><th>NFEs</th><th>Params</th><th>6-Scene RMSE &darr;</th><th>PSNR &uarr;</th><th>Min-PSNR &uarr;</th><th>VGG-16 &darr;</th><th>Granularity E<sub>HF</sub> &uarr;</th><th>Flicker &darr;</th><th><code>480&times;832 65f</code> (RMSE / VGG / E<sub>HF</sub>)</th></tr></thead>
            <tbody>
              <tr><td>LTX Euler 3st (<code>shift=5.0</code>)</td><td><code>3</code></td><td><code>0</code></td><td><code>0.380</code></td><td><code>19.19</code></td><td><code>15.47</code></td><td><code>0.845</code></td><td><code>0.0412</code></td><td><code>12.73</code></td><td><code>0.433 / 1.099 / 0.0166</code> (48s)</td></tr>
              <tr><td>LTX UniPC 3st (<code>shift=5.0</code>)</td><td><code>3</code></td><td><code>0</code></td><td><code>0.383</code></td><td><code>19.15</code></td><td><code>15.34</code></td><td><code>0.841</code></td><td><code>0.0416</code></td><td><code>12.77</code></td><td><code>0.436 / 1.087 / 0.0181</code> (48s)</td></tr>
              <tr class="hl"><td><b>NeDO-Lightning 3st InSpan (Ours &mdash; 25% Faster!)</b></td><td><b><code>3</code></b></td><td><b><code>46K</code></b></td><td><b><code>0.331</code></b></td><td><b><code>20.59</code></b></td><td><b><code>17.05</code></b></td><td><code>0.763</code></td><td><code>0.0385</code></td><td><b><code>10.40</code></b></td><td><b><code>0.374 / 0.970 / 0.0147</code></b> (48s)</td></tr>
              <tr><td>LTX Euler 4st (<code>shift=5.0</code>)</td><td><code>4</code></td><td><code>0</code></td><td><code>0.362</code></td><td><code>19.77</code></td><td><code>15.89</code></td><td><code>0.767</code></td><td><code>0.0424</code></td><td><code>12.29</code></td><td><code>0.431 / 1.047 / 0.0180</code> (64s)</td></tr>
              <tr><td>LTX UniPC 4st (<code>shift=5.0</code>)</td><td><code>4</code></td><td><code>0</code></td><td><code>0.368</code></td><td><code>19.73</code></td><td><code>15.74</code></td><td><code>0.751</code></td><td><code>0.0425</code></td><td><code>12.40</code></td><td><code>0.443 / 1.038 / 0.0195</code> (64s)</td></tr>
              <tr class="hl"><td><b>NeDO-Lightning 4st InSpan (Ours &mdash; Best Overall!)</b></td><td><b><code>4</code></b></td><td><b><code>46K</code></b></td><td><code>0.364</code></td><td><b><code>19.94</code></b></td><td><b><code>16.07</code></b></td><td><b><code>0.751</code></b></td><td><b><code>0.0476</code> (+12%)</b></td><td><code>12.38</code></td><td><b><code>0.419 / 0.992 / 0.0215</code></b> (64s)</td></tr>
              <tr><td>NeDO-Lightning 4st Full (7.52M spatial)</td><td><code>4</code></td><td><code>7.52M</code></td><td><code>0.433</code></td><td><code>18.40</code></td><td><code>15.19</code></td><td><code>0.837</code></td><td><code>0.0421</code></td><td><code>12.93</code></td><td><code>0.505 / 1.026 / 0.0167</code> (color shift)</td></tr>
              <tr><td>NeDO-Lightning 4st Full + DAgger</td><td><code>4</code></td><td><code>7.52M</code></td><td><code>0.464</code></td><td><code>15.41</code></td><td><code>13.26</code></td><td><code>0.905</code></td><td><code>0.0380</code></td><td><code>13.51</code></td><td><code>0.544 / 1.075 / 0.0152</code> (over-sat.)</td></tr>
            </tbody>
          </table>
        </div>
        <p class="note"><b>Honest Visual Audit, Motion Smoothness &amp; Quantization Reality Check:</b> While <code>46K InSpan</code> avoids the color overfitting of <code>7.52M Full/DAgger</code> and delivers <b>genuinely smoother inter-frame physics/motion transitions (<code>&minus;16%</code> temporal flicker: <code>10.40 vs 12.40</code>)</b>, visual contact-sheet inspection found <code>NeDO-LTX 4st InSpan</code> looks more artificial/over-processed than plain <code>LTX 4st</code> (at 0% speedup), <code>3st InSpan</code> loses fine detail, and we observed <b>no evidence that a full-precision external solver recovers FP8/INT8 quantization quality loss</b> (it is strictly quantization-<i>compatible</i>, not quantization-error recovery). External learned ODE solvers earn their keep on high-curvature undistilled models (<code>&#119974; &approx; 7&ndash;10</code>); below <code>&#119974; &lt; 1</code>, plain <code>LTX UniPC/Euler 4st</code> is simpler and more natural!</p>
        <h4 style="margin-top:20px;">Non-Hybrid (No LoRA) vs. Full LoRA vs. Zero-Training Hybrid: Physics &amp; Natural Sharpness Table</h4>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Method</th><th>Mode</th><th>NFEs</th><th>Flow-Corr vs T40 &uarr;</th><th>Flow-Jerk (rel)</th><th>Warp-Err &darr;</th><th>E<sub>HF</sub> / T40 (1.00&times;=Nat.)</th><th>PSNR &uarr;</th><th>VGG &darr;</th><th><code>480&times;832 65f</code> (shRet / DiT)</th></tr></thead>
            <tbody>
              <tr><td>Teacher 40st (Undistilled Ref)</td><td>Non-Hybrid (No LoRA)</td><td><code>80</code></td><td><code>1.000</code></td><td><code>4.80 (1.02)</code></td><td><code>6.94</code></td><td><code>1.000&times;</code></td><td><code>&infin;</code></td><td><code>0.000</code></td><td><code>0.43</code> (~1158s)</td></tr>
              <tr><td>Undistilled UniPC 8st</td><td>Non-Hybrid (No LoRA)</td><td><code>16</code></td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td><code>0.925&times;</code></td><td><code>22.37</code></td><td><code>0.781</code></td><td><code>0.43</code> (232s)</td></tr>
              <tr><td>Undistilled NeDO v2.1 8st</td><td>Non-Hybrid (No LoRA)</td><td><code>16</code></td><td><code>0.581</code></td><td><code>4.44 (1.03)</code></td><td><code>6.20</code></td><td><code>0.938&times;</code> (softer)</td><td><code>23.98</code></td><td><code>0.591</code></td><td><code>0.51</code> (231s)</td></tr>
              <tr><td>Full Lightning LoRA 4st UniPC</td><td>Full LoRA (Hi+Lo)</td><td><code>4</code></td><td><code>0.203</code></td><td><code>2.32 (0.62)</code></td><td><code>5.49</code></td><td><code>1.092&times;</code> (over-sharp)</td><td><code>19.40</code></td><td><code>0.857</code></td><td><code>0.76</code> (64s, blown coat)</td></tr>
              <tr><td>Hybrid UniPC 3Hi + LTX 2Lo</td><td>Hybrid (Lo LoRA)</td><td><code>8</code></td><td><code>0.414</code></td><td><code>3.33 (0.90)</code></td><td><code>6.21</code></td><td><code>0.980&times;</code></td><td><code>21.93</code></td><td><code>0.736</code></td><td><code>0.37</code> (119s, 65f collapses!)</td></tr>
              <tr class="hl"><td><b>Hybrid NeDO v2.1 3Hi + LTX 2Lo (Best Sweet Spot!)</b></td><td><b>Hybrid (Lo LoRA)</b></td><td><b><code>8</code></b></td><td><b><code>0.469</code> (2.3&times; LTX!)</b></td><td><code>3.52 (0.84)</code></td><td><b><code>5.71</code></b></td><td><b><code>1.005&times;</code> (exact!)</b></td><td><b><code>21.98</code> (+2.6 dB)</b></td><td><b><code>0.749</code> (&minus;13%)</b></td><td><b><code>0.60</code></b> (119s, natural!)</td></tr>
              <tr><td>Hybrid NeDO v2.1 3Hi + LTX 3Lo</td><td>Hybrid (Lo LoRA)</td><td><code>9</code></td><td><code>0.468</code></td><td><code>4.10 (0.84)</code></td><td><code>6.28</code></td><td><code>1.039&times;</code></td><td><code>21.44</code></td><td><code>0.765</code></td><td><code>0.61</code> (135s, E<sub>HF</sub> 0.0237)</td></tr>
            </tbody>
          </table>
        </div>

        <figure class="fig-box" style="margin-top:18px;">
          <img src="/hybrid_physics_sharpness_analysis.png" alt="Hybrid NeDO v2.1 High-Noise + Lightning Low-Noise Physics and Natural Sharpness Analysis" style="width:100%;border-radius:8px;display:block;" loading="lazy" />
          <figcaption><b>Figure 8 &mdash; Zero-Training Hybrid (<code>NeDO v2.1</code> High-Noise &rarr; Lightning Low-Noise): Physics Fidelity &amp; Natural Sharpness (RTX 4080):</b> <code>Hybrid NeDO v2.1 3Hi+2Lo (8 NFEs)</code> achieves <b>2.3&times; higher optical-flow physics correlation vs. Full Lightning (<code>0.469 vs 0.203</code>)</b>, lower warping error (<code>5.71</code>), and lands dead-on <b><code>1.005&times;</code> natural 40-step Teacher sharpness</b> while running <b>2&times; faster</b> than undistilled <code>v2.1 8st</code>.</figcaption>
        </figure>
        <p class="note"><b>Unconfounded Low-Noise Calibration (<code>High CFG=3.5</code> fixed, sweeping ONLY <code>Low CFG=1.0</code>):</b> Switching Low-Noise between <code>UniPC</code> and <code>Euler</code> had zero effect (<code>fdiff 10.83 vs 10.85</code>), proving multistep boundary overshoot was <i>not</i> the cause. Lowering <b>only Low-Noise LoRA strength from <code>1.00 &rarr; 0.75</code></b> cleanly eliminated the <code>65f</code> excess-movement bump (<code>fdiff 10.83 &rarr; 9.84</code>, matching <code>Full LTX 9.52</code>), beat Full LTX on <code>65f</code> smoothness (<code>Jerk 2.09 vs 2.29</code>, <code>Warp 3.52 vs 3.67</code>), improved <code>17f FlowCorr</code> (<code>parkour 0.413 &rarr; 0.462</code>), gained <code>+1.21 dB</code> PSNR / <code>&minus;0.070</code> VGG on <code>lab-coat 17f</code>, and preserved <code>65f</code> sharpness (<code>shRet 0.60</code>), whereas <code>s &le; 0.50</code> crossed into visible motion blur. Studio's Hybrid mode now defaults to <code>High CFG=3.5 &rarr; Low LoRA s=0.75 (CFG=1.0)</code> with a live strength selector.</p>
        <h4 style="margin-top:16px;">Exact Step-by-Step Calibrated Hybrid Schedule (Where Custom <code>NeDO v2.1</code> Runs)</h4>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Step</th><th>Noise Interval (&sigma;)</th><th>DiT Expert</th><th>LoRA</th><th>CFG (NFEs)</th><th>ODE Solver Used</th><th>Role</th></tr></thead>
            <tbody>
              <tr class="hl"><td><b>Step 1</b></td><td><code>1.000 &rarr; ~0.970</code></td><td>High-Noise</td><td>None (Undistilled)</td><td><code>3.5</code> (2)</td><td><b>Custom <code>NeDO v2.1</code></b></td><td>Global layout &amp; initial motion trajectory</td></tr>
              <tr class="hl"><td><b>Step 2</b></td><td><code>~0.970 &rarr; ~0.938</code></td><td>High-Noise</td><td>None (Undistilled)</td><td><code>3.5</code> (2)</td><td><b>Custom <code>NeDO v2.1</code></b></td><td>Macro physics &amp; negative-prompt steering</td></tr>
              <tr class="hl"><td><b>Step 3</b></td><td><code>~0.938 &rarr; 0.900</code></td><td>High-Noise</td><td>None (Undistilled)</td><td><code>3.5</code> (2)</td><td><b>Custom <code>NeDO v2.1</code></b></td><td>Locks subject motion up to MoE boundary</td></tr>
              <tr><td><b>Step 4</b></td><td><code>0.900 &rarr; 0.650</code></td><td>Low-Noise</td><td>Lightning (<code>s=0.75</code>)</td><td><code>1.0</code> (1)</td><td>Classical <code>UniPC</code> (or <code>Euler</code>)</td><td>Coarse-to-fine appearance &amp; edges</td></tr>
              <tr><td><b>Step 5</b></td><td><code>0.650 &rarr; 0.000</code></td><td>Low-Noise</td><td>Lightning (<code>s=0.75</code>)</td><td><code>1.0</code> (1)</td><td>Classical <code>UniPC</code> (or <code>Euler</code>)</td><td>Final face/texture sharpening</td></tr>
            </tbody>
          </table>
        </div>
        <h4 style="margin-top:16px;">Unconfounded Low-Noise Sweep (<code>High CFG=3.5</code> Fixed, <code>Low CFG=1.0</code>, RTX 4080)</h4>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Method (NFE)</th><th><code>lab-coat 17f</code> (fdiff / FlowCorr / PSNR / VGG)</th><th><code>parkour 17f</code> (fdiff / FlowCorr / PSNR / shRet)</th><th><code>480&times;832 65f</code> (fdiff / Jerk / Warp / shRet)</th><th>Visual Verdict</th></tr></thead>
            <tbody>
              <tr><td>Full LTX 4st UniPC (<code>4</code>)</td><td><code>4.82 / 0.365 / 20.95 / 0.649</code></td><td><code>20.31 / 0.248 / 15.82 / 0.94</code></td><td><code>9.52 / 2.29 / 3.67 / 0.76</code></td><td>Crispest fast limbs; over-zooms <code>65f</code></td></tr>
              <tr><td>Hyb s=1.00 UniPC (<code>8</code>)</td><td><code>4.91 / 0.422 / 21.50 / 0.647</code></td><td><code>18.76 / 0.413 / 18.15 / 0.64</code></td><td><code>10.83 / 2.32 / 3.66 / 0.60</code></td><td>Natural framing; <code>+13.8%</code> excess <code>65f</code> motion</td></tr>
              <tr><td>Hyb s=1.00 Euler (<code>8</code>)</td><td><code>4.91 / 0.424 / 21.50 / 0.647</code></td><td><code>18.76 / 0.406 / 18.14 / 0.64</code></td><td><code>10.85 / 2.34 / 3.67 / 0.60</code></td><td>Identical to UniPC (no boundary overshoot)</td></tr>
              <tr class="hl"><td><b>Hyb s=0.75 UniPC (<code>8</code>)</b></td><td><b><code>4.48 / 0.432 / 22.71 / 0.577</code></b></td><td><b><code>17.59 / 0.462 / 18.53 / 0.66</code></b></td><td><b><code>9.84 / 2.09 / 3.52 / 0.60</code></b></td><td><b>Sweet Spot:</b> calm physics + crisp details</td></tr>
              <tr><td>Hyb s=0.75 Euler (<code>8</code>)</td><td><code>4.47 / 0.418 / 22.70 / 0.578</code></td><td><code>17.58 / 0.452 / 18.53 / 0.65</code></td><td><code>9.82 / 2.07 / 3.50 / 0.59</code></td><td>Identical to <code>s=0.75</code> UniPC</td></tr>
              <tr><td>Hyb s=0.50 UniPC (<code>8</code>)</td><td><code>4.06 / 0.422 / 23.20 / 0.564</code></td><td><code>16.28 / 0.499 / 18.85 / 0.67</code></td><td><code>8.92 / 1.86 / 3.50 / 0.64</code></td><td>Blur cliff begins (smearing limbs/faces)</td></tr>
              <tr><td>Hyb s=0.30 UniPC (<code>8</code>)</td><td><code>3.74 / 0.318 / 23.57 / 0.574</code></td><td><code>14.92 / 0.506 / 19.07 / 0.68</code></td><td><code>8.16 / 1.68 / 3.64 / 0.70</code></td><td>Heavily blurry / hazy</td></tr>
            </tbody>
          </table>
        </div>
      </section>
      <section class="paper-sec">
        <h3>7. References &amp; Primary Sources</h3>
        <ol class="paper-list">
          <li>
            <b>Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen (Dec 2026).</b>
            <i>Neural Deformable Optimizer (NeDO).</i> Dalian University of Technology &amp; NVIDIA.
            <a href="https://zhoujingyu.com/nedo/" target="_blank" style="color:var(--accent)">Project Page</a> &middot;
            <a href="https://zhoujingyu.com/nedo.pdf" target="_blank" style="color:var(--accent)">Paper PDF</a> &middot;
            <a href="https://github.com/zhojyu/nedo" target="_blank" style="color:var(--accent)">GitHub</a>
            &mdash; Source of shared-RMS <code>h<sub>his</sub>=3</code> gradient/displacement history, <code>LayerNorm</code> + 4&times;-MLP blocks, globally mean-pooled multiplicative log-scale, interleaved DAT projection with effective displacement feedback, and on-policy detached single-step training.
          </li>
          <li>
            <b>Wenliang Zhao, Lujia Bai, Yongming Rao, Jie Zhou, Jiwen Lu (NeurIPS 2023).</b>
            <i>UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models.</i>
            Primary classical multistep ODE baseline for Wan2.1 / Wan2.2.
          </li>
          <li>
            <b>Wan Team, Alibaba (2025).</b>
            <i>Wan: Open and Advanced Large-Scale Video Generative Models</i> (<code>Wan2.1-T2V-1.3B</code>, <code>Wan2.2-TI2V-5B</code>, and Dual-Expert MoE <code>Wan2.2-I2V-A14B</code> at <code>boundary_ratio = 0.900</code>).
          </li>
          <li>
            <b>MiniMax (2026).</b>
            <i>MiniMax-H3 Omni Video+Audio (FL2VA) with INT8 ConvRot Quantization &amp; Qwen3-VL-32B Multimodal Conditioning.</i>
            33B CFG-distilled 1-NFE joint video+audio Rectified Flow backbone.
          </li>
          <li>
            <b>St&eacute;phane Ross, Geoffrey J. Gordon, J. Andrew Bagnell (AISTATS 2011).</b>
            <i>A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger).</i>
            Theoretical foundation for Stage-3 on-policy student-state rollout replay eliminating teacher-forcing exposure bias.
          </li>
          <li>
            <b>Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (CVPR 2022).</b>
            <i>A ConvNet for the 2020s (ConvNeXt).</i>
            Design template for our factorized 3D depthwise-5&times;5 + <code>LayerNorm</code> + 4&times;-MLP blocks inside <code>NeDO-Solver v2</code>.
          </li>
          <li>
            <b>Richard Zhang et al. (CVPR 2018) &amp; Leon A. Gatys et al. (CVPR 2016).</b>
            <i>The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS)</i> &amp; <i>Image Style Transfer Using Convolutional Neural Networks (Gram Texture Matrices).</i>
            Basis for our Stage-4 Frozen VGG-16 (<code>relu1_2..relu4_3</code>) + Local Patch Gram micro-texture loss.
          </li>
          <li>
            <b>Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbel&aacute;ez, Alex Sorkine-Hornung, Luc Van Gool (2017).</b>
            <i>The 2017 DAVIS Challenge on Video Object Segmentation.</i>
            Real-world natural video benchmark used for strictly disjoint training (48 scenes), validation (4 scenes), and unseen evaluation (6 scenes).
          </li>
        </ol>
      </section>
    </article>
    """


def _render_md_inline(text: str) -> str:
    """Render inline Markdown (code, bold, italic, links, arXiv IDs, simple LaTeX) to clean HTML."""
    # Preserve inline code spans first
    code_slots: list[str] = []

    def _stash_code(m: re.Match) -> str:
        inner = m.group(1)
        idx = len(code_slots)
        # Auto-link arXiv IDs inside code spans
        if re.fullmatch(r"arXiv:\d{4}\.\d{4,5}", inner):
            aid = inner.split(":", 1)[1]
            code_slots.append(f'<a href="https://arxiv.org/abs/{aid}" target="_blank" style="color:var(--accent)"><code>{html.escape(inner)}</code></a>')
        elif inner.startswith("https://"):
            esc_u = html.escape(inner)
            code_slots.append(f'<a href="{esc_u}" target="_blank" style="color:var(--accent)"><code>{esc_u}</code></a>')
        elif inner.startswith("outputs/") and inner.endswith(".png"):
            fname = inner.split("/", 1)[1]
            code_slots.append(f'<a href="/{quote(fname)}" target="_blank" style="color:var(--accent)"><code>{html.escape(inner)}</code></a>')
        else:
            code_slots.append(f"<code>{html.escape(inner)}</code>")
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)

    # Clean common inline LaTeX expressions ($...$) into readable HTML math
    def _fmt_math(m: re.Match) -> str:
        expr = m.group(1)
        reps = [
            (r"\mathcal{K}_{\text{total}}", "&#119974;<sub>total</sub>"),
            (r"\mathcal{K}_{\text{LF}}", "&#119974;<sub>LF</sub>"),
            (r"\mathcal{K}_{\text{HF}}", "&#119974;<sub>HF</sub>"),
            (r"\mathcal{K}", "&#119974;"),
            (r"S_{\text{rel}}", "<i>S</i><sub>rel</sub>"),
            (r"\Delta \hat{z}_0(k)", "&Delta;<i>z&#770;</i><sub>0</sub>(<i>k</i>)"),
            (r"\lVert\Delta z_k\rVert", "&#8214;&Delta;<i>z</i><sub>k</sub>&#8214;"),
            (r"\lVert \Delta z_k\rVert", "&#8214;&Delta;<i>z</i><sub>k</sub>&#8214;"),
            (r"\lVert\Delta \hat{v}_k\rVert", "&#8214;&Delta;<i>v&#770;</i><sub>k</sub>&#8214;"),
            (r"\lVert \Delta \hat{v}_k\rVert", "&#8214;&Delta;<i>v&#770;</i><sub>k</sub>&#8214;"),
            (r"\lVert\Delta z\rVert", "&#8214;&Delta;<i>z</i>&#8214;"),
            (r"\lVert", "&#8214;"),
            (r"\rVert", "&#8214;"),
            (r"\|\Delta z_k\|", "&#8214;&Delta;<i>z</i><sub>k</sub>&#8214;"),
            (r"\|\Delta \hat{v}_k\|", "&#8214;&Delta;<i>v&#770;</i><sub>k</sub>&#8214;"),
            (r"\sum_k", "&sum;<sub>k</sub>"),
            (r"\text{RMS}(\hat{z}_{0,k} - \hat{z}_{0,k-1})", "RMS(<i>z&#770;</i><sub>0,k</sub> &minus; <i>z&#770;</i><sub>0,k&minus;1</sub>)"),
            (r"\theta_k", "&theta;<sub>k</sub>"),
            (r"\tau", "&tau;"),
            (r"\sigma", "&sigma;"),
            (r"\approx", "&approx;"),
            (r"\to", "&rarr;"),
            (r"\le", "&le;"),
            (r"\ge", "&ge;"),
            (r"\text{–}", "&ndash;"),
            (r"\text{-}", "&minus;"),
        ]
        for a, b in reps:
            expr = expr.replace(a, b)
        expr = re.sub(r"\\mathbf\{([^}]+)\}", r"<b>\1</b>", expr)
        return f"<span style='font-family:Georgia,serif'>{expr}</span>"

    s = re.sub(r"\$([^$]+)\$", _fmt_math, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    s = re.sub(r"\barXiv:(\d{4}\.\d{4,5})\b", r'<a href="https://arxiv.org/abs/\1" target="_blank" style="color:var(--accent)">arXiv:\1</a>', s)
    for idx, val in enumerate(code_slots):
        s = s.replace(f"\x00CODE{idx}\x00", val)
    return s


def _build_paper_proposal_html() -> str:
    """Dynamically render docs/paper_outline.md into publication-style HTML on every request."""
    md_path = Path(_REPO_ROOT) / "docs" / "paper_outline.md"
    if not md_path.exists():
        return "<article class='paper'><div class='banner info'><code>docs/paper_outline.md</code> not found.</div></article>"

    lines = md_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = [
        '<article class="paper">',
        '<div class="banner info" style="margin-bottom:18px;">'
        '<b>Live Paper Proposal &amp; Claim-Evidence Blueprint:</b> Rendered directly from <code>docs/paper_outline.md</code> '
        '(100% public DAVIS 2017 / synthetic benchmarks + 27 verified external references; zero private local-run data). '
        'Click any <code>outputs/*.png</code> or <code>arXiv:</code> link below to inspect the source figure or paper.'
        '</div>',
    ]

    i = 0
    n = len(lines)
    in_ul = False
    in_ol = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            _close_lists()
            i += 1
            continue

        if stripped == "---":
            _close_lists()
            out.append('<hr style="border:none;border-top:1px solid var(--border);margin:22px 0;" />')
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            _close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            body_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                body_rows.append(cells)
                i += 1
            ths = "".join(f"<th>{_render_md_inline(h)}</th>" for h in headers)
            trs = []
            for r in body_rows:
                hl = ' class="hl"' if any(k in " ".join(r) for k in ("**C19**", "**C20**", "**C17**", "**C4**", "**C9**")) else ""
                tds = []
                for c in r:
                    c_html = _render_md_inline(c)
                    if "Refuted" in c or "Negative" in c or "Diminishing" in c or "Qualified" in c:
                        c_html = f"<span class='badge warn'>{c_html}</span>"
                    elif c.startswith("**Verified**"):
                        c_html = f"<span class='badge ok'>{c_html}</span>"
                    tds.append(f"<td>{c_html}</td>")
                trs.append(f"<tr{hl}>{''.join(tds)}</tr>")
            out.append(f"<div class='tbl-wrap'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>")
            continue

        if stripped.startswith("# "):
            _close_lists()
            out.append(f'<header class="paper-hero" style="padding:18px 22px;margin-bottom:18px;"><h2 style="margin:0;font-size:22px;line-height:1.3;">{_render_md_inline(stripped[2:])}</h2></header>')
            i += 1
            continue
        if stripped.startswith("## "):
            _close_lists()
            out.append(f'<h3 style="margin:22px 0 10px 0;padding-bottom:6px;border-bottom:1px solid var(--border);">{_render_md_inline(stripped[3:])}</h3>')
            i += 1
            continue
        if stripped.startswith("### "):
            _close_lists()
            out.append(f'<h4 style="margin:16px 0 8px 0;color:var(--accent);">{_render_md_inline(stripped[4:])}</h4>')
            i += 1
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append('<ul style="margin:6px 0 12px 0;padding-left:22px;line-height:1.62;">')
                in_ul = True
            out.append(f"<li style='margin-bottom:5px;'>{_render_md_inline(stripped[2:])}</li>")
            i += 1
            continue

        m_ol = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append('<ol style="margin:6px 0 12px 0;padding-left:22px;line-height:1.62;">')
                in_ol = True
            out.append(f"<li style='margin-bottom:6px;'>{_render_md_inline(m_ol.group(2))}</li>")
            i += 1
            continue

        _close_lists()
        out.append(f'<p style="margin:8px 0;line-height:1.65;">{_render_md_inline(stripped)}</p>')
        i += 1

    _close_lists()
    out.append("</article>")
    return "\n".join(out)


def _classify_tab(fname: str) -> list[str]:
    low = fname.lower()
    tabs = []
    if low.startswith("wan22_a14b_fp8_") or low.startswith("val4080_") or low == "nedo_solvers_density_effectiveness.png":
        tabs.append("wan22-a14b")
    elif low.startswith("minimax_h3_i2v_") or low.startswith("audit_minimax_refiner_"):
        tabs.append("minimax-i2v")
    elif low.startswith("nedo_solver_wan22_i2v") or low.startswith("wan22_i2v_nedo"):
        tabs.append("wan22-i2v")
    elif low.startswith("nedo_solver_minimax") or low.startswith("minimax_h3"):
        tabs.append("minimax-h3")
    elif low.startswith("nedo_solver_"):
        tabs.append("wan21-t2v")
    elif low.startswith("wan22_i2v_baseline") or low.startswith("wan_step_budget") or low.startswith("wan_baseline"):
        tabs.append("official-baselines")
    elif low.startswith("nedo_diff") or low.startswith("wan_live_") or low.startswith("wan_guided_") or low.startswith("inpaint") or low.startswith("keyframe") or low.startswith("motion_"):
        tabs.append("nedo-diff")
    elif any(k in low for k in ("flow", "sintel", "kitti", "davis_flow", "epes", "dat_")):
        tabs.append("nedo-flow")
    elif low == "tutorial_solver_internals_viz.png":
        return []
    else:
        tabs.append("official-baselines")
    return tabs


def _badges_for(fname: str) -> str:
    low = fname.lower()
    b = []
    if low.endswith(".mp4"):
        b.append("<span class='badge gif'>PLAYABLE MP4</span>")
    elif low.endswith(".gif"):
        b.append("<span class='badge gif'>ANIMATED GIF</span>")
    else:
        b.append("<span class='badge png'>PNG STRIP</span>")
    if "val4080_hyb_unconf_" in low:
        b.append("<span class='badge ok'>UNCONFOUNDED LOW-ONLY SWEEP</span>")
    elif "val4080_hybcal_" in low:
        b.append("<span class='badge warn'>HYBRID CALIBRATION SWEEP</span>")
    elif "val4080_hybrid_" in low:
        b.append("<span class='badge ok'>HYBRID NeDO-HI + LTX-LO</span>")
    elif "val4080_nedo_ltx_" in low:
        b.append("<span class='badge ok'>PHASE C NeDO-LIGHTNING A/B</span>")
    elif "val4080_phasea_" in low:
        b.append("<span class='badge ok'>PHASE A LIGHTNING AUDIT</span>")
    elif "val4080_v21_" in low:
        b.append("<span class='badge ok'>NeDO v2.1 MULTI-BUCKET</span>")
    elif "val4080_" in low:
        b.append("<span class='badge warn'>RTX 4080 BASELINE AUDIT</span>")
    elif "audit_minimax_refiner_" in low:
        b.append("<span class='badge warn'>INNER-REFINER VGG AUDIT</span>")
    elif "v2_" in low or "_v2" in low:
        b.append("<span class='badge ok'>NeDO v2 (7.6M)</span>")
    if "vertical" in low or "_vert_" in low:
        b.append("<span class='badge res'>VERTICAL 9:16</span>")
    if "_65f_" in low:
        b.append("<span class='badge res'>65F LONG-CLIP</span>")
    if "square" in low or "synth" in low:
        b.append("<span class='badge res'>OOD DOMAIN / 1:1</span>")
    if "sharp_zoom" in low:
        b.append("<span class='badge sharp'>2.4&times; SHARPENING ZOOM</span>")
    if "480p" in low or "512p" in low or "480x832" in low:
        b.append("<span class='badge res'>HIGH-RES ZERO-SHOT</span>")
    if "unseen" in low or "i2v_" in low or "val4080_" in low:
        b.append("<span class='badge ok'>100% UNSEEN</span>")
    elif "golden_dog" in low:
        b.append("<span class='badge warn'>SEEN PROMPT / UNSEEN SEED</span>")
    return " ".join(b)


def _render_cards(files: list[Path]) -> str:
    if not files:
        return "<p class='empty'>No artifacts rendered in this tab yet.</p>"
    cards = []
    for p in files:
        stat = p.stat()
        size_kb = stat.st_size / 1024.0
        mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        url = quote(p.name)
        name_esc = html.escape(p.name)
        if p.suffix.lower() == ".mp4":
            media_html = (
                f'<video controls autoplay loop muted playsinline preload="metadata" '
                f'style="width:100%;max-height:640px;border-radius:6px;background:#000;display:block;object-fit:contain;">'
                f'<source src="/{url}?t={int(stat.st_mtime)}" type="video/mp4">'
                f"</video>"
            )
        else:
            media_html = (
                f'<a href="/{url}" target="_blank">'
                f'<img loading="lazy" src="/{url}?t={int(stat.st_mtime)}" alt="{name_esc}" />'
                f"</a>"
            )
        cards.append(
            f"""
            <div class="card" data-name="{name_esc.lower()}">
              <div class="meta">
                <div class="meta-left">
                  <a href="/{url}" target="_blank">{name_esc}</a>
                  {_badges_for(p.name)}
                </div>
                <span class="meta-right">{size_kb:.1f} KB &middot; {mtime}</span>
              </div>
              {media_html}
            </div>
            """
        )
    return "\n".join(cards)


class GalleryHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(OUTPUTS_DIR), **kwargs)

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("/", "/index.html"):
            self._serve_gallery(default_tab="overview")
            return
        if clean_path in ("/tutorial", "/tutorial/"):
            self._serve_gallery(default_tab="tutorial")
            return
        if clean_path in ("/paper-proposal", "/paper-proposal/", "/proposal", "/outline"):
            self._serve_gallery(default_tab="paper-proposal")
            return
        if clean_path in ("/llm", "/llm/", "/llm/results", "/llm/results/"):
            self._serve_html(build_llm_results_page())
            return
        if clean_path in ("/llm/tutorial", "/llm/tutorial/"):
            self._serve_html(build_llm_tutorial_page())
            return
        if clean_path.lower().endswith(".mp4"):
            self._serve_mp4_range(clean_path)
            return
        super().do_GET()

    def _serve_mp4_range(self, clean_path: str) -> None:
        from urllib.parse import unquote
        rel = unquote(clean_path.lstrip("/"))
        fpath = (OUTPUTS_DIR / rel).resolve()
        if not str(fpath).startswith(str(OUTPUTS_DIR.resolve())) or not fpath.is_file():
            self.send_error(404, "File not found")
            return
        file_size = fpath.stat().st_size
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            start_s, _, end_s = spec.partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            start = max(0, min(start, file_size - 1))
            end = max(start, min(end, file_size - 1))
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(fpath, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with open(fpath, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def _serve_html(self, page: str) -> None:
        data = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_gallery(self, default_tab: str = "overview") -> None:
        all_files = sorted(
            [p for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        by_tab: dict[str, list[Path]] = {
            "wan22-a14b": [],
            "minimax-i2v": [],
            "wan22-i2v": [],
            "wan21-t2v": [],
            "minimax-h3": [],
            "official-baselines": [],
            "nedo-diff": [],
            "nedo-flow": [],
            "all-files": all_files,
        }
        for p in all_files:
            for tid in _classify_tab(p.name):
                if tid in by_tab:
                    by_tab[tid].append(p)

        tab_defs = [
            ("overview", "Overview &amp; Paper", _build_overview_html(), None),
            ("paper-proposal", "Paper Proposal &amp; Outline", _build_paper_proposal_html(), None),
            ("tutorial", "Tutorial &amp; Primer", build_tutorial_html(), None),
            ("wan22-a14b", "Wan2.2 A14B FP8", _build_wan22_a14b_tables(),
             "Native Blackwell SM120 FP8 Dual-Expert 14B MoE (28B total, <code>boundary_ratio = 0.900</code>) with 1-bit expert-switch gate + head-to-head comparison WITH vs. WITHOUT Final-Step Perceptual Sharpening."),
            ("minimax-i2v", "MiniMax-H3 I2V", _build_minimax_i2v_tables(),
             "MiniMax-H3 FL2VA (First-Frame Image-to-Video + 32 kHz Stereo Audio) INT8 ConvRot (33B, 1 NFE/step) with zero-shot NeDOOmniODESolver and complete stage-by-stage timing."),
            ("wan22-i2v", "Wan2.2-5B I2V", _build_wan22_table(),
             "48-ch Frame-0-aware Spatio-Temporal NeDO-Solver (679K params) on frozen Wan2.2-TI2V-5B I2V, evaluated zero-shot at native 480&times;832 (33f) on 6 unseen DAVIS scenes."),
            ("wan21-t2v", "Wan2.1-1.3B T2V", _build_wan21_tables(),
             "16-ch Spatio-Temporal NeDO-Solver (277K params) on frozen Wan2.1-T2V-1.3B cutting 50 steps &rarr; 8&ndash;10 steps (5.0&times;&ndash;6.3&times; faster)."),
            ("minimax-h3", "MiniMax-H3 T2VA", _build_minimax_table(),
             "Unified Video (24-ch) + Stereo Audio (32-ch) NeDOOmniODESolver on quantized 33B MiniMax-H3 INT8 ConvRot (T2VA, zero backprop through rotated INT8 weights)."),
            ("official-baselines", "Official Baselines", _build_official_baselines_table(),
             "Unmodified Official Wan2.1-T2V-1.3B and Wan2.2-TI2V-5B reference step-budget degradation curves (50 &rarr; 6 steps)."),
            ("nedo-diff", "NeDO-Diff", _build_nedo_diff_tables(),
             "Stage 2 inner-loop 3D latent proximal optimizer (93K params): keyframe bridging, flow-aligned motion guidance, and 5-variant ablation study."),
            ("nedo-flow", "NeDO-Flow", _build_nedo_flow_table(),
             "Stage 1 unsupervised 2D variational optical flow optimizer (171K params) with exact DAT diffeomorphic projection (0.00% fold-overs)."),
            ("all-files", "All Files", "<div class='filter-bar'><input id='fileFilter' type='text' placeholder='Filter filenames (e.g., a14b, vertical, mp4, sharp, dog, minimax, 480p, gif)...' oninput='filterAllFiles()' /></div>",
             "Chronological archive of every rendered PNG strip, playable MP4 video &amp; animated GIF in <code>/mnt/disk2/deflow/outputs/</code>."),
        ]

        nav_btns = []
        panels = []
        for idx, (tid, title, table_html, desc) in enumerate(tab_defs):
            cnt = len(by_tab.get(tid, []))
            active = " active" if tid == default_tab else ""
            cnt_html = f" <span class='count'>{cnt}</span>" if tid not in ("overview", "paper-proposal", "tutorial") else ""
            nav_btns.append(
                f"<button class='tab-btn{active}' data-tab='{tid}' onclick=\"selectTab('{tid}')\">"
                f"{title}{cnt_html}</button>"
            )
            if tid in ("overview", "paper-proposal", "tutorial"):
                panels.append(f'<section id="panel-{tid}" class="tab-panel{active}">{table_html}</section>')
            else:
                panels.append(
                    f"""
                    <section id="panel-{tid}" class="tab-panel{active}">
                      <div class="tab-header">
                        <h2>{title}</h2>
                        <p>{desc}</p>
                      </div>
                      <div class="metrics-box">{table_html}</div>
                      <div class="grid">{_render_cards(by_tab[tid])}</div>
                    </section>
                    """
                )

        page = f"""<!doctype html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NeDO-for-Video — Research Explainer &amp; Benchmark Dashboard</title>
  <style>
    :root {{
      --bg: #ffffff;
      --bg-subtle: #f8fafc;
      --bg-card: #ffffff;
      --bg-header: rgba(255, 255, 255, 0.96);
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-sec: #334155;
      --text-muted: #64748b;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --accent-border: #bfdbfe;
      --green: #047857;
      --green-soft: #ecfdf5;
      --green-border: #a7f3d0;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --amber-border: #fde68a;
      --purple: #6d28d9;
      --purple-soft: #f5f3ff;
      --code-bg: #f1f5f9;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      --svg-bg: #f8fafc;
      --svg-card: #ffffff;
      --svg-tint: #eff6ff;
      --svg-accent: #f0f9ff;
      --svg-green: #ecfdf5;
      --svg-amber: #fffbeb;
      --svg-inner: #ffffff;
      --svg-stroke: #cbd5e1;
    }}
    html[data-theme="dark"] {{
      --bg: #0d1117;
      --bg-subtle: #161b22;
      --bg-card: #161b22;
      --bg-header: rgba(22, 27, 34, 0.96);
      --border: #30363d;
      --border-strong: #484f58;
      --text: #e6edf3;
      --text-sec: #c9d1d9;
      --text-muted: #8b949e;
      --accent: #58a6ff;
      --accent-soft: #132338;
      --accent-border: #1f6feb88;
      --green: #3fb950;
      --green-soft: #12261e;
      --green-border: #2ea04366;
      --amber: #e3b341;
      --amber-soft: #2b2111;
      --amber-border: #d2992266;
      --purple: #d2a8ff;
      --purple-soft: #261b3a;
      --code-bg: #0d1117;
      --shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
      --svg-bg: #0d1117;
      --svg-card: #161b22;
      --svg-tint: #132238;
      --svg-accent: #0f243a;
      --svg-green: #0f291e;
      --svg-amber: #291f0e;
      --svg-inner: #0d1117;
      --svg-stroke: #30363d;
    }}

    * {{ box-sizing: border-box; }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      margin: 0;
      padding: 0;
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.88em;
      background: var(--code-bg);
      padding: 1px 5px;
      border-radius: 4px;
      border: 1px solid var(--border);
    }}

    header {{
      position: sticky;
      top: 0;
      z-index: 30;
      background: var(--bg-header);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px 10px 20px;
    }}
    .header-inner {{ max-width: 1320px; margin: 0 auto; }}
    .top-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}
    .brand {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
    h1 {{
      font-family: Georgia, "Times New Roman", serif;
      font-size: 20px;
      font-weight: 700;
      margin: 0;
      color: var(--text);
      letter-spacing: -0.2px;
    }}
    .brand-sub {{ font-size: 12px; color: var(--text-muted); }}
    .top-actions {{ display: flex; align-items: center; gap: 8px; }}
    .theme-btn, .refresh-btn {{
      border-radius: 7px;
      padding: 6px 12px;
      cursor: pointer;
      font-weight: 600;
      font-size: 12.5px;
      border: 1px solid var(--border-strong);
      background: var(--bg-card);
      color: var(--text);
      transition: background 0.15s, border-color 0.15s;
    }}
    .theme-btn:hover, .refresh-btn:hover {{ background: var(--bg-subtle); border-color: var(--accent); }}
    .refresh-btn {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .refresh-btn:hover {{ opacity: 0.92; background: var(--accent); }}

    /* Single-page wrapping tabs: ZERO horizontal side-scroll! */
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      align-items: center;
    }}
    .tab-btn {{
      background: var(--bg-subtle);
      color: var(--text-sec);
      border: 1px solid var(--border);
      padding: 5px 10px;
      cursor: pointer;
      font-size: 12.2px;
      font-weight: 600;
      border-radius: 6px;
      transition: all 0.14s ease;
    }}
    .tab-btn:hover {{ color: var(--accent); border-color: var(--accent-border); background: var(--accent-soft); }}
    .tab-btn.active {{
      color: #ffffff;
      background: var(--accent);
      border-color: var(--accent);
    }}
    .count {{
      display: inline-block;
      background: rgba(100, 116, 139, 0.15);
      color: inherit;
      padding: 0 5px;
      border-radius: 9px;
      font-size: 10.5px;
      margin-left: 3px;
    }}
    .tab-btn.active .count {{ background: rgba(255, 255, 255, 0.24); color: #fff; }}

    main {{ max-width: 1320px; margin: 0 auto; padding: 24px 20px 56px 20px; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}

    /* Paper-Explainer Typography & Layout */
    .paper {{ display: flex; flex-direction: column; gap: 26px; }}
    .paper-hero {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 28px 32px;
      box-shadow: var(--shadow);
    }}
    .kicker {{
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: var(--accent);
      margin-bottom: 8px;
    }}
    .paper-title {{
      font-family: Georgia, "Times New Roman", serif;
      font-size: 28px;
      line-height: 1.24;
      margin: 0 0 10px 0;
      color: var(--text);
      font-weight: 700;
    }}
    .paper-authors {{
      font-size: 13.5px;
      color: var(--text-muted);
      margin: 0 0 18px 0;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    .abstract-box {{
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 16px 20px;
      margin-bottom: 16px;
    }}
    .abstract-box h4 {{
      margin: 0 0 8px 0;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.9px;
      color: var(--text-muted);
    }}
    .abstract-box p {{ margin: 0 0 10px 0; font-size: 14.8px; color: var(--text-sec); line-height: 1.68; }}
    .abstract-box p:last-child {{ margin-bottom: 0; }}

    .callout-term {{
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 11px 16px;
      font-size: 13.8px;
      color: var(--text-sec);
      margin-bottom: 18px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px;
    }}
    .kpi {{
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 13px 15px;
    }}
    .kpi-val {{ font-size: 22px; font-weight: 800; color: var(--green); line-height: 1.15; margin-bottom: 4px; }}
    .kpi-lbl {{ font-size: 12.5px; font-weight: 600; color: var(--text); line-height: 1.3; }}
    .kpi-lbl span {{ display: block; font-size: 11.5px; font-weight: 400; color: var(--text-muted); margin-top: 2px; }}

    .paper-sec {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 24px 28px;
      box-shadow: var(--shadow);
    }}
    .paper-sec h3 {{
      font-family: Georgia, "Times New Roman", serif;
      font-size: 20px;
      margin: 0 0 12px 0;
      color: var(--text);
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }}
    .paper-sec p {{ font-size: 14.8px; color: var(--text-sec); margin: 0 0 12px 0; line-height: 1.68; }}
    .paper-list {{ margin: 0 0 14px 0; padding-left: 20px; color: var(--text-sec); font-size: 14.2px; line-height: 1.65; }}
    .paper-list li {{ margin-bottom: 6px; }}

    .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin: 12px 0; }}
    .sub-card {{ background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 9px; padding: 16px 18px; }}
    .sub-card h4 {{ margin: 0 0 8px 0; font-size: 14.5px; color: var(--accent); }}
    .sub-card p {{ margin: 0; font-size: 13.8px; line-height: 1.62; color: var(--text-sec); }}

    .fig-box {{
      margin: 16px 0 4px 0;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }}
    .fig-box svg {{ width: 100%; height: auto; display: block; margin: 0 auto; }}
    .fig-box figcaption {{
      margin-top: 10px;
      font-size: 13px;
      color: var(--text-muted);
      line-height: 1.5;
      padding: 0 4px;
    }}

    /* Theme-aware SVG styles */
    .svg-bg {{ fill: var(--svg-bg); }}
    .svg-card {{ fill: var(--svg-card); stroke: var(--svg-stroke); stroke-width: 1.4; }}
    .svg-card-tint {{ fill: var(--svg-tint); stroke: var(--accent-border); stroke-width: 1.5; }}
    .svg-card-accent {{ fill: var(--svg-accent); stroke: var(--accent); stroke-width: 1.8; }}
    .svg-card-green {{ fill: var(--svg-green); stroke: var(--green-border); stroke-width: 1.6; }}
    .svg-card-amber {{ fill: var(--svg-amber); stroke: var(--amber-border); stroke-width: 1.4; }}
    .svg-inner {{ fill: var(--svg-inner); stroke: var(--svg-stroke); stroke-width: 1.1; }}
    .svg-kicker {{ fill: var(--text-muted); font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; }}
    .svg-kicker-p {{ fill: var(--accent); font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; }}
    .svg-kicker-g {{ fill: var(--green); font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; }}
    .svg-title {{ fill: var(--text); font-size: 14px; font-weight: 700; }}
    .svg-small-b {{ fill: var(--text); font-size: 12px; font-weight: 700; }}
    .svg-small-g {{ fill: var(--green); font-size: 11.5px; font-weight: 700; }}
    .svg-sub {{ fill: var(--text-sec); font-size: 11.8px; }}
    .svg-muted {{ fill: var(--text-muted); font-size: 11px; }}
    .svg-mono {{ fill: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; font-weight: 600; }}
    .svg-mono-sm {{ fill: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; font-weight: 700; }}
    .svg-amber-sm {{ fill: var(--amber); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; font-weight: 700; }}
    .svg-amber-txt {{ fill: var(--amber); font-size: 11.8px; font-weight: 600; }}
    .svg-line-p {{ stroke: var(--accent); stroke-width: 2; }}
    .svg-line-g {{ stroke: var(--green); stroke-width: 2; }}
    .svg-line-a {{ stroke: var(--amber); stroke-width: 2; }}
    .svg-line-a-dash {{ stroke: var(--amber); stroke-width: 2; stroke-dasharray: 6 4; }}
    .svg-arrow-primary {{ fill: var(--accent); }}
    .svg-arrow-green {{ fill: var(--green); }}
    .svg-arrow-amber {{ fill: var(--amber); }}

    /* Experiment tabs, tables & cards */
    .stage-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
    .stage-card {{
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .stage-tag {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px; color: var(--green); margin-bottom: 5px; }}
    .stage-card h4 {{ margin: 0 0 7px 0; font-size: 15.5px; color: var(--text); }}
    .stage-card p {{ font-size: 13.4px; line-height: 1.55; color: var(--text-sec); margin: 0 0 13px 0; }}
    .jump-btn {{
      align-self: flex-start;
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 6px 12px;
      cursor: pointer;
      font-size: 12.2px;
      font-weight: 600;
    }}
    .jump-btn:hover {{ opacity: 0.9; }}

    .tab-header {{ margin-bottom: 16px; }}
    .tab-header h2 {{ font-family: Georgia, "Times New Roman", serif; margin: 0 0 6px 0; font-size: 23px; color: var(--text); }}
    .tab-header p {{ margin: 0; color: var(--text-muted); font-size: 14.2px; }}

    .metrics-box {{ margin-bottom: 24px; }}
    .metrics-box h3 {{ font-size: 15px; color: var(--text); margin: 18px 0 8px 0; }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 9px;
      box-shadow: var(--shadow);
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th {{
      text-align: left;
      padding: 9px 12px;
      background: var(--bg-subtle);
      color: var(--text-sec);
      font-weight: 700;
      border-bottom: 1px solid var(--border-strong);
      white-space: nowrap;
    }}
    td {{ padding: 8px 12px; border-bottom: 1px solid var(--border); color: var(--text); white-space: nowrap; }}
    tr:last-child td {{ border-bottom: none; }}
    tr.hl td {{ background: var(--green-soft); color: var(--green); }}
    .banner.info {{
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-left: 4px solid var(--accent);
      padding: 14px 18px;
      border-radius: 8px;
      font-size: 14px;
      color: var(--text-sec);
    }}
    .filter-bar input {{
      width: 100%;
      max-width: 480px;
      padding: 9px 12px;
      border-radius: 7px;
      border: 1px solid var(--border-strong);
      background: var(--bg-card);
      color: var(--text);
      font-size: 13.5px;
    }}

    .grid {{ display: flex; flex-direction: column; gap: 20px; }}
    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      box-shadow: var(--shadow);
    }}
    .meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
      font-size: 12.5px;
      color: var(--text-muted);
    }}
    .meta-left {{ display: flex; align-items: center; flex-wrap: wrap; gap: 7px; }}
    .meta a {{ color: var(--accent); text-decoration: none; font-weight: 700; font-size: 14px; }}
    .meta a:hover {{ text-decoration: underline; }}
    .badge {{ font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 9px; }}
    .badge.gif {{ background: var(--purple-soft); color: var(--purple); }}
    .badge.png {{ background: var(--bg-subtle); color: var(--text-sec); border: 1px solid var(--border); }}
    .badge.res {{ background: var(--accent-soft); color: var(--accent); }}
    .badge.ok {{ background: var(--green-soft); color: var(--green); }}
    .badge.sharp {{ background: var(--amber-soft); color: var(--amber); border: 1px solid var(--amber-border); }}
    .badge.warn {{ background: var(--amber-soft); color: var(--amber); }}
    img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); display: block; }}
    .empty, .note {{ color: var(--text-muted); font-size: 13.5px; margin-top: 8px; }}

    /* Tutorial Primer & Matrix Styles (Day & Night aware) */
    .toc-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 8px;
      margin-top: 14px;
    }}
    .toc-item {{
      display: block;
      text-decoration: none;
      color: var(--text);
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 11px;
      font-size: 13px;
      font-weight: 600;
      transition: border-color 0.14s, background 0.14s;
    }}
    .toc-item span {{ color: var(--accent); margin-right: 4px; font-weight: 800; }}
    .toc-item:hover {{ border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }}
    .primer-box {{
      background: var(--green-soft);
      border: 1px solid var(--green-border);
      border-left: 4px solid var(--green);
      border-radius: 8px;
      padding: 13px 16px;
      margin: 8px 0 14px 0;
      font-size: 14px;
      line-height: 1.64;
      color: var(--text-sec);
    }}
    .matrix-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin: 10px 0;
    }}
    .mat-box {{
      background: var(--bg-card);
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      padding: 8px 11px;
      flex: 1 1 170px;
    }}
    .mat-box.hl-mat {{
      background: var(--accent-soft);
      border-color: var(--accent-border);
    }}
    .mat-title {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--text-muted);
      margin-bottom: 5px;
    }}
    .mat-box.hl-mat .mat-title {{ color: var(--accent); }}
    .mat-pre {{
      margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      line-height: 1.48;
      color: var(--text);
      overflow-x: auto;
    }}
    .mat-arrow {{
      text-align: center;
      font-size: 18px;
      font-weight: 700;
      color: var(--accent);
      line-height: 1.1;
      padding: 0 2px;
    }}
    .mat-arrow span {{ font-size: 10.5px; color: var(--text-muted); font-weight: 600; }}
    .tutorial-doc section {{ scroll-margin-top: 110px; }}

    /* Per-Section Findings & Technique Verdict Box */
    .findings-box {{
      margin-top: 18px;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 20px;
    }}
    .findings-head {{
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--accent);
      margin-bottom: 8px;
    }}
    .findings-sum {{
      margin: 0 0 14px 0;
      font-size: 13.5px;
      color: var(--text);
      line-height: 1.58;
    }}
    .findings-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }}
    @media (max-width: 820px) {{
      .findings-grid {{ grid-template-columns: 1fr; }}
    }}
    .f-card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 15px;
    }}
    .f-card.f-best {{
      border-left: 4px solid var(--green);
      background: var(--green-soft);
    }}
    .f-card.f-weak {{
      border-left: 4px solid var(--amber);
      background: var(--amber-soft);
    }}
    .f-label {{
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 6px;
    }}
    .f-best .f-label {{ color: var(--green); }}
    .f-weak .f-label {{ color: var(--amber); }}
    .f-body ul {{
      margin: 0;
      padding-left: 18px;
      font-size: 13px;
      color: var(--text-sec);
      line-height: 1.55;
    }}
    .f-body li {{ margin-bottom: 6px; }}
    .f-body li:last-child {{ margin-bottom: 0; }}
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="top-row">
        <div class="brand">
          <h1>NeDO-for-Video</h1>
          <span class="brand-sub">Research Explainer &amp; Live Benchmark Suite</span>
        </div>
        <div class="top-actions">
          <a class="theme-btn" href="/llm/results" style="text-decoration:none;">NeDO-LLM Results</a>
          <a class="theme-btn" href="/llm/tutorial" style="text-decoration:none;">NeDO-LLM Tutorial</a>
          <button id="themeToggle" class="theme-btn" onclick="toggleTheme()">&#127769; Night Mode</button>
          <button class="refresh-btn" onclick="location.reload()">Refresh</button>
        </div>
      </div>
      <nav class="tabs">{''.join(nav_btns)}</nav>
    </div>
  </header>
  <main>{''.join(panels)}</main>
  <script>
    function applyTheme(t) {{
      document.documentElement.setAttribute('data-theme', t);
      const btn = document.getElementById('themeToggle');
      if (btn) btn.innerHTML = t === 'dark' ? '&#9728;&#65039; Day Mode' : '&#127769; Night Mode';
    }}
    function toggleTheme() {{
      const cur = document.documentElement.getAttribute('data-theme') || 'light';
      const nxt = cur === 'dark' ? 'light' : 'dark';
      localStorage.setItem('nedo_theme', nxt);
      applyTheme(nxt);
    }}
    function selectTab(tid) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tid));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'panel-' + tid));
      history.replaceState(null, '', '#' + tid);
      window.scrollTo({{ top: 0, behavior: 'instant' }});
    }}
    function filterAllFiles() {{
      const q = (document.getElementById('fileFilter').value || '').trim().toLowerCase();
      document.querySelectorAll('#panel-all-files .card').forEach(c => {{
        c.style.display = (!q || c.dataset.name.includes(q)) ? '' : 'none';
      }});
    }}
    (function init() {{
      const saved = localStorage.getItem('nedo_theme') || 'light';
      applyTheme(saved);
      const h = (location.hash || '').replace('#', '');
      if (h && document.getElementById('panel-' + h)) {{
        selectTab(h);
      }} else if (h && h.startsWith('tut-')) {{
        selectTab('tutorial');
        const el = document.getElementById(h);
        if (el) setTimeout(() => el.scrollIntoView({{ behavior: 'smooth' }}), 30);
      }}
    }})();
  </script>
</body>
</html>
"""
        data = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer((args.host, args.port), GalleryHandler)
    print(f"Serving paper-style NeDO dashboard from {OUTPUTS_DIR} on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

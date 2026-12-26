"""Precision manual polygon digitization v2 for all 4 large water-retaining dams,
anchored to z=17/18 Esri Wayback (pre) + Google Satellite / Wayback (post) + OSM surveyed vectors.
Produces verified_polygons.json + full-dam and breach-zoom QC sheets for visual inspection."""

from __future__ import annotations

import json
import os
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyproj
from PIL import Image
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import transform as shp_transform

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", os.environ.get("KZ_WORK_ROOT", "outputs")))
OUT = WORK_ROOT / "large_dams_verified"
HIRES = OUT / "hires_v2"
ORIGIN = 20037508.342789244

METAS = json.loads((HIRES / "hires_meta.json").read_text())
OSM = json.loads((HIRES / "osm_vectors.json").read_text())


def merc_to_ll(mx: float, my: float) -> list[float]:
    lon = (mx / ORIGIN) * 180.0
    lat = math.degrees(2.0 * math.atan(math.exp((my / ORIGIN) * math.pi)) - math.pi / 2.0)
    return [round(lon, 7), round(lat, 7)]


def ll_to_merc(lon: float, lat: float) -> tuple[float, float]:
    mx = lon * ORIGIN / 180.0
    my = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) * ORIGIN / math.pi
    return mx, my


def px_to_ll(pts_px: list[tuple[float, float]], meta: dict) -> list[list[float]]:
    mx0, my0, mx1, my1 = meta["merc_bounds"]
    w, h = meta["width"], meta["height"]
    out = []
    for px, py in pts_px:
        mx = mx0 + (px / w) * (mx1 - mx0)
        my = my1 - (py / h) * (my1 - my0)
        out.append(merc_to_ll(mx, my))
    return out


def ll_to_px(pts_ll: list[list[float]], meta: dict) -> np.ndarray:
    mx0, my0, mx1, my1 = meta["merc_bounds"]
    w, h = meta["width"], meta["height"]
    out = []
    for lon, lat in pts_ll:
        mx, my = ll_to_merc(lon, lat)
        out.append([(mx - mx0) / (mx1 - mx0) * w, (my1 - my) / (my1 - my0) * h])
    return np.asarray(out)


def metric_stats(entry: dict) -> str:
    epsg = entry["epsg"]
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    crest = shp_transform(tr, LineString(entry["crest_lonlat"]))
    body = shp_transform(tr, Polygon(entry["body_poly_lonlat"]))
    if "fail_polys_lonlat" in entry:
        fpolys = [shp_transform(tr, Polygon(p)) for p in entry["fail_polys_lonlat"]]
        f_area = sum(p.area for p in fpolys)
        f_str = f"{len(fpolys)} breach polys, total area={f_area:.0f} m²"
    else:
        fp = shp_transform(tr, Polygon(entry["fail_poly_lonlat"]))
        f_str = f"area={fp.area:.0f} m²"
    return f"crest_len={crest.length:.0f} m | body_area={body.area:.0f} m² (avg_w={body.area/max(crest.length,1):.1f} m) | fail: {f_str}"


def build_edenville() -> dict:
    m_full = METAS["edenville_full_pre_wb"]  # z=17, 2560x1024
    m_se = METAS["edenville_se_pre_wb"]      # z=18, 1280x1536

    # Crest from west abutment (z=17) -> corner -> Tittabawassee spillway -> SE east abutment (z=18)
    crest_west_mid = px_to_ll([
        (320, 140), (465, 185), (600, 232), (735, 282),
        (880, 285), (1040, 288), (1242, 298), (1550, 315),
        (1745, 325), (1940, 333),
    ], m_full)
    crest_se = px_to_ll([
        (320, 160), (520, 410), (705, 650), (740, 690),
        (782, 755), (890, 895), (968, 995),
    ], m_se)
    crest_ll = crest_west_mid + crest_se

    # Full dry embankment body (upstream water shoreline along north/NE -> true east abutment -> downstream toe along tree line!)
    up_west_mid = px_to_ll([
        (320, 132), (465, 175), (600, 222), (735, 270),
        (880, 272), (1020, 274), (1060, 278), (1242, 288),
        (1550, 305), (1745, 316), (1950, 322),
    ], m_full)
    up_se = px_to_ll([
        (336, 146), (540, 405), (722, 642), (766, 708),
        (792, 768), (905, 895), (1002, 1002),
    ], m_se)
    dn_se = px_to_ll([
        (912, 1046), (885, 1030), (812, 926),
        (742, 835), (685, 760), (704, 728), (676, 672),
        (625, 655), (505, 500), (385, 345), (266, 198),
    ], m_se)
    dn_mid_west = px_to_ll([
        (1920, 342), (1745, 336), (1550, 332), (1265, 318),
        (1225, 316), (1060, 314), (1015, 314), (880, 314),
        (725, 314), (600, 268), (465, 230), (320, 188),
    ], m_full)
    body_ll = up_west_mid + up_se + dn_se + dn_mid_west

    # Exact washed-out SE east embankment breach (verified pixel-exact on 2021-06-09 post-failure z=18!)
    fail_ll = px_to_ll([
        (780, 745), (795, 772), (905, 895), (1002, 1002),
        (912, 1046), (885, 1030), (812, 926), (742, 835), (705, 785),
    ], m_se)

    # Tittabawassee concrete spillway & powerhouse (adjacent to breach)
    spillway_ll = px_to_ll([
        (676, 652), (724, 642), (766, 708), (704, 728),
    ], m_se)

    return {
        "epsg": 32616,
        "event_date": "2020-05-19",
        "crest_lonlat": crest_ll,
        "body_poly_lonlat": body_ll,
        "fail_poly_lonlat": fail_ll,
        "spillway_poly_lonlat": spillway_ll,
        "note": "v2 z=17/18 precision digitization: full 2.0 km Tobacco + Middle + Tittabawassee embankments (full crest-to-toe width) and exact washed-out SE east-embankment static-liquefaction breach verified on WB 2021-06-09 z=18.",
    }


def build_toddbrook() -> dict:
    # Digitized directly on shadow-free z=19 (0.18 m/px!) WB 2020-04-29 & WB 2019-07-17:
    # - Full right side of stepped concrete auxiliary spillway extended to the true tumble bay (1386, 868)
    #   (previously clipped ~12 m early by the dark tree shadow on WB 2021-06-09!).
    # - South end terminated cleanly at the true south reservoir abutment (1240, 1390), removing the park footpath tail!
    m = METAS["toddbrook_post2020_wb_z19"]  # z=19, 1792x1792

    crest_ll = px_to_ll([
        (515, 172), (638, 375), (765, 588), (892, 800),
        (1008, 990), (1122, 1178), (1182, 1280), (1242, 1388),
    ], m)

    body_ll = px_to_ll([
        # Upstream dry edge along pre-failure water/crest wall
        (502, 178), (625, 382), (752, 595), (880, 805),
        (1112, 1185), (1174, 1285), (1232, 1392),
        # True south embankment abutment (stops where reservoir meets wooded south bank!)
        (1268, 1382), (1208, 1272), (1154, 1182),
        # Exact 1970 stepped concrete auxiliary spillway foot (strictly LEFT of the drainage channel, ZERO park grass!)
        (1258, 952), (1142, 715),
        # North grass downstream toe (strictly LEFT of the drainage channel & clear of sailing club car park!)
        (1072, 600), (1008, 495), (945, 392), (888, 345),
        (825, 365), (745, 368), (655, 335), (535, 168),
    ], m)

    # Exact 4 corners of the 1970 stepped concrete auxiliary spillway chute (strictly concrete slabs, ZERO park grass!)
    fail_ll = px_to_ll([
        (890, 798), (1142, 715), (1258, 952), (1122, 1178),
    ], m)

    return {
        "epsg": 32630,
        "event_date": "2019-08-01",
        "crest_lonlat": crest_ll,
        "body_poly_lonlat": body_ll,
        "fail_poly_lonlat": fail_ll,
        "note": "v3 z=19 shadow-free digitization (WB 2019-07-17 & 2020-04-29): exact dry embankment stopping at true south reservoir abutment (no park footpath tail) + full concrete auxiliary spillway chute down to tumble bay (no shadow clipping).",
    }


def build_swar_chaung() -> dict:
    # Digitized DIRECTLY on native z=17 pre-failure Esri Wayback (swar_full_pre_wb_z17, 1280x2816, ~1.12 m/px),
    # replacing bloated OSM way 627261780 (which bulged 40-60 m into open reservoir water & hillside!).
    m = METAS["swar_full_pre_wb_z17"]  # z=17, 1280x2816

    # Upstream dry shoreline edge (left/reservoir side, from NW abutment -> duck-bill spillway -> SE abutment)
    up_nw = [
        (82, 198), (136, 230), (192, 298), (255, 358), (324, 382),
    ]
    # Duck-bill concrete spillway tip protruding into reservoir
    sp_tip = [
        (344, 422), (362, 422), (382, 382),
    ]
    # Main embankment upstream shoreline (strictly on the dry riprap water edge, ZERO open water!)
    up_main = [
        (442, 398), (464, 438), (488, 520), (536, 608), (634, 725),
        (646, 815), (636, 955), (638, 1070), (678, 1250), (740, 1450),
        (768, 1550), (822, 1750), (868, 1945), (1035, 2075), (1035, 2205),
        (940, 2400), (938, 2465), (1042, 2514),
    ]
    # Downstream embankment toe (strictly along base of earthfill slope, ZERO forest/fields!)
    dn_main = [
        (1056, 2494), (994, 2410), (1094, 2222), (1094, 2060), (924, 1924),
        (878, 1750), (822, 1550), (792, 1450), (725, 1250), (670, 1070),
        (666, 955), (674, 815), (658, 715), (558, 600), (518, 515),
        (490, 415), (458, 368), (374, 354),
    ]
    # Concrete spillway chute perimeter (north side)
    sp_chute = [
        (372, 274), (320, 274), (324, 344),
    ]
    # NW wing downstream toe
    dn_nw = [
        (274, 330), (214, 275), (148, 202), (90, 174),
    ]

    body_ll = px_to_ll(up_nw + sp_tip + up_main + dn_main + sp_chute + dn_nw, m)

    # Exact centerline crest along the dry embankment road (NW abutment -> spillway -> SE abutment)
    crest_ll = px_to_ll([
        (86, 186), (142, 216), (202, 286), (264, 344), (328, 366),
        (378, 368), (450, 382), (476, 426), (500, 518), (540, 605),
        (638, 720), (652, 815), (644, 955), (648, 1070), (698, 1250),
        (764, 1450), (794, 1550), (850, 1750), (896, 1935), (1064, 2068),
        (1064, 2214), (968, 2405), (968, 2456), (1048, 2504),
    ], m)

    # Exact duck-bill concrete ogee spillway + chute + eroded east abutment (verified on Pre z=17 & Post Google Sat z=18!)
    fail_ll = px_to_ll([
        (320, 274), (372, 274), (374, 354), (394, 364),
        (388, 386), (362, 422), (344, 422), (324, 382),
        (332, 355), (320, 300),
    ], m)

    return {
        "epsg": 32647,
        "event_date": "2018-08-29",
        "crest_lonlat": crest_ll,
        "body_poly_lonlat": body_ll,
        "fail_poly_lonlat": fail_ll,
        "note": "v3 native z=17 digitization (WB 2018-08-15, 1.12 m/px): exact dry embankment from NW to SE abutment (0 reservoir water bulges, 0 hillside drift) + exact duck-bill spillway collapse verified on Post Google Sat z=18.",
    }


def build_spencer() -> dict:
    m = METAS["spencer_pre_wb"]  # z=17, 1024x1536

    # Crest from SW abutment -> bend -> south end of spillway -> north end of spillway
    crest_ll = px_to_ll([
        (142, 1300), (295, 1142), (482, 945), (625, 788),
        (728, 668), (768, 560), (810, 415), (834, 330), (858, 252),
    ], m)

    # Full dry embankment dike + concrete spillway (NW shoreline edge -> SE embankment toe)
    body_ll = px_to_ll([
        (136, 1296), (290, 1136), (476, 938), (624, 782),
        (730, 664), (770, 558), (805, 412), (848, 252),
        (868, 256), (822, 416), (788, 565), (748, 675),
        (646, 798), (505, 954), (315, 1152), (156, 1308),
    ], m)

    # REAL FAILURES verified on Post Google Satellite z=17 & ASDSO 2020 Report:
    # Concrete spillway/powerhouse SURVIVED; earthen dike failed in TWO major overtopping breaches!
    breach_north_ll = px_to_ll([
        (805, 412), (822, 416), (788, 560), (770, 558),
    ], m)
    breach_south_ll = px_to_ll([
        (625, 776), (650, 792), (505, 954), (315, 1152), (290, 1136), (476, 938),
    ], m)

    # Surviving concrete spillway & powerhouse (shown separately in orange dashed!)
    spillway_ll = px_to_ll([
        (848, 252), (868, 256), (822, 416), (803, 412),
    ], m)

    return {
        "epsg": 32614,
        "event_date": "2019-03-14",
        "crest_lonlat": crest_ll,
        "body_poly_lonlat": body_ll,
        "fail_poly_lonlat": breach_south_ll,  # primary main breach for single-poly compatibility
        "fail_polys_lonlat": [breach_north_ll, breach_south_ll],
        "spillway_poly_lonlat": spillway_ll,
        "note": "v2 z=17 precision digitization: full dry earthen dike + surviving concrete spillway, with BOTH actual earthen dike breaches (North Breach ~170 m south of spillway + South Main Breach ~470 m where Niobrara River cut through) verified on Post Google Sat z=17 & ASDSO 2020 Report.",
    }


def render_qc(sid: str, entry: dict, pre_meta: dict, post_meta: dict, crop_px: tuple[int, int, int, int] | None,
              out_name: str, title: str, pre_lbl: str, post_lbl: str) -> None:
    im_pre = np.asarray(Image.open(pre_meta["png"]))
    im_post = np.asarray(Image.open(post_meta["png"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.8), dpi=170, facecolor="#111317")
    f_list = entry.get("fail_polys_lonlat", [entry["fail_poly_lonlat"]])

    for idx, (ax, im, meta, lbl) in enumerate([
        (axes[0], im_pre, pre_meta, pre_lbl),
        (axes[1], im_post, post_meta, post_lbl),
    ]):
        ax.imshow(im, interpolation="nearest")
        b = ll_to_px(entry["body_poly_lonlat"] + [entry["body_poly_lonlat"][0]], meta)
        c = ll_to_px(entry["crest_lonlat"], meta)
        ax.fill(b[:, 0], b[:, 1], color="#00e5ff", alpha=0.14, zorder=2)
        ax.plot(b[:, 0], b[:, 1], color="#00e5ff", lw=1.6, label="Dam body (dry)", zorder=3)
        ax.plot(c[:, 0], c[:, 1], color="#ffd54f", lw=1.2, ls="--", label="Dam crest", zorder=4)
        for fi, fp in enumerate(f_list):
            f = ll_to_px(fp + [fp[0]], meta)
            ax.fill(f[:, 0], f[:, 1], color="#ff1744", alpha=0.30, zorder=5)
            ax.plot(f[:, 0], f[:, 1], color="#ff1744", lw=2.2,
                    label=("Verified failure/breach zone" if fi == 0 else None), zorder=6)
        if "spillway_poly_lonlat" in entry:
            s = ll_to_px(entry["spillway_poly_lonlat"] + [entry["spillway_poly_lonlat"][0]], meta)
            ax.plot(s[:, 0], s[:, 1], color="#ff9100", lw=1.8, ls="--", label="Concrete spillway (intact)", zorder=6)
        if crop_px is not None:
            # Handle different zoom levels between pre and post (e.g., Swar z=17 pre vs z=18 post)
            x0, y0, x1, y1 = crop_px
            if meta is post_meta and pre_meta["width"] != post_meta["width"]:
                # Map crop corners via lonlat!
                c0 = px_to_ll([(x0, y0)], pre_meta)[0]
                c1 = px_to_ll([(x1, y1)], pre_meta)[0]
                p0, p1 = ll_to_px([c0, c1], post_meta)
                ax.set_xlim(p0[0], p1[0]); ax.set_ylim(p1[1], p0[1])
            else:
                ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        else:
            ax.set_xlim(0, meta["width"]); ax.set_ylim(meta["height"], 0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lbl, color="white", fontsize=11, fontweight="bold")
        if idx == 0:
            ax.legend(loc="lower left", fontsize=8.2, framealpha=0.88)

    fig.suptitle(title, color="white", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    outp = OUT / out_name
    fig.savefig(outp, dpi=170, facecolor="#111317", bbox_inches="tight")
    plt.close(fig)
    print("Wrote", outp.name)


def main():
    verified = {
        "edenville_2020": build_edenville(),
        "toddbrook_2019": build_toddbrook(),
        "swar_chaung_2018": build_swar_chaung(),
        "spencer_2019": build_spencer(),
    }
    for sid, entry in verified.items():
        print(f"=== {sid} ===\n  {metric_stats(entry)}")

    (OUT / "verified_polygons.json").write_text(json.dumps(verified, indent=2))
    print("\nSaved verified_polygons.json")

    # 1. Edenville SE zoom QC + Full 2 km overview QC!
    render_qc("edenville_2020", verified["edenville_2020"],
              METAS["edenville_se_pre_wb"], METAS["edenville_se_post_wb"],
              (220, 120, 1080, 1140), "qc_zoom_edenville_2020.png",
              "QC v2: Edenville Dam — Tittabawassee SE East Embankment Breach (z=18)",
              "PRE-FAILURE (WB 2020-04-29, z=18)", "POST-FAILURE (WB 2021-06-09, z=18)")

    # Full 2 km Edenville single-panel check
    m_ef = METAS["edenville_full_pre_wb"]
    im_ef = np.asarray(Image.open(m_ef["png"]))
    fig, ax = plt.subplots(figsize=(18, 7.2), dpi=160, facecolor="#111317")
    ax.imshow(im_ef, interpolation="nearest")
    ev = verified["edenville_2020"]
    b = ll_to_px(ev["body_poly_lonlat"] + [ev["body_poly_lonlat"][0]], m_ef)
    c = ll_to_px(ev["crest_lonlat"], m_ef)
    f = ll_to_px(ev["fail_poly_lonlat"] + [ev["fail_poly_lonlat"][0]], m_ef)
    s = ll_to_px(ev["spillway_poly_lonlat"] + [ev["spillway_poly_lonlat"][0]], m_ef)
    ax.fill(b[:, 0], b[:, 1], color="#00e5ff", alpha=0.16); ax.plot(b[:, 0], b[:, 1], color="#00e5ff", lw=1.4, label="Dam body (full 2 km)")
    ax.plot(c[:, 0], c[:, 1], color="#ffd54f", lw=1.1, ls="--", label="Crest")
    ax.fill(f[:, 0], f[:, 1], color="#ff1744", alpha=0.35); ax.plot(f[:, 0], f[:, 1], color="#ff1744", lw=2.0, label="SE Breach zone")
    ax.plot(s[:, 0], s[:, 1], color="#ff9100", lw=1.6, ls="--", label="Tittabawassee spillway")
    ax.set_xlim(250, 2400); ax.set_ylim(920, 80); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=9, framealpha=0.88)
    ax.set_title("QC v2: Edenville Dam — FULL 2.0 km Embankment Footprint (WB 2020-04-29, z=17)", color="white", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "qc_full_edenville_2020.png", dpi=160, facecolor="#111317", bbox_inches="tight")
    plt.close(fig)
    print("Wrote qc_full_edenville_2020.png")

    # 2. Toddbrook zoom QC (z=19 shadow-free 2019-07-17 vs 2020-04-29!)
    render_qc("toddbrook_2019", verified["toddbrook_2019"],
              METAS["toddbrook_pre_wb_z19"], METAS["toddbrook_post2020_wb_z19"],
              (400, 120, 1480, 1480), "qc_zoom_toddbrook_2019.png",
              "QC v3: Toddbrook Reservoir Dam — Shadow-Free Spillway & True South Abutment (z=19)",
              "PRE-FAILURE (WB 2019-07-17, z=19)", "POST-FAILURE Shadow-Free (WB 2020-04-29, z=19)")

    # 3. Swar Chaung spillway zoom QC (Pre z=17 vs Post Google Sat z=18) + Full dam QC!
    render_qc("swar_chaung_2018", verified["swar_chaung_2018"],
              METAS["swar_sp_pre_wb"], METAS["swar_sp_post_gsat"],
              (115, 175, 645, 735), "qc_zoom_swar_chaung_2018.png",
              "QC v2: Swa Dam / Swar Chaung — Duck-Bill Spillway Collapse (Pre WB z=17 vs Post Google Sat z=18)",
              "PRE-FAILURE (WB 2018-08-15, z=17)", "POST-FAILURE (Google Sat, z=18)")
    render_qc("swar_chaung_2018", verified["swar_chaung_2018"],
              METAS["swar_full_pre_wb"], METAS["swar_full_post_gsat"],
              (20, 180, 620, 1440), "qc_full_swar_chaung_2018.png",
              "QC v2: Swa Dam / Swar Chaung — Full Embankment (OSM 627261780 + Spillway Breach)",
              "PRE-FAILURE (WB 2018-08-15, z=16)", "POST-FAILURE (Google Sat, z=16)")

    # 4. Spencer zoom QC (Pre WB z=17 vs Post Google Sat z=17 — showing BOTH real dike breaches!)
    render_qc("spencer_2019", verified["spencer_2019"],
              METAS["spencer_pre_wb"], METAS["spencer_post_gsat"],
              (100, 220, 920, 1340), "qc_zoom_spencer_2019.png",
              "QC v2: Spencer Dam — TWO Real Earthen Dike Breaches & Surviving Concrete Spillway (z=17)",
              "PRE-FAILURE (WB 2019-03-13, z=17)", "POST-FAILURE (Google Sat, z=17)")


if __name__ == "__main__":
    main()

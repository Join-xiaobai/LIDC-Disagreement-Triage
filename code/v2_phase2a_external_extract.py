#!/usr/bin/env python3
"""
Phase 2a-External: Resumable Low-Memory Streaming Extractor for External Lung CT Validation Cohorts.

Extracts matching 1.0 mm isotropic 64x64x64 HU crops + 38 pure objective 3D radiomics features
(identical schema to v2_phase2a_stream_extract.py) from two official NCI IDC external cohorts:
1. SPIE-AAPM LUNGx (`spie_aapm_lung_ct_challenge`): 70 Philips CT scans, 73 pathologically
   confirmed lung nodules (Benign vs Primary Lung Cancer) + DICOM SEG 3D masks.
2. NSCLC-Radiomics-Interobserver1 (`nsclc_radiomics_interobserver1`): 21 multi-observer CT scans
   with independent physician GTV contours (RTSTRUCT) -> exact multi-observer 3D Dice & volume CV.

Safe for 2 GB RAM CPU-only containers (reads lightweight idc_lung_index.parquet, int16 volumes).
"""

import os
import gc
import sys
import json
import time
import glob
import math
import shutil
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage
from skimage.draw import polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_phase2a_stream_extract import (
    download_series_s5cmd,
    extract_objective_radiomics,
)

warnings.filterwarnings("ignore")


def load_dicom_volume_with_sop(dcm_dir: str):
    """Load CT DICOM volume as int16 HU along with z positions, SOPInstanceUIDs, and InstanceNumbers."""
    dcm_paths = glob.glob(os.path.join(dcm_dir, "**", "*.dcm"), recursive=True)
    if not dcm_paths:
        raise RuntimeError("No DICOM files found")

    slices = []
    for p in dcm_paths:
        try:
            ds = pydicom.dcmread(p, force=True)
            if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "PixelData"):
                continue
            z = float(ds.ImagePositionPatient[2])
            inst_num = int(getattr(ds, "InstanceNumber", -1))
            sop_uid = str(getattr(ds, "SOPInstanceUID", ""))
            slices.append((z, inst_num, sop_uid, ds))
        except Exception:
            continue

    if len(slices) < 5:
        raise RuntimeError(f"Too few valid CT slices: {len(slices)}")

    slices.sort(key=lambda x: x[0])
    dedup = []
    seen_z = []
    for item in slices:
        if seen_z and abs(item[0] - seen_z[-1]) < 1e-4:
            continue
        seen_z.append(item[0])
        dedup.append(item)

    z_positions = np.array([x[0] for x in dedup], dtype=np.float64)
    inst_nums = np.array([x[1] for x in dedup], dtype=np.int32)
    sop_to_zidx = {x[2]: idx for idx, x in enumerate(dedup) if x[2]}

    ds0 = dedup[0][3]
    ps = getattr(ds0, "PixelSpacing", [1.0, 1.0])
    spacing_row, spacing_col = float(ps[0]), float(ps[1])
    st = getattr(ds0, "SliceThickness", None)
    slice_thickness = float(st) if st is not None else float(np.median(np.diff(z_positions)))
    z_spacing_med = float(np.median(np.diff(z_positions))) if len(z_positions) > 1 else slice_thickness

    def _safe_str(attr):
        val = getattr(ds0, attr, None)
        if val is None:
            return ""
        if isinstance(val, (list, tuple)):
            return ",".join(str(v) for v in val)
        return str(val).strip()

    def _safe_float(attr):
        val = getattr(ds0, attr, None)
        try:
            return float(val) if val is not None else np.nan
        except Exception:
            return np.nan

    meta = {
        "dicom_manufacturer": _safe_str("Manufacturer"),
        "dicom_model_name": _safe_str("ManufacturerModelName"),
        "dicom_convolution_kernel": _safe_str("ConvolutionKernel"),
        "dicom_kvp": _safe_float("KVP"),
        "dicom_tube_current": _safe_float("XRayTubeCurrent"),
        "dicom_slice_thickness": slice_thickness,
        "dicom_z_spacing_med": z_spacing_med,
        "dicom_pixel_spacing_row": spacing_row,
        "dicom_pixel_spacing_col": spacing_col,
        "dicom_num_slices": int(len(dedup)),
        "dicom_rows": int(getattr(ds0, "Rows", 512)),
        "dicom_cols": int(getattr(ds0, "Columns", 512)),
    }

    H, W = ds0.pixel_array.shape
    vol = np.empty((len(dedup), H, W), dtype=np.int16)
    for idx, (_, _, _, ds) in enumerate(dedup):
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        vol[idx] = np.clip(np.rint(arr * slope + intercept), -2048, 4095).astype(np.int16)

    # Image orientation / origin for physical-to-voxel mapping (used by RTSTRUCT)
    ipp0 = [float(v) for v in ds0.ImagePositionPatient]
    iop = [float(v) for v in getattr(ds0, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
    geom = {
        "origin_x": ipp0[0],
        "origin_y": ipp0[1],
        "row_dir": iop[:3],
        "col_dir": iop[3:6],
    }
    return vol, z_positions, inst_nums, sop_to_zidx, meta, geom


def parse_dicom_seg_masks(seg_dir: str, Z: int, H: int, W: int, z_positions: np.ndarray, sop_to_zidx: dict):
    """Parse one or more DICOM SEG files into a list of (mask_3d_bbox, z0, r0, c0, centroid_zrc) objects."""
    seg_paths = glob.glob(os.path.join(seg_dir, "**", "*.dcm"), recursive=True)
    seg_objects = []
    for sp in seg_paths:
        try:
            ds = pydicom.dcmread(sp, force=True)
            if not hasattr(ds, "PixelData") or not hasattr(ds, "PerFrameFunctionalGroupsSequence"):
                continue
            frames = ds.pixel_array
            if frames.ndim == 2:
                frames = frames[None, :, :]
            per_frame = ds.PerFrameFunctionalGroupsSequence
            # Group frames by ReferencedSegmentNumber
            seg_slices = {}
            for f_idx, fg in enumerate(per_frame):
                seg_num = 1
                if hasattr(fg, "SegmentIdentificationSequence"):
                    seg_num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
                z_idx = None
                if hasattr(fg, "DerivationImageSequence"):
                    try:
                        ref_sop = str(fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
                        z_idx = sop_to_zidx.get(ref_sop, None)
                    except Exception:
                        z_idx = None
                if z_idx is None and hasattr(fg, "PlanePositionSequence"):
                    try:
                        fz = float(fg.PlanePositionSequence[0].ImagePositionPatient[2])
                        diffs = np.abs(z_positions - fz)
                        if diffs.min() < 3.0:
                            z_idx = int(np.argmin(diffs))
                    except Exception:
                        z_idx = None
                if z_idx is not None and f_idx < len(frames):
                    seg_slices.setdefault(seg_num, []).append((z_idx, frames[f_idx] > 0))

            for seg_num, sl_list in seg_slices.items():
                z_indices = [s[0] for s in sl_list]
                z0, z1 = max(0, min(z_indices) - 1), min(Z, max(z_indices) + 2)
                full_z = np.zeros((z1 - z0, H, W), dtype=np.uint8)
                for zi, fr in sl_list:
                    if fr.shape == (H, W):
                        full_z[zi - z0] |= fr.astype(np.uint8)
                nz = np.argwhere(full_z > 0)
                if len(nz) < 4:
                    continue
                r0, r1 = max(0, int(nz[:, 1].min()) - 2), min(H, int(nz[:, 1].max()) + 3)
                c0, c1 = max(0, int(nz[:, 2].min()) - 2), min(W, int(nz[:, 2].max()) + 3)
                local_m = full_z[:, r0:r1, c0:c1].copy()
                cz = float(nz[:, 0].mean() + z0)
                cy = float(nz[:, 1].mean())
                cx = float(nz[:, 2].mean())
                seg_objects.append({
                    "mask": local_m,
                    "z0": z0, "r0": r0, "c0": c0,
                    "centroid_zrc": (cz, cy, cx),
                    "seg_num": seg_num,
                })
        except Exception:
            continue
    return seg_objects


def resample_crop_64(vol_hu, z_positions, local_mask, z0, r0, c0, cz_idx, cy_idx, cx_idx, spacing_row, spacing_col, step_mm=1.0):
    Z = vol_hu.shape[0]
    offs = (np.arange(64, dtype=np.float64) - 31.5) * step_mm
    z_center_mm = float(np.interp(cz_idx, np.arange(Z), z_positions))
    z_grid_1d = np.interp(z_center_mm + offs, z_positions, np.arange(Z, dtype=np.float64), left=-10.0, right=Z + 10.0)
    y_grid_1d = cy_idx + offs / spacing_row
    x_grid_1d = cx_idx + offs / spacing_col
    zz, yy, xx = np.meshgrid(z_grid_1d, y_grid_1d, x_grid_1d, indexing="ij")

    hu_64_f = ndimage.map_coordinates(vol_hu, [zz, yy, xx], output=np.float32, order=1, mode="constant", cval=-1000.0)
    hu_64 = np.clip(np.rint(hu_64_f), -1200, 1600).astype(np.int16)
    mask_64 = ndimage.map_coordinates(local_mask, [zz - z0, yy - r0, xx - c0], order=0, mode="constant", cval=0).astype(np.uint8)
    return hu_64, mask_64, z_center_mm


def process_lungx_patient(task):
    pid, ct_suid, ct_url, ct_cnt, seg_urls, nod_rows, s5cmd_bin, s5_workers, out_dir, tmp_root = task
    meta_dir = os.path.join(out_dir, "meta")
    crops_dir = os.path.join(out_dir, "crops")
    meta_path = os.path.join(meta_dir, f"{pid}.json")
    if os.path.exists(meta_path):
        return {"status": "skipped", "id": pid, "n": 0}

    t0 = time.time()
    tmp_dir = os.path.join(tmp_root, f"lx_{pid}_{os.getpid()}")
    ct_dir = os.path.join(tmp_dir, "ct")
    seg_dir = os.path.join(tmp_dir, "seg")
    try:
        ok, err = download_series_s5cmd(s5cmd_bin, ct_url, ct_dir, expected_instances=ct_cnt, s5_workers=s5_workers)
        dcms = glob.glob(os.path.join(ct_dir, "**", "*.dcm"), recursive=True)
        if (not ok) or (ct_cnt > 0 and len(dcms) < ct_cnt):
            return {"status": "incomplete_download", "id": pid, "error": f"{len(dcms)}/{ct_cnt}; {err}"}

        # Download SEG series (tiny, 1 file each)
        for idx_s, (surl, scnt) in enumerate(seg_urls):
            download_series_s5cmd(s5cmd_bin, surl, os.path.join(seg_dir, f"s{idx_s}"), expected_instances=scnt, s5_workers=16, max_attempts=3, stall_timeout_sec=25, max_attempt_sec=120)

        vol_hu, z_positions, inst_nums, sop_to_zidx, dcm_meta, _ = load_dicom_volume_with_sop(ct_dir)
        Z, H, W = vol_hu.shape
        sr, sc = dcm_meta["dicom_pixel_spacing_row"], dcm_meta["dicom_pixel_spacing_col"]
        seg_objs = parse_dicom_seg_masks(seg_dir, Z, H, W, z_positions, sop_to_zidx)

        records = []
        for nr in nod_rows:
            n_num = int(nr["nodule_number"])
            nod_id = f"{pid}_nod{n_num:02d}"
            xy_str = str(nr["nodule_center_xy_position"]).replace("(", "").replace(")", "")
            parts = [float(v.strip()) for v in xy_str.split(",")]
            cx_clin, cy_clin = parts[0], parts[1]  # LUNGx format: x=col, y=row
            img_num = int(nr["nodule_center_image"])
            # Map InstanceNumber to z_idx
            matches = np.where(inst_nums == img_num)[0]
            cz_clin = float(matches[0]) if len(matches) > 0 else float(np.clip(img_num - 1, 0, Z - 1))

            # Match closest DICOM SEG object within 25 mm
            best_seg = None
            best_dist = 1e9
            for so in seg_objs:
                sz, sy, sx = so["centroid_zrc"]
                dz = abs(float(np.interp(sz, np.arange(Z), z_positions)) - float(np.interp(cz_clin, np.arange(Z), z_positions)))
                dy = (sy - cy_clin) * sr
                dx = (sx - cx_clin) * sc
                dist_mm = math.sqrt(dz * dz + dy * dy + dx * dx)
                if dist_mm < best_dist:
                    best_dist = dist_mm
                    best_seg = so

            if best_seg is not None and best_dist <= 25.0:
                sz, sy, sx = best_seg["centroid_zrc"]
                hu_64, mask_64, z_c_mm = resample_crop_64(
                    vol_hu, z_positions, best_seg["mask"], best_seg["z0"], best_seg["r0"], best_seg["c0"],
                    sz, sy, sx, sr, sc, step_mm=1.0
                )
                mask_src = f"dicom_seg(dist={best_dist:.1f}mm)"
            else:
                # Fallback: crop at clinical coordinate and segment nodule inside central 12mm sphere using HU > -550
                dummy = np.zeros((3, 3, 3), dtype=np.uint8)
                hu_64, _, z_c_mm = resample_crop_64(
                    vol_hu, z_positions, dummy, 0, 0, 0, cz_clin, cy_clin, cx_clin, sr, sc, step_mm=1.0
                )
                zz, yy, xx = np.ogrid[:64, :64, :64]
                sph = ((zz - 32) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2) <= 100  # 10mm radius
                cand = sph & (hu_64 > -550)
                lbl, nlab = ndimage.label(cand)
                c_lbl = lbl[32, 32, 32]
                if c_lbl > 0:
                    mask_64 = (lbl == c_lbl).astype(np.uint8)
                else:
                    mask_64 = (((zz - 32) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2) <= 25).astype(np.uint8)
                mask_src = "fallback_hu_region"

            npz_path = os.path.join(crops_dir, f"{nod_id}.npz")
            np.savez_compressed(npz_path, hu_64=hu_64, mask_64=mask_64)
            rad = extract_objective_radiomics(hu_64, mask_64)

            diag_raw = str(nr["final_diagnosis"]).strip()
            diag_low = diag_raw.lower()
            is_mal = 1 if ("primary" in diag_low or "malignant" in diag_low or "cancer" in diag_low) else 0
            is_strict_mal = 1 if "primary" in diag_low else (0 if "benign" in diag_low else -1)

            records.append({
                "nodule_id": nod_id,
                "patient_id": pid,
                "series_instance_uid": ct_suid,
                "cohort": "LUNGx",
                "final_diagnosis": diag_raw,
                "pathology_malignant": is_mal,
                "pathology_strict_malignant": is_strict_mal,
                "mask_source": mask_src,
                "centroid_z_mm": round(z_c_mm, 3),
                "crop_path": npz_path,
                **dcm_meta,
                **rad,
            })

        with open(meta_path, "w") as f:
            json.dump({"pid": pid, "elapsed_sec": round(time.time() - t0, 2), "nodules": records}, f)
        del vol_hu
        gc.collect()
        return {"status": "ok", "id": pid, "n": len(records)}
    except Exception as exc:
        return {"status": "error", "id": pid, "error": str(exc)[:300]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()


def process_nsclc_interobs_patient(task):
    pid, ct_suid, ct_url, ct_cnt, rt_url, rt_cnt, clin_row, s5cmd_bin, s5_workers, out_dir, tmp_root = task
    meta_dir = os.path.join(out_dir, "meta")
    crops_dir = os.path.join(out_dir, "crops")
    meta_path = os.path.join(meta_dir, f"{pid}.json")
    if os.path.exists(meta_path):
        return {"status": "skipped", "id": pid, "n": 0}

    t0 = time.time()
    tmp_dir = os.path.join(tmp_root, f"ns_{pid}_{os.getpid()}")
    ct_dir = os.path.join(tmp_dir, "ct")
    rt_dir = os.path.join(tmp_dir, "rt")
    try:
        ok, err = download_series_s5cmd(s5cmd_bin, ct_url, ct_dir, expected_instances=ct_cnt, s5_workers=s5_workers)
        dcms = glob.glob(os.path.join(ct_dir, "**", "*.dcm"), recursive=True)
        if (not ok) or (ct_cnt > 0 and len(dcms) < ct_cnt):
            return {"status": "incomplete_download", "id": pid, "error": f"{len(dcms)}/{ct_cnt}; {err}"}

        ok_rt, _ = download_series_s5cmd(s5cmd_bin, rt_url, rt_dir, expected_instances=rt_cnt, s5_workers=16, max_attempts=3, stall_timeout_sec=25, max_attempt_sec=120)
        rt_files = glob.glob(os.path.join(rt_dir, "**", "*.dcm"), recursive=True)
        if not rt_files:
            return {"status": "no_rtstruct", "id": pid, "error": "missing RTSTRUCT"}

        vol_hu, z_positions, _, _, dcm_meta, geom = load_dicom_volume_with_sop(ct_dir)
        Z, H, W = vol_hu.shape
        sr, sc = dcm_meta["dicom_pixel_spacing_row"], dcm_meta["dicom_pixel_spacing_col"]
        ox, oy = geom["origin_x"], geom["origin_y"]

        ds_rt = pydicom.dcmread(rt_files[0], force=True)
        roi_names = {}
        for roi in getattr(ds_rt, "StructureSetROISequence", []):
            roi_names[int(roi.ROINumber)] = str(getattr(roi, "ROIName", "")).strip()

        # Collect multi-observer GTV-1 contours (typically GTV-1_vis1..vis5 or GTV-1_obs1..5)
        obs_contours = []
        z_all, r_all, c_all = [], [], []
        for rc in getattr(ds_rt, "ROIContourSequence", []):
            rnum = int(rc.ReferencedROINumber)
            rname = roi_names.get(rnum, "")
            if "gtv" not in rname.lower():
                continue
            # Prefer primary GTV-1 contours if multiple GTVs exist
            c_list = []
            for cont in getattr(rc, "ContourSequence", []):
                pts = np.array(cont.ContourData, dtype=np.float64).reshape(-1, 3)
                if len(pts) < 3:
                    continue
                cz = float(np.mean(pts[:, 2]))
                diffs = np.abs(z_positions - cz)
                if diffs.min() > max(dcm_meta["dicom_slice_thickness"], 4.0):
                    continue
                zi = int(np.argmin(diffs))
                cc = np.clip((pts[:, 0] - ox) / sc, 0, W - 1)
                rr = np.clip((pts[:, 1] - oy) / sr, 0, H - 1)
                c_list.append((zi, rr, cc))
                z_all.append(zi)
                r_all.extend([int(rr.min()), int(rr.max())])
                c_all.extend([int(cc.min()), int(cc.max())])
            if c_list:
                obs_contours.append((rname, c_list))

        # Filter to GTV-1 observers if available
        gtv1 = [x for x in obs_contours if "gtv-1" in x[0].lower() or "gtv1" in x[0].lower()]
        if len(gtv1) >= 2:
            obs_contours = gtv1
        if len(obs_contours) < 2:
            return {"status": "too_few_observers", "id": pid, "error": f"gtv_rois={[x[0] for x in obs_contours]}"}

        z0, z1 = max(0, min(z_all) - 2), min(Z, max(z_all) + 3)
        r0, r1 = max(0, min(r_all) - 2), min(H, max(r_all) + 3)
        c0, c1 = max(0, min(c_all) - 2), min(W, max(c_all) + 3)
        lz, lr, lc = z1 - z0, r1 - r0, c1 - c0
        n_obs = len(obs_contours)
        obs_masks = np.zeros((n_obs, lz, lr, lc), dtype=np.uint8)
        for oi, (_, c_list) in enumerate(obs_contours):
            for zi, rr, cc in c_list:
                pr, pc = polygon(rr - r0, cc - c0, shape=(lr, lc))
                obs_masks[oi, zi - z0, pr, pc] = 1

        vox_vol = dcm_meta["dicom_z_spacing_med"] * sr * sc
        vols = obs_masks.sum(axis=(1, 2, 3)) * vox_vol
        pair_dices = []
        for a in range(n_obs):
            for b in range(a + 1, n_obs):
                inter = int(np.logical_and(obs_masks[a], obs_masks[b]).sum())
                denom = int(obs_masks[a].sum() + obs_masks[b].sum())
                pair_dices.append(2.0 * inter / denom if denom > 0 else 1.0)

        vote = obs_masks.sum(axis=0)
        cons = (vote >= max(1, int(math.ceil(n_obs / 2.0)))).astype(np.uint8)
        if cons.sum() == 0:
            cons = (vote >= 1).astype(np.uint8)
        union = (vote >= 1).astype(np.uint8)
        inter_all = (vote == n_obs).astype(np.uint8)

        nz = np.argwhere(cons > 0)
        cz_idx, cy_idx, cx_idx = float(nz[:, 0].mean() + z0), float(nz[:, 1].mean() + r0), float(nz[:, 2].mean() + c0)

        # Standard 1mm isotropic 64^3 crop (matching LIDC scale)
        hu_64, mask_64, z_c_mm = resample_crop_64(vol_hu, z_positions, cons, z0, r0, c0, cz_idx, cy_idx, cx_idx, sr, sc, step_mm=1.0)
        npz_path = os.path.join(crops_dir, f"{pid}_gtv1.npz")
        np.savez_compressed(npz_path, hu_64=hu_64, mask_64=mask_64)
        rad = extract_objective_radiomics(hu_64, mask_64)

        rec = {
            "nodule_id": f"{pid}_gtv1",
            "patient_id": pid,
            "series_instance_uid": ct_suid,
            "cohort": "NSCLC-Interobserver1",
            "n_observers": int(n_obs),
            "observer_roi_names": ";".join(x[0] for x in obs_contours),
            "seg_mean_pairwise_dice": round(float(np.mean(pair_dices)), 5),
            "seg_min_pairwise_dice": round(float(np.min(pair_dices)), 5),
            "seg_vol_cv": round(float(np.std(vols, ddof=1) / (np.mean(vols) + 1e-6)), 5),
            "seg_cons_vol_mm3": round(float(cons.sum() * vox_vol), 2),
            "seg_iou_union_inter": round(float(inter_all.sum() / (union.sum() + 1e-6)), 5),
            "histology": str(clin_row.get("histology", "")),
            "overallstage": str(clin_row.get("overallstage", "")),
            "centroid_z_mm": round(z_c_mm, 3),
            "crop_path": npz_path,
            **dcm_meta,
            **rad,
        }
        with open(meta_path, "w") as f:
            json.dump({"pid": pid, "elapsed_sec": round(time.time() - t0, 2), "nodules": [rec]}, f)
        del vol_hu, obs_masks
        gc.collect()
        return {"status": "ok", "id": pid, "n": 1}
    except Exception as exc:
        return {"status": "error", "id": pid, "error": str(exc)[:300]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()


def merge_cohort(meta_dir: str, out_csv: str):
    rows = []
    for fp in sorted(glob.glob(os.path.join(meta_dir, "*.json"))):
        try:
            rows.extend(json.load(open(fp)).get("nodules", []))
        except Exception:
            continue
    if rows:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_dir", type=str, required=True)
    parser.add_argument("--s5cmd_bin", type=str, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--s5_workers", type=int, default=64)
    parser.add_argument("--cohort", type=str, default="both", choices=["lungx", "nsclc", "both"])
    args = parser.parse_args()

    idc_df = pd.read_parquet(os.path.join(args.v2_dir, "data", "idc_lung_index.parquet"))
    clin_dir = os.path.join(args.v2_dir, "external", "clinical")
    tmp_root = os.path.join(args.v2_dir, "tmp_stream_ext")
    os.makedirs(tmp_root, exist_ok=True)

    if args.cohort in ["lungx", "both"]:
        print("\n=== Extracting External Cohort 1: SPIE-AAPM LUNGx (70 patients / 73 nodules) ===", flush=True)
        lx_dir = os.path.join(args.v2_dir, "external", "lungx")
        os.makedirs(os.path.join(lx_dir, "meta"), exist_ok=True)
        os.makedirs(os.path.join(lx_dir, "crops"), exist_ok=True)

        lx_clin = pd.read_parquet(os.path.join(clin_dir, "spie_aapm_lung_ct_challenge_clinical.parquet"))
        lx_ct = idc_df[(idc_df.collection_id == "spie_aapm_lung_ct_challenge") & (idc_df.Modality == "CT")]
        lx_seg = idc_df[(idc_df.collection_id == "spie_aapm_lung_ct_challenge") & (idc_df.Modality == "SEG")]

        tasks = []
        for pid, grp in lx_clin.groupby("dicom_patient_id"):
            ct_sub = lx_ct[lx_ct.PatientID == pid]
            if ct_sub.empty:
                continue
            ct_row = ct_sub.sort_values("instanceCount", ascending=False).iloc[0]
            seg_sub = lx_seg[lx_seg.PatientID == pid]
            seg_urls = [(r.series_aws_url, int(r.instanceCount)) for _, r in seg_sub.iterrows()]
            tasks.append((
                pid, ct_row.SeriesInstanceUID, ct_row.series_aws_url, int(ct_row.instanceCount),
                seg_urls, grp.to_dict("records"), args.s5cmd_bin, args.s5_workers, lx_dir, tmp_root
            ))

        ok, skip, err = 0, 0, 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_lungx_patient, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res["status"] == "ok":
                    ok += 1
                elif res["status"] == "skipped":
                    skip += 1
                else:
                    err += 1
                    print(f"  [WARN LUNGx] {res['id']}: {res['status']} - {res.get('error', '')}", flush=True)
                if i % 10 == 0 or i == len(tasks):
                    n_rows = merge_cohort(os.path.join(lx_dir, "meta"), os.path.join(lx_dir, "lungx_radiomics_v2.csv"))
                    print(f"  [LUNGx] {i}/{len(tasks)} patients | ok={ok} skip={skip} err={err} | nodules={n_rows}", flush=True)

    if args.cohort in ["nsclc", "both"]:
        print("\n=== Extracting External Cohort 2: NSCLC-Interobserver1 (21 multi-observer patients) ===", flush=True)
        ns_dir = os.path.join(args.v2_dir, "external", "nsclc_interobs")
        os.makedirs(os.path.join(ns_dir, "meta"), exist_ok=True)
        os.makedirs(os.path.join(ns_dir, "crops"), exist_ok=True)

        ns_clin = pd.read_parquet(os.path.join(clin_dir, "nsclc_radiomics_interobserver1_clinical.parquet"))
        clin_map = {r["dicom_patient_id"]: r for r in ns_clin.to_dict("records")}
        ns_ct = idc_df[(idc_df.collection_id == "nsclc_radiomics_interobserver1") & (idc_df.Modality == "CT")]
        ns_rt = idc_df[(idc_df.collection_id == "nsclc_radiomics_interobserver1") & (idc_df.Modality == "RTSTRUCT")]

        tasks = []
        for _, rt_row in ns_rt.iterrows():
            pid = rt_row.PatientID
            ct_sub = ns_ct[ns_ct.PatientID == pid]
            if ct_sub.empty:
                continue
            ct_row = ct_sub.sort_values("instanceCount", ascending=False).iloc[0]
            tasks.append((
                pid, ct_row.SeriesInstanceUID, ct_row.series_aws_url, int(ct_row.instanceCount),
                rt_row.series_aws_url, int(rt_row.instanceCount), clin_map.get(pid, {}),
                args.s5cmd_bin, args.s5_workers, ns_dir, tmp_root
            ))

        ok, skip, err = 0, 0, 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_nsclc_interobs_patient, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res["status"] == "ok":
                    ok += 1
                elif res["status"] == "skipped":
                    skip += 1
                else:
                    err += 1
                    print(f"  [WARN NSCLC] {res['id']}: {res['status']} - {res.get('error', '')}", flush=True)
                if i % 5 == 0 or i == len(tasks):
                    n_rows = merge_cohort(os.path.join(ns_dir, "meta"), os.path.join(ns_dir, "nsclc_interobs_radiomics_v2.csv"))
                    print(f"  [NSCLC] {i}/{len(tasks)} patients | ok={ok} skip={skip} err={err} | cases={n_rows}", flush=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    print("\n[Done] External cohort extraction finished.", flush=True)


if __name__ == "__main__":
    main()

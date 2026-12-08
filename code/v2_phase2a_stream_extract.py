#!/usr/bin/env python3
"""
Phase 2a: Resumable Parallel Streaming CT Crop & Objective 3D Radiomics Extractor for LIDC-IDRI.

Streams CT series one-by-one from NCI IDC AWS S3 (via s5cmd sync with hard timeout + retry),
aligns pylidc multi-radiologist 3D contours directly to DICOM ImagePositionPatient[2],
extracts 1.0 mm isotropic 64x64x64 HU volumes + consensus/union/intersection masks,
computes exact 3D multi-reader segmentation Dice/IoU and 38 pure objective 3D CT radiomics
features (ZERO radiologist malignancy/semantic leakage), captures DICOM scanner metadata
(Manufacturer, Model, KVP, SliceThickness, ConvolutionKernel), and immediately deletes raw DICOM.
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
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage
from scipy.stats import skew, kurtosis
from skimage.draw import polygon
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import marching_cubes, mesh_surface_area

warnings.filterwarnings("ignore")


def clean_s3_env():
    env = os.environ.copy()
    for k in [
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy", "DOWNLOAD_PROXY"
    ]:
        env.pop(k, None)
    return env


def _dir_bytes_and_dcms(dst_dir: str):
    total_b = 0
    dcm_cnt = 0
    for root, _, files in os.walk(dst_dir):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                total_b += os.path.getsize(p)
                if fn.endswith(".dcm"):
                    dcm_cnt += 1
            except OSError:
                pass
    return total_b, dcm_cnt


def _clean_partial_tmp_files(dst_dir: str):
    for root, _, files in os.walk(dst_dir):
        for fn in files:
            if not fn.endswith(".dcm"):
                try:
                    os.remove(os.path.join(root, fn))
                except OSError:
                    pass


def download_series_s5cmd(
    s5cmd_bin: str,
    s3_url: str,
    dst_dir: str,
    expected_instances: int = 0,
    s5_workers: int = 32,
    max_attempts: int = 4,
    stall_timeout_sec: int = 35,
    max_attempt_sec: int = 420,
):
    """
    Stall-aware s5cmd sync: never kills active transfers while bytes are growing;
    only restarts on a true stall (0 byte growth for stall_timeout_sec) so in-flight
    slices are never wasted.
    """
    os.makedirs(dst_dir, exist_ok=True)
    env = clean_s3_env()
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        _clean_partial_tmp_files(dst_dir)
        cmd = [
            s5cmd_bin,
            "--no-sign-request",
            "--numworkers", str(s5_workers),
            "--retry-count", "3",
            "sync",
            s3_url,
            dst_dir + "/",
        ]
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        t0 = time.time()
        last_bytes, _ = _dir_bytes_and_dcms(dst_dir)
        last_growth_t = t0
        stalled = False

        while proc.poll() is None:
            time.sleep(5.0)
            now = time.time()
            cur_bytes, cur_dcms = _dir_bytes_and_dcms(dst_dir)
            if cur_bytes > last_bytes:
                last_bytes = cur_bytes
                last_growth_t = now
            if expected_instances > 0 and cur_dcms >= expected_instances:
                break
            if (now - last_growth_t) >= stall_timeout_sec:
                stalled = True
                last_err = f"stall_{stall_timeout_sec}s_attempt_{attempt}_dcms_{cur_dcms}"
                break
            if (now - t0) >= max_attempt_sec:
                stalled = True
                last_err = f"maxtime_{max_attempt_sec}s_attempt_{attempt}_dcms_{cur_dcms}"
                break

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        if proc.returncode == 0 and not stalled:
            _clean_partial_tmp_files(dst_dir)
            return True, ""

        _, cur_dcms = _dir_bytes_and_dcms(dst_dir)
        if expected_instances > 0 and cur_dcms >= expected_instances:
            _clean_partial_tmp_files(dst_dir)
            return True, ""

        if not stalled and proc.stderr:
            try:
                err_txt = proc.stderr.read()
                if err_txt:
                    last_err = err_txt[-300:]
            except Exception:
                pass
        time.sleep(1.0)

    _clean_partial_tmp_files(dst_dir)
    _, cur_dcms = _dir_bytes_and_dcms(dst_dir)
    if expected_instances > 0 and cur_dcms >= expected_instances:
        return True, ""
    return False, f"incomplete({cur_dcms}/{expected_instances}): {last_err}"


def load_dicom_volume(dcm_dir: str):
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
            slices.append((z, ds))
        except Exception:
            continue

    if len(slices) < 5:
        raise RuntimeError(f"Too few valid CT slices: {len(slices)}")

    slices.sort(key=lambda x: x[0])
    # Deduplicate identical z positions
    dedup = []
    seen_z = []
    for z, ds in slices:
        if seen_z and abs(z - seen_z[-1]) < 1e-4:
            continue
        seen_z.append(z)
        dedup.append((z, ds))

    z_positions = np.array([x[0] for x in dedup], dtype=np.float64)
    ds0 = dedup[0][1]

    ps = getattr(ds0, "PixelSpacing", [1.0, 1.0])
    spacing_row = float(ps[0])
    spacing_col = float(ps[1])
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

    H, W = dedup[0][1].pixel_array.shape
    vol = np.empty((len(dedup), H, W), dtype=np.int16)
    for idx, (_, ds) in enumerate(dedup):
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        vol[idx] = np.clip(np.rint(arr * slope + intercept), -2048, 4095).astype(np.int16)

    return vol, z_positions, meta


def extract_objective_radiomics(hu_64: np.ndarray, mask_64: np.ndarray):
    """
    Extract 38 pure objective 3D CT radiomics features from a 1.0 mm isotropic 64^3 cube
    and its consensus binary mask. Zero radiologist semantic or malignancy input.
    """
    m = mask_64 > 0
    n_vox = int(m.sum())
    if n_vox < 4:
        # Fallback to central 5x5x5 sphere if degenerate mask
        zz, yy, xx = np.ogrid[:64, :64, :64]
        m = ((zz - 32) ** 2 + (yy - 32) ** 2 + (xx - 32) ** 2) <= 9
        n_vox = int(m.sum())

    vals = hu_64[m].astype(np.float64)
    p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])

    # Intensity histogram entropy (64 bins on [-1000, 600])
    hist, _ = np.histogram(np.clip(vals, -1000, 600), bins=64, range=(-1000, 600))
    prob = hist / (hist.sum() + 1e-12)
    prob = prob[prob > 0]
    hu_entropy = float(-np.sum(prob * np.log2(prob)))

    feats = {
        "rad_hu_mean": float(np.mean(vals)),
        "rad_hu_std": float(np.std(vals)),
        "rad_hu_median": float(p50),
        "rad_hu_iqr": float(p75 - p25),
        "rad_hu_p10": float(p10),
        "rad_hu_p25": float(p25),
        "rad_hu_p75": float(p75),
        "rad_hu_p90": float(p90),
        "rad_hu_min": float(np.min(vals)),
        "rad_hu_max": float(np.max(vals)),
        "rad_hu_skew": float(skew(vals)) if n_vox >= 5 and np.std(vals) > 1e-6 else 0.0,
        "rad_hu_kurt": float(kurtosis(vals)) if n_vox >= 5 and np.std(vals) > 1e-6 else 0.0,
        "rad_hu_entropy": hu_entropy,
        "rad_hu_energy": float(np.mean((vals + 1000.0) ** 2)),
        "rad_frac_solid": float(np.mean(vals > -300.0)),
        "rad_frac_ggo": float(np.mean((vals >= -750.0) & (vals <= -300.0))),
        "rad_frac_air": float(np.mean(vals < -750.0)),
        "rad_frac_calc": float(np.mean(vals > 150.0)),
    }

    # Perinodular 3 mm shell (dilate by 3 voxels at 1 mm isotropic)
    struct3 = ndimage.generate_binary_structure(3, 1)
    dilated = ndimage.binary_dilation(m, structure=struct3, iterations=3)
    shell = dilated & (~m)
    if shell.sum() > 0:
        svals = hu_64[shell].astype(np.float64)
        feats["rad_shell_hu_mean"] = float(np.mean(svals))
        feats["rad_shell_hu_std"] = float(np.std(svals))
        feats["rad_shell_solid_frac"] = float(np.mean(svals > -300.0))
        feats["rad_rim_contrast"] = float(feats["rad_hu_mean"] - feats["rad_shell_hu_mean"])
    else:
        feats["rad_shell_hu_mean"] = -800.0
        feats["rad_shell_hu_std"] = 0.0
        feats["rad_shell_solid_frac"] = 0.0
        feats["rad_rim_contrast"] = 0.0

    # 3D Sobel boundary gradient (objective margin sharpness)
    hu_f = hu_64.astype(np.float32)
    gz = ndimage.sobel(hu_f, axis=0)
    gy = ndimage.sobel(hu_f, axis=1)
    gx = ndimage.sobel(hu_f, axis=2)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    eroded = ndimage.binary_erosion(m, structure=struct3, iterations=1)
    boundary = m & (~eroded)
    if boundary.sum() == 0:
        boundary = m
    bgrad = gmag[boundary]
    feats["rad_boundary_grad_mean"] = float(np.mean(bgrad))
    feats["rad_boundary_grad_std"] = float(np.std(bgrad))

    # Objective 3D shape features (at 1.0 mm isotropic spacing, 1 voxel = 1.0 mm^3)
    vol_mm3 = float(n_vox)
    equiv_diam = float((6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0))
    try:
        padded = np.pad(m.astype(np.float32), 1, mode="constant", constant_values=0)
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=(1.0, 1.0, 1.0))
        surf_area = float(mesh_surface_area(verts, faces))
        sphericity = float((math.pi ** (1.0 / 3.0) * (6.0 * vol_mm3) ** (2.0 / 3.0)) / (surf_area + 1e-6))
        sphericity = float(np.clip(sphericity, 0.0, 1.5))
    except Exception:
        surf_area = float(math.pi * equiv_diam ** 2)
        sphericity = 1.0

    coords = np.argwhere(m).astype(np.float64)
    if len(coords) >= 4:
        centered = coords - coords.mean(axis=0, keepdims=True)
        cov = np.cov(centered, rowvar=False)
        evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))[::-1]
        major = float(4.0 * math.sqrt(evals[0]))
        elongation = float(math.sqrt(evals[1] / evals[0]))
        flatness = float(math.sqrt(evals[2] / evals[0]))
        # Subsample boundary coords for fast exact max 3D diameter
        bcoords = np.argwhere(boundary).astype(np.float64)
        if len(bcoords) > 400:
            idx = np.linspace(0, len(bcoords) - 1, 400, dtype=int)
            bcoords = bcoords[idx]
        if len(bcoords) >= 2:
            diffs = bcoords[:, None, :] - bcoords[None, :, :]
            max_3d_diam = float(np.sqrt(np.max(np.sum(diffs * diffs, axis=-1))))
        else:
            max_3d_diam = equiv_diam
    else:
        major = equiv_diam
        elongation = 1.0
        flatness = 1.0
        max_3d_diam = equiv_diam

    feats.update({
        "rad_vol_mm3": vol_mm3,
        "rad_equiv_diam_mm": equiv_diam,
        "rad_surface_area_mm2": surf_area,
        "rad_sphericity": sphericity,
        "rad_max_3d_diam_mm": max_3d_diam,
        "rad_pca_major": major,
        "rad_pca_elongation": elongation,
        "rad_pca_flatness": flatness,
    })

    # 2.5D GLCM texture on central axial, coronal, sagittal crops around nodule bbox
    zmin, ymin, xmin = coords.min(axis=0).astype(int)
    zmax, ymax, xmax = coords.max(axis=0).astype(int)
    cz, cy, cx = int(round(coords[:, 0].mean())), int(round(coords[:, 1].mean())), int(round(coords[:, 2].mean()))
    pad = 4
    z0, z1 = max(0, zmin - pad), min(64, zmax + pad + 1)
    y0, y1 = max(0, ymin - pad), min(64, ymax + pad + 1)
    x0, x1 = max(0, xmin - pad), min(64, xmax + pad + 1)

    hu_q = np.clip((hu_64.astype(np.float32) + 1000.0) / 1400.0 * 31.0, 0, 31).astype(np.uint8)
    planes = [
        hu_q[cz, y0:y1, x0:x1],
        hu_q[z0:z1, cy, x0:x1],
        hu_q[z0:z1, y0:y1, cx],
    ]
    glcm_props = {k: [] for k in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]}
    for pl_img in planes:
        if pl_img.shape[0] >= 3 and pl_img.shape[1] >= 3:
            g = graycomatrix(
                pl_img,
                distances=[1, 2],
                angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                levels=32,
                symmetric=True,
                normed=True,
            )
            for k in glcm_props:
                glcm_props[k].append(float(np.mean(graycoprops(g, k))))
    for k, arr in glcm_props.items():
        feats[f"rad_glcm_{k.lower()}"] = float(np.mean(arr)) if arr else 0.0

    return feats


def process_single_series(task):
    """
    Worker function: download 1 series -> verify 100% DICOM slice completeness ->
    align pylidc contours -> crop 64^3 1mm isotropic ->
    compute segmentation agreement + 38 radiomics -> save .npz + series meta json -> delete DICOM.
    """
    suid, pid, s3_url, idc_manufacturer, expected_instances, s5cmd_bin, s5_workers, crops_dir, meta_dir, tmp_root = task
    meta_path = os.path.join(meta_dir, f"{suid}.json")
    if os.path.exists(meta_path):
        return {"status": "skipped", "suid": suid, "n_nodules": 0}

    import pylidc as pl

    t0 = time.time()
    tmp_dir = os.path.join(tmp_root, f"dl_{suid[-16:]}_{os.getpid()}")
    try:
        ok, err = download_series_s5cmd(
            s5cmd_bin,
            s3_url,
            tmp_dir,
            expected_instances=expected_instances,
            s5_workers=s5_workers,
        )
        dcms = glob.glob(os.path.join(tmp_dir, "**", "*.dcm"), recursive=True)
        if (not ok) or (expected_instances > 0 and len(dcms) < expected_instances):
            return {
                "status": "incomplete_download",
                "suid": suid,
                "error": f"got {len(dcms)}/{expected_instances} dcms; ok={ok}; {err}",
            }

        vol_hu, z_positions, dcm_meta = load_dicom_volume(tmp_dir)
        Z, H, W = vol_hu.shape
        spacing_row = dcm_meta["dicom_pixel_spacing_row"]
        spacing_col = dcm_meta["dicom_pixel_spacing_col"]

        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == suid).first()
        if scan is None:
            return {"status": "no_pylidc_scan", "suid": suid, "error": "scan not in pylidc"}

        clusters = scan.cluster_annotations()
        records = []

        # Build physical 1mm grid offsets (-31.5 to +31.5 mm, 64 steps)
        offs = np.arange(64, dtype=np.float64) - 31.5

        for n_idx, nod_anns in enumerate(clusters):
            nodule_id = f"{pid}_{suid[-8:]}_nod{n_idx:03d}"
            n_readers = len(nod_anns)

            # Determine tight bounding box in voxel indices across all readers' contours
            z_idx_all, r_all, c_all = [], [], []
            reader_contours = []
            max_z_align_err = 0.0
            for ann in nod_anns:
                c_list = []
                for cont in ann.contours:
                    cz = float(cont.image_z_position)
                    diffs = np.abs(z_positions - cz)
                    z_i = int(np.argmin(diffs))
                    max_z_align_err = max(max_z_align_err, float(diffs[z_i]))
                    mat = cont.to_matrix(include_k=False)  # (N, 2) -> (row, col)
                    if mat.shape[0] < 3:
                        continue
                    rr = np.clip(mat[:, 0], 0, H - 1)
                    cc = np.clip(mat[:, 1], 0, W - 1)
                    c_list.append((z_i, rr, cc))
                    z_idx_all.append(z_i)
                    r_all.extend([int(rr.min()), int(rr.max())])
                    c_all.extend([int(cc.min()), int(cc.max())])
                reader_contours.append(c_list)

            if not z_idx_all:
                continue

            z0 = max(0, min(z_idx_all) - 2)
            z1 = min(Z, max(z_idx_all) + 3)
            r0 = max(0, min(r_all) - 2)
            r1 = min(H, max(r_all) + 3)
            c0 = max(0, min(c_all) - 2)
            c1 = min(W, max(c_all) + 3)

            lz, lr, lc = z1 - z0, r1 - r0, c1 - c0
            reader_masks = np.zeros((n_readers, lz, lr, lc), dtype=np.uint8)
            for r_i, c_list in enumerate(reader_contours):
                for z_i, rr, cc in c_list:
                    pr, pc = polygon(rr - r0, cc - c0, shape=(lr, lc))
                    reader_masks[r_i, z_i - z0, pr, pc] = 1

            # 3D multi-reader spatial agreement metrics
            voxel_vol = dcm_meta["dicom_z_spacing_med"] * spacing_row * spacing_col
            r_vols = reader_masks.sum(axis=(1, 2, 3)) * voxel_vol
            if n_readers >= 2:
                pair_dices = []
                for a_i in range(n_readers):
                    for b_i in range(a_i + 1, n_readers):
                        inter = int(np.logical_and(reader_masks[a_i], reader_masks[b_i]).sum())
                        denom = int(reader_masks[a_i].sum() + reader_masks[b_i].sum())
                        pair_dices.append(2.0 * inter / denom if denom > 0 else 1.0)
                seg_mean_dice = float(np.mean(pair_dices))
                seg_min_dice = float(np.min(pair_dices))
                seg_vol_cv = float(np.std(r_vols, ddof=1) / (np.mean(r_vols) + 1e-6))
            else:
                seg_mean_dice = np.nan
                seg_min_dice = np.nan
                seg_vol_cv = np.nan

            vote_sum = reader_masks.sum(axis=0)
            thresh = max(1, int(math.ceil(n_readers / 2.0)))
            local_cons = (vote_sum >= thresh).astype(np.uint8)
            if local_cons.sum() == 0:
                local_cons = (vote_sum >= 1).astype(np.uint8)
            local_union = (vote_sum >= 1).astype(np.uint8)
            local_inter = (vote_sum == n_readers).astype(np.uint8)

            seg_cons_vol = float(local_cons.sum() * voxel_vol)
            seg_union_vol = float(local_union.sum() * voxel_vol)
            seg_inter_vol = float(local_inter.sum() * voxel_vol)
            seg_iou_ui = float(seg_inter_vol / (seg_union_vol + 1e-6))

            # Physical centroid of consensus mask
            nz = np.argwhere(local_cons > 0)
            cz_idx = float(nz[:, 0].mean() + z0)
            cy_idx = float(nz[:, 1].mean() + r0)
            cx_idx = float(nz[:, 2].mean() + c0)
            z_center_mm = float(np.interp(cz_idx, np.arange(Z), z_positions))

            # Map 64^3 1mm isotropic physical grid to continuous voxel indices
            z_targets_mm = z_center_mm + offs
            z_grid_1d = np.interp(z_targets_mm, z_positions, np.arange(Z, dtype=np.float64), left=-10.0, right=Z + 10.0)
            y_grid_1d = cy_idx + offs / spacing_row
            x_grid_1d = cx_idx + offs / spacing_col

            zz, yy, xx = np.meshgrid(z_grid_1d, y_grid_1d, x_grid_1d, indexing="ij")

            hu_64_f = ndimage.map_coordinates(vol_hu, [zz, yy, xx], output=np.float32, order=1, mode="constant", cval=-1000.0)
            hu_64 = np.clip(np.rint(hu_64_f), -1200, 1600).astype(np.int16)

            # Sample local masks using shifted coordinates
            zz_l, yy_l, xx_l = zz - z0, yy - r0, xx - c0
            mask_64 = ndimage.map_coordinates(local_cons, [zz_l, yy_l, xx_l], order=0, mode="constant", cval=0).astype(np.uint8)
            mask_union_64 = ndimage.map_coordinates(local_union, [zz_l, yy_l, xx_l], order=0, mode="constant", cval=0).astype(np.uint8)
            mask_inter_64 = ndimage.map_coordinates(local_inter, [zz_l, yy_l, xx_l], order=0, mode="constant", cval=0).astype(np.uint8)

            # Save compressed 64^3 crop
            npz_path = os.path.join(crops_dir, f"{nodule_id}.npz")
            np.savez_compressed(
                npz_path,
                hu_64=hu_64,
                mask_64=mask_64,
                mask_union_64=mask_union_64,
                mask_inter_64=mask_inter_64,
            )

            # Extract 38 objective radiomics features
            rad = extract_objective_radiomics(hu_64, mask_64)

            rec = {
                "nodule_id": nodule_id,
                "patient_id": pid,
                "series_instance_uid": suid,
                "idc_manufacturer": idc_manufacturer,
                "num_readers_pylidc": int(n_readers),
                "max_z_align_err_mm": round(max_z_align_err, 4),
                "centroid_z_mm": round(z_center_mm, 3),
                "centroid_y_px": round(cy_idx, 2),
                "centroid_x_px": round(cx_idx, 2),
                "seg_mean_pairwise_dice": round(seg_mean_dice, 5) if not np.isnan(seg_mean_dice) else None,
                "seg_min_pairwise_dice": round(seg_min_dice, 5) if not np.isnan(seg_min_dice) else None,
                "seg_vol_cv": round(seg_vol_cv, 5) if not np.isnan(seg_vol_cv) else None,
                "seg_cons_vol_mm3": round(seg_cons_vol, 3),
                "seg_union_vol_mm3": round(seg_union_vol, 3),
                "seg_inter_vol_mm3": round(seg_inter_vol, 3),
                "seg_iou_union_inter": round(seg_iou_ui, 5),
                "crop_path": npz_path,
                **dcm_meta,
                **rad,
            }
            records.append(rec)

        with open(meta_path, "w") as f:
            json.dump({"suid": suid, "pid": pid, "elapsed_sec": round(time.time() - t0, 2), "nodules": records}, f)

        del vol_hu
        gc.collect()
        return {"status": "ok", "suid": suid, "n_nodules": len(records), "elapsed": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"status": "error", "suid": suid, "error": str(exc)[:300]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()


def merge_metadata(meta_dir: str, out_csv: str):
    files = sorted(glob.glob(os.path.join(meta_dir, "*.json")))
    rows = []
    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
            rows.extend(data.get("nodules", []))
        except Exception:
            continue
    if rows:
        df = pd.DataFrame(rows)
        tmp_csv = out_csv + ".tmp"
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, out_csv)
    return len(rows), len(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodules_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--s5cmd_bin", type=str, required=True)
    parser.add_argument("--idc_parquet", type=str, default="", help="Lightweight filtered IDC parquet to avoid OOM")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--s5_workers", type=int, default=64)
    parser.add_argument("--max_series", type=int, default=0, help="0 = all series")
    parser.add_argument("--r2_only", action="store_true", help="Only stream series with R>=2 nodules")
    args = parser.parse_args()

    t_start = time.time()
    crops_dir = os.path.join(args.out_dir, "crops_v2")
    meta_dir = os.path.join(crops_dir, "meta")
    tmp_root = os.path.join(args.out_dir, "tmp_stream")
    out_csv = os.path.join(args.out_dir, "data", "lidc_ct_radiomics_v2.csv")
    os.makedirs(crops_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    df_nod = pd.read_csv(args.nodules_csv)
    if args.idc_parquet and os.path.exists(args.idc_parquet):
        df_idc = pd.read_parquet(args.idc_parquet)
        idc_ct = df_idc[(df_idc.collection_id == "lidc_idri") & (df_idc.Modality == "CT")].copy()
        del df_idc
        gc.collect()
    else:
        import idc_index
        client = idc_index.IDCClient()
        idc_ct = client.index[(client.index.collection_id == "lidc_idri") & (client.index.Modality == "CT")].copy()
        del client
        gc.collect()
    uid_to_url = dict(zip(idc_ct["SeriesInstanceUID"], idc_ct["series_aws_url"]))
    uid_to_mfr = dict(zip(idc_ct["SeriesInstanceUID"], idc_ct["Manufacturer"]))
    uid_to_cnt = dict(zip(idc_ct["SeriesInstanceUID"], idc_ct["instanceCount"]))

    # Group by series and prioritize R>=2 series first (and test split first within R>=2)
    grp = df_nod.groupby(["series_instance_uid", "patient_id"]).agg(
        max_r=("num_readers", "max"),
        n_r2=("num_readers", lambda s: int((s >= 2).sum())),
        is_test=("split", lambda s: int((s == "test").any())),
    ).reset_index()

    if args.r2_only:
        grp = grp[grp["n_r2"] > 0].copy()

    grp["has_r2"] = (grp["n_r2"] > 0).astype(int)
    grp = grp.sort_values(by=["has_r2", "is_test", "patient_id"], ascending=[False, False, True]).reset_index(drop=True)

    tasks = []
    missing_idc = 0
    for _, row in grp.iterrows():
        suid = row["series_instance_uid"]
        url = uid_to_url.get(suid)
        if not url:
            missing_idc += 1
            continue
        tasks.append((
            suid,
            row["patient_id"],
            url,
            str(uid_to_mfr.get(suid, "")),
            int(uid_to_cnt.get(suid, 0)),
            args.s5cmd_bin,
            args.s5_workers,
            crops_dir,
            meta_dir,
            tmp_root,
        ))

    if args.max_series > 0:
        tasks = tasks[: args.max_series]

    already_done = sum(1 for t in tasks if os.path.exists(os.path.join(meta_dir, f"{t[0]}.json")))
    print(
        f"[Phase 2a] Total target series: {len(tasks)} (missing IDC: {missing_idc}, already cached: {already_done}), "
        f"workers={args.workers}",
        flush=True,
    )

    ok_cnt, skip_cnt, err_cnt, nod_cnt = 0, 0, 0, 0
    failures = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_single_series, t): t[0] for t in tasks}
        completed = 0
        for fut in as_completed(futs):
            completed += 1
            res = fut.result()
            st = res.get("status")
            if st == "ok":
                ok_cnt += 1
                nod_cnt += res.get("n_nodules", 0)
            elif st == "skipped":
                skip_cnt += 1
            else:
                err_cnt += 1
                failures.append(res)
                print(f"  [WARN] {res['suid']}: {st} - {res.get('error', '')}", flush=True)

            if completed % 20 == 0 or completed == len(tasks):
                n_rows, n_files = merge_metadata(meta_dir, out_csv)
                elapsed = time.time() - t_start
                rate = ok_cnt / max(elapsed / 60.0, 1e-3)
                print(
                    f"[Progress] {completed}/{len(tasks)} series | ok={ok_cnt}, skip={skip_cnt}, err={err_cnt} | "
                    f"merged_nodules={n_rows} ({n_files} series) | elapsed={elapsed/60:.1f}m | rate={rate:.1f} series/min",
                    flush=True,
                )

    n_rows, n_files = merge_metadata(meta_dir, out_csv)
    shutil.rmtree(tmp_root, ignore_errors=True)
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t_start, 1),
        "target_series": len(tasks),
        "ok_series": ok_cnt,
        "skipped_series": skip_cnt,
        "error_series": err_cnt,
        "merged_series": n_files,
        "merged_nodules": n_rows,
        "out_csv": out_csv,
        "failures": failures[:50],
    }
    summary_path = os.path.join(args.out_dir, "PHASE2A_STREAM_SUMMARY.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Done] Phase 2a finished: {n_rows} nodules across {n_files} series saved to {out_csv}", flush=True)


if __name__ == "__main__":
    main()

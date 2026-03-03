#!/usr/bin/env python3
"""
Grouped evaluation for CUSTOM_MASK_ND-style datasets.

Outputs (per shot):
  - Overall metrics on the evaluation loader
  - Metrics grouped by type index (parsed from filename)
  - Metrics grouped by status (normal/abnormal)

Assumes batch_size=1.
"""

import os
import sys

# Ensure repo root is on PYTHONPATH when this script is executed directly as a file.
# (When running `python tools/xxx.py`, Python puts `tools/` on sys.path, not the repo root.)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Tuple

import torch
from tqdm import tqdm

from config import get_cfg
from model.SOFS import SOFS
from tools.metrics_eval import BinarySegMetrics, _accumulate_confusion, _finalize, _sample_dice
from utils.common import network_output2original_result, produce_qualitative_result
from utils.load_dataset import get_datasets


def _get_scalar(x):
    # DataLoader collates ints into tensors; strings into list[str]
    if isinstance(x, torch.Tensor):
        return int(x.item())
    if isinstance(x, (list, tuple)) and len(x) == 1:
        return x[0]
    return x


def _new_conf():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "dice_sum": 0.0, "n_samples": 0}


@torch.no_grad()
def eval_grouped(val_loader, model, cfg, save_figures=False, fig_save_path=None, figure_sample_prob=1.0,
                 vis_miou_thresh=None, vis_dice_thresh=None) -> Tuple[
    Dict[str, BinarySegMetrics],
    Dict[str, Dict[str, BinarySegMetrics]],
    Dict[str, Dict[str, BinarySegMetrics]],
]:
    """
    Returns:
      overall_by_split: split -> metrics, where split in {"all","train","test","unknown"}
      by_type_by_split: split -> (type_key -> metrics)
      by_status_by_split: split -> (status_key -> metrics)
    """
    model.eval()
    model_ref = model.module if hasattr(model, "module") else model
    if hasattr(model_ref, "backbone"):
        model_ref.backbone.eval()

    overall_by_split = {"all": _new_conf()}
    by_type_by_split = {"all": {}}
    by_status_by_split = {"all": {}}

    if save_figures and fig_save_path:
        os.makedirs(fig_save_path, exist_ok=True)
    test_num = 0

    it = val_loader
    if hasattr(val_loader, "__len__"):
        it = tqdm(val_loader, desc="eval", total=len(val_loader))
    for _, data in enumerate(it):
        s_input = data["support_image"].cuda(non_blocking=False)
        s_mask = data["support_mask"].cuda(non_blocking=False)
        input = data["query_image"].cuda(non_blocking=False)
        target = data["query_mask"].cuda(non_blocking=False)

        query_original_shape = data["query_original_shape"][0]
        query_input_shape = data["query_input_shape"][0]
        query_crop_shape = data["query_crop_shape"][0]
        img_position_list = data["img_position_list"]

        # meta (for grouping)
        type_idx = _get_scalar(data.get("query_type_idx", -1))
        status = _get_scalar(data.get("query_status", "unknown"))
        split = _get_scalar(data.get("query_split", "unknown"))
        type_key = f"type{int(type_idx)}" if int(type_idx) >= 0 else "type_unknown"
        status_key = str(status)
        split_key = str(split)
        if split_key not in overall_by_split:
            overall_by_split[split_key] = _new_conf()
            by_type_by_split[split_key] = {}
            by_status_by_split[split_key] = {}

        assert input.shape[0] == 1, "evaluation assumes batch_size=1"

        original_heatmap = None
        if input.dim() == 4:
            output = model(s_x=s_input, s_y=s_mask, x=input)
            output_abs = output.max(1)[1][0]
            output_heatmap = output[:, 1, ...][0]
            original_output, original_heatmap = network_output2original_result(
                query_input_shape=query_input_shape,
                query_original_shape=query_original_shape,
                output_absolute_val=output_abs.cpu(),
                output_heatmap=output_heatmap.cpu(),
            )
            del output, output_abs, output_heatmap
        else:
            # patching / ND merge (same as eval_non_resize_loader_metrics)
            grid_size = input.shape[1]
            # Use 2D accumulators instead of (grid_size, H, W) 3D tensors to save RAM.
            H, W = int(query_original_shape[0]), int(query_original_shape[1])
            original_output = torch.zeros((H, W))
            original_position = torch.zeros((H, W))
            original_heatmap = torch.zeros((H, W))

            multiple_ND = grid_size // cfg.TEST_SETUPS.ND_batch_size
            multiple_mod = grid_size % cfg.TEST_SETUPS.ND_batch_size
            iter_num = multiple_ND if multiple_mod == 0 else multiple_ND + 1

            _, gs, c, h, w = input.shape
            patch_idx = 0
            for pointer_idx in range(iter_num):
                init_val = pointer_idx * cfg.TEST_SETUPS.ND_batch_size
                multiple_bs = cfg.TEST_SETUPS.ND_batch_size
                if multiple_ND == 0:
                    multiple_bs = gs
                if pointer_idx == multiple_ND:
                    multiple_bs = multiple_mod

                support_input_m = s_input.repeat(multiple_bs, 1, 1, 1, 1)
                support_mask_m = s_mask.repeat(multiple_bs, 1, 1, 1, 1)
                query_input_m = input[:, init_val : init_val + multiple_bs, ...].reshape(1 * multiple_bs, c, h, w)

                tmp_output = model(s_x=support_input_m, s_y=support_mask_m, x=query_input_m).cpu()
                del support_input_m, support_mask_m, query_input_m

                # Accumulate each patch immediately — no need to keep output_total in memory.
                for local_idx in range(multiple_bs):
                    query_idx = patch_idx + local_idx
                    top, down, left, right = [int(i) for i in img_position_list[query_idx]]
                    output = tmp_output[local_idx].unsqueeze(0)
                    output_abs = output.max(1)[1][0]
                    output_heatmap = output[:, 1, ...][0]

                    tuple_output_shape = tuple(torch.as_tensor(output_abs.shape).numpy())
                    tuple_query_input_shape = tuple(query_input_shape[query_idx].cpu().numpy())
                    tuple_query_crop_shape = tuple(query_crop_shape[query_idx].cpu().numpy())

                    if not (tuple_output_shape == tuple_query_input_shape and tuple_query_input_shape == tuple_query_crop_shape):
                        output_abs, output_heatmap = network_output2original_result(
                            query_input_shape=query_input_shape[query_idx],
                            query_original_shape=query_crop_shape[query_idx],
                            output_absolute_val=output_abs,
                            output_heatmap=output_heatmap,
                        )

                    original_output[top:down, left:right] += output_abs.cpu()
                    original_heatmap[top:down, left:right] += output_heatmap.cpu()
                    original_position[top:down, left:right] += 1

                patch_idx += multiple_bs
                del tmp_output

            original_output = original_output / original_position.clamp(min=1)
            original_heatmap = original_heatmap / original_position.clamp(min=1)
            del original_position

        original_mask = target.squeeze(0).squeeze(0)[: int(query_original_shape[0]), : int(query_original_shape[1])]

        pred = original_output
        if pred.dtype != torch.long:
            pred = (pred > 0.5).to(torch.uint8)
        if original_mask.dtype != torch.uint8:
            original_mask = (original_mask > 0.5).to(torch.uint8)

        if pred.shape != original_mask.shape:
            h = min(pred.shape[-2], original_mask.shape[-2])
            w = min(pred.shape[-1], original_mask.shape[-1])
            pred = pred[:h, :w]
            original_mask = original_mask[:h, :w]

        tp, fp, fn, tn = _accumulate_confusion(pred.cpu(), original_mask.cpu())
        sample_dice = _sample_dice(tp, fp, fn)  # None if GT is all-background
        del pred, original_output, original_heatmap, original_mask, s_input, s_mask, input, target
        torch.cuda.empty_cache()

        # Accumulate into both 'all' and the sample's split bucket.
        for sk in ("all", split_key):
            for k, v in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
                overall_by_split[sk][k] += v
            if sample_dice is not None:
                overall_by_split[sk]["dice_sum"] += sample_dice
                overall_by_split[sk]["n_samples"] += 1

            if type_key not in by_type_by_split[sk]:
                by_type_by_split[sk][type_key] = _new_conf()
            by_type_by_split[sk][type_key]["tp"] += tp
            by_type_by_split[sk][type_key]["fp"] += fp
            by_type_by_split[sk][type_key]["fn"] += fn
            by_type_by_split[sk][type_key]["tn"] += tn
            if sample_dice is not None:
                by_type_by_split[sk][type_key]["dice_sum"] += sample_dice
                by_type_by_split[sk][type_key]["n_samples"] += 1

            if status_key not in by_status_by_split[sk]:
                by_status_by_split[sk][status_key] = _new_conf()
            by_status_by_split[sk][status_key]["tp"] += tp
            by_status_by_split[sk][status_key]["fp"] += fp
            by_status_by_split[sk][status_key]["fn"] += fn
            by_status_by_split[sk][status_key]["tn"] += tn
            if sample_dice is not None:
                by_status_by_split[sk][status_key]["dice_sum"] += sample_dice
                by_status_by_split[sk][status_key]["n_samples"] += 1

        # Save figures (integrated into eval loop to avoid 2nd forward pass)
        if save_figures and fig_save_path:
            # Per-sample metrics for threshold-based filtering
            sample_m = _finalize(tp, fp, fn, tn)
            miou_ok = (vis_miou_thresh is None) or (sample_m.miou >= vis_miou_thresh)
            dice_ok = (vis_dice_thresh is None) or (sample_m.dice >= vis_dice_thresh)
            if miou_ok and dice_ok and (figure_sample_prob >= 1.0 or torch.rand(1).item() <= figure_sample_prob):
                test_num += 1
                ocf = _get_scalar(data.get("query_object_category_filename", "unknown^0^unknown"))
                sip = _get_scalar(data.get("support_img_path", ""))
                try:
                    query_object, query_category, query_filename = str(ocf).split("^")
                    produce_qualitative_result(
                        original_mask=original_mask.cpu(),
                        oav=original_output.cpu() if hasattr(original_output, 'cpu') else original_output,
                        ohm=original_heatmap.cpu() if original_heatmap is not None and hasattr(original_heatmap, 'cpu') else original_heatmap,
                        source_path=cfg.TRAIN.dataset_path,
                        query_object=query_object,
                        query_filename=query_filename,
                        fig_save_path=fig_save_path,
                        test_num=test_num,
                        support_img_path=str(sip),
                    )
                except Exception as e:
                    print(f"[WARN] figure_save failed: {e}")

    overall_m = {k: _finalize(**v) for k, v in overall_by_split.items()}
    by_type_m = {sk: {k: _finalize(**v) for k, v in sorted(d.items(), key=lambda kv: kv[0])} for sk, d in by_type_by_split.items()}
    by_status_m = {sk: {k: _finalize(**v) for k, v in sorted(d.items(), key=lambda kv: kv[0])} for sk, d in by_status_by_split.items()}
    return overall_m, by_type_m, by_status_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="Test config yaml")
    ap.add_argument("--ckpt", required=True, help="Model checkpoint (.pth)")
    ap.add_argument("--dino_ckpt", default=None, help="Override TRAIN.backbone_checkpoint (optional)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=54)
    ap.add_argument("--shots", default="1,2,4,8,16", help="Comma-separated shots")
    ap.add_argument("--out_prefix", default=None, help="Output prefix (default: ./dataset_final_metrics_<timestamp>)")
    ap.add_argument("--num_workers", type=int, default=None, help="Override DataLoader num_workers (optional)")
    ap.add_argument("--save_figures", action="store_true", help="Save visualization images (pred/gt/heatmap)")
    ap.add_argument("--figure_sample_prob", type=float, default=1.0, help="Probability to save each sample figure")
    ap.add_argument("--figure_dir", default=None, help="Figure output dir (default: <out_prefix>_figures)")
    ap.add_argument("--vis_miou_thresh", type=float, default=None, help="Only visualize samples with per-sample mIoU >= this value")
    ap.add_argument("--vis_dice_thresh", type=float, default=None, help="Only visualize samples with per-sample Dice >= this value")
    # Multi-scale feature options
    ap.add_argument("--use_multiscale", type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help="Use multi-scale features (default: True)")
    ap.add_argument("--multiscale_scales", default="2", help="Comma-separated pooling scales (default: 2,4)")
    ap.add_argument("--multiscale_betas", default="0.5", help="Comma-separated weights for coarse features (default: 0.5,0.25)")
    args = ap.parse_args()

    shots = [int(x.strip()) for x in args.shots.split(",") if x.strip()]
    assert all(s > 0 for s in shots)

    # Parse multi-scale options
    multiscale_scales = [int(x.strip()) for x in args.multiscale_scales.split(",") if x.strip()]
    multiscale_betas = [float(x.strip()) for x in args.multiscale_betas.split(",") if x.strip()]
    assert len(multiscale_scales) == len(multiscale_betas), "scales and betas must have the same length"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_prefix = args.out_prefix or f"./dataset_final_metrics_{ts}"
    out_prefix = os.path.abspath(out_prefix)
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)

    # Build base cfg once.
    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    # 멀티 GPU 지원: --device "0,1" 등 입력 시 자동 적용
    gpu_list = [int(x) for x in args.device.split(',') if x.strip()]
    # DEVICE는 항상 0으로 고정 (CUDA_VISIBLE_DEVICES 내 상대 인덱스)
    opts = ["NUM_GPUS", str(len(gpu_list)), "DEVICE", "0", "RNG_SEED", str(args.seed)]
    if args.dino_ckpt:
        opts += ["TRAIN.backbone_checkpoint", str(args.dino_ckpt)]
    cfg.merge_from_list(opts)
    cfg.freeze()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    # Build dataset + loader once per shot (shot affects support sampling).
    overall_rows = []
    type_rows = []
    status_rows = []

    def _write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def _metrics_row(m: BinarySegMetrics) -> Dict[str, float]:
        # Only expose the requested metrics
        return {
            "pixel_acc": float(m.pixel_acc),
            "miou": float(m.miou),
            "dice": float(m.dice),  # Dice coefficient == F1 for binary segmentation
        }

    print(f"[INFO] Multi-scale settings: use_multiscale={args.use_multiscale}, scales={multiscale_scales}, betas={multiscale_betas}")

    for shot in shots:
        print(f"[INFO] Evaluating shot={shot} ckpt={os.path.abspath(args.ckpt)}")
        cfg_s = cfg.clone()
        cfg_s.defrost()
        cfg_s.DATASET.shot = int(shot)
        # Apply multi-scale settings from command line
        cfg_s.TRAIN.SOFS.use_multiscale = args.use_multiscale
        cfg_s.TRAIN.SOFS.multiscale_scales = multiscale_scales
        cfg_s.TRAIN.SOFS.multiscale_betas = multiscale_betas
        cfg_s.freeze()

        ds_list = get_datasets(cfg=cfg_s, mode="test")
        # CUSTOM_MASK_ND uses cfg.DATASET.sub_datasets, but in this repo it defaults to ["original"].
        ds = ds_list[0]
        num_workers = cfg_s.TRAIN_SETUPS.num_workers if args.num_workers is None else int(args.num_workers)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
            drop_last=False,
        )

        model = SOFS(cfg=cfg_s)
        state = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)
        # 항상 0번(GPU_VISIBLE_DEVICES 내 첫 번째)에 올림
        model = model.cuda(0)
        # 멀티 GPU: DataParallel 적용
        if len(gpu_list) > 1:
            model = torch.nn.DataParallel(model, device_ids=list(range(len(gpu_list))))
        # IMPORTANT: ensure inference path (forward without y) is used
        model.eval()
        model_ref = model.module if hasattr(model, "module") else model
        if hasattr(model_ref, "backbone"):
            model_ref.backbone.eval()

        # Figure save path (if enabled)
        fig_save_path = None
        if args.save_figures:
            fig_root = args.figure_dir or (out_prefix + "_figures")
            fig_root = os.path.abspath(fig_root)
            fig_save_path = os.path.join(fig_root, f"split_{int(cfg_s.DATASET.split)}_shot_{int(shot)}")

        # Run evaluation (with optional figure saving in single pass)
        overall_m, by_type_m, by_status_m = eval_grouped(
            loader, model, cfg_s,
            save_figures=args.save_figures,
            fig_save_path=fig_save_path,
            figure_sample_prob=args.figure_sample_prob,
            vis_miou_thresh=args.vis_miou_thresh,
            vis_dice_thresh=args.vis_dice_thresh,
        )

        # Free GPU memory before next shot
        del model, loader, ds
        torch.cuda.empty_cache()

        # overall_m: split -> metrics
        for split_key, m in overall_m.items():
            overall_rows.append({"shot": shot, "split": split_key, **_metrics_row(m)})
        for split_key, d in by_type_m.items():
            for k, m in d.items():
                type_rows.append({"shot": shot, "split": split_key, "type": k, **_metrics_row(m)})
        for split_key, d in by_status_m.items():
            for k, m in d.items():
                status_rows.append({"shot": shot, "split": split_key, "status": k, **_metrics_row(m)})

        m_all = overall_m.get("all")
        m_train = overall_m.get("train")
        m_test = overall_m.get("test")
        if m_all is not None:
            print(f"[OK] shot={shot} ALL  pixel_acc={m_all.pixel_acc:.6f} dice={m_all.dice:.6f} mIoU={m_all.miou:.6f}")
        if m_train is not None:
            print(f"[OK] shot={shot} TRAIN pixel_acc={m_train.pixel_acc:.6f} dice={m_train.dice:.6f} mIoU={m_train.miou:.6f}")
        if m_test is not None:
            print(f"[OK] shot={shot} TEST pixel_acc={m_test.pixel_acc:.6f} dice={m_test.dice:.6f} mIoU={m_test.miou:.6f}")

        # Save CSV after each shot (incremental save)
        overall_csv = out_prefix + "_overall.csv"
        type_csv = out_prefix + "_by_type.csv"
        status_csv = out_prefix + "_by_status.csv"
        _write_csv(overall_csv, overall_rows)
        _write_csv(type_csv, type_rows)
        _write_csv(status_csv, status_rows)
        print(f"[OK] Saved intermediate results to {overall_csv}")

    print(f"[OK] Final results:\n  {overall_csv}\n  {type_csv}\n  {status_csv}")


if __name__ == "__main__":
    main()



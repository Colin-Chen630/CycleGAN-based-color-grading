import os
import time
import argparse
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils.config import load_yaml, get
from utils.misc import (
    set_seed, ensure_dir, list_images, dataset_signature,
    save_json, now_str, get_rng_state, set_rng_state
)
from utils.checkpoint import save_checkpoint, load_checkpoint, find_latest_ckpt
from utils.lut import apply_lut_trilinear, save_cube
from data.unpaired_dataset import UnpairedImageDataset
from models.lut_generator import LUTGenerator
from models.discriminator import PatchDiscriminator


def split_paths(paths, val_ratio: float, seed: int):
    # deterministic split
    rng = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(paths), generator=rng).tolist()
    n_val = int(len(paths) * val_ratio)
    val_idx = set(idx[:n_val])
    train, val = [], []
    for i, p in enumerate(paths):
        (val if i in val_idx else train).append(p)
    return train, val


def make_exp_dir(cfg: Dict) -> str:
    exp_root = get(cfg, "run.exp_root", "runs")
    model_name = get(cfg, "run.model_name", "cyclegan")
    style_name = get(cfg, "run.style_name", "default")
    exp_name = get(cfg, "run.exp_name", "") or ""

    A_dir = get(cfg, "dataset.A_dir")
    B_dir = get(cfg, "dataset.B_dir")
    exts = get(cfg, "dataset.extensions", ["jpg", "jpeg", "png"])

    A_paths = list_images(A_dir, exts)
    B_paths = list_images(B_dir, exts)
    sig = dataset_signature(A_paths + B_paths)

    if not exp_name:
        exp_name = f"{now_str()}_{sig}"

    exp_dir = os.path.join(exp_root, model_name, style_name, exp_name)
    ensure_dir(exp_dir)
    ensure_dir(os.path.join(exp_dir, "checkpoints"))
    ensure_dir(os.path.join(exp_dir, "samples"))
    ensure_dir(os.path.join(exp_dir, "luts"))

    meta_path = os.path.join(exp_dir, "meta.json")
    if not os.path.exists(meta_path):
        save_json({
            "model_name": model_name,
            "style_name": style_name,
            "exp_name": exp_name,
            "A_dir": A_dir,
            "B_dir": B_dir,
            "dataset_signature": sig,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, meta_path)

    return exp_dir


def lsgan_loss(pred, target_is_real: bool):
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return ((pred - target) ** 2).mean()


def lut_tv_loss(lut: torch.Tensor) -> torch.Tensor:
    # lut: (N, 3, D, D, D)
    dx = (lut[:, :, 1:, :, :] - lut[:, :, :-1, :, :]).abs().sum(dim=(2,3,4))
    dy = (lut[:, :, :, 1:, :] - lut[:, :, :, :-1, :]).abs().sum(dim=(2,3,4))
    dz = (lut[:, :, :, :, 1:] - lut[:, :, :, :, :-1]).abs().sum(dim=(2,3,4))

    tv = (dx + dy + dz).mean()   # mean over N,3
    return tv

# ----- skin color loss -----
def rgb_to_ycbcr01(x01: torch.Tensor):
    # x01: (N,3,H,W) in [0,1]
    R, G, B = x01[:, 0:1], x01[:, 1:2], x01[:, 2:3]
    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = (B - Y) * 0.564 + 0.5
    Cr = (R - Y) * 0.713 + 0.5
    return Y, Cb, Cr

def skin_mask_ycbcr(Cb: torch.Tensor, Cr: torch.Tensor):
    return ((Cb > 0.23) & (Cb < 0.40) & (Cr > 0.33) & (Cr < 0.52)).float()

def save_sample(writer: SummaryWriter, exp_dir: str, step: int,
                G_AB: nn.Module, batch: Dict, device: torch.device):
    G_AB.eval()
    with torch.no_grad():
        A = batch["A"].to(device)
        lut = G_AB(A)  # (N,3,D,D,D)
        out = apply_lut_trilinear(A, lut)

        n = min(4, A.size(0))
        grid = torch.cat([A[:n], out[:n]], dim=0)  # (2n,3,H,W)
        writer.add_images("sample/A_then_LUT(A)", grid, global_step=step)

        import torchvision.utils as vutils
        path_img = os.path.join(exp_dir, "samples", f"step_{step:08d}.png")
        vutils.save_image(grid, path_img, nrow=n)

        # cube_path = os.path.join(exp_dir, "luts", f"step_{step:08d}_GAB.cube")
        # save_cube(lut[0], cube_path)

    G_AB.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    # ----- basic -----
    seed = int(get(cfg, "train.seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = make_exp_dir(cfg)

    cfg_snapshot = os.path.join(exp_dir, "config_snapshot.yaml")
    import shutil
    if not os.path.exists(cfg_snapshot):
        shutil.copy(args.config, cfg_snapshot)
    
    cfg_latest = os.path.join(exp_dir, "config_latest.yaml")
    shutil.copy(args.config, cfg_latest)

    # ----- dataset -----
    A_dir = get(cfg, "dataset.A_dir")
    B_dir = get(cfg, "dataset.B_dir")

    resized_short_side = int(get(cfg, "dataset.image_size", 286))
    crop_size = int(get(cfg, "dataset.crop_size", resized_short_side))
    if crop_size > resized_short_side:
        raise ValueError(
            f"dataset.crop_size({crop_size}) can't be greater than dataset.image_size({resized_short_side})"
        )

    val_ratio = float(get(cfg, "dataset.val_ratio", 0.05))
    exts = get(cfg, "dataset.extensions", ["jpg", "jpeg", "png"])

    A_all = list_images(A_dir, exts)
    B_all = list_images(B_dir, exts)
    if len(A_all) == 0 or len(B_all) == 0:
        raise RuntimeError("A_dir or B_dir has no images, please check the path/extension filter.")

    A_train, A_val = split_paths(A_all, val_ratio, seed)
    B_train, B_val = split_paths(B_all, val_ratio, seed)

    # Note: We pass crop_size to the Dataset's image_size parameter (because Dataset uses it for Crop)
    train_set = UnpairedImageDataset(A_train, B_train, image_size=crop_size, train=True, seed=seed)
    val_set = UnpairedImageDataset(A_val, B_val, image_size=crop_size, train=False, seed=seed)

    print(f"[Data] resized_short_side={resized_short_side}, crop_size={crop_size}, "
          f"A_train={len(A_train)}, B_train={len(B_train)}, A_val={len(A_val)}, B_val={len(B_val)}")

    batch_size = int(get(cfg, "train.batch_size", 4))
    num_workers = int(get(cfg, "train.num_workers", 4))
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=max(0, num_workers // 2), pin_memory=True, drop_last=False
    )

    # ----- model -----
    lut_dim = int(get(cfg, "model.lut_dim", 33))
    identity_init = bool(get(cfg, "model.identity_init", True))
    max_delta = float(get(cfg, "model.max_delta", 0.1))

    G_AB = LUTGenerator(lut_dim=lut_dim, identity_init=identity_init, max_delta=max_delta).to(device)
    G_BA = LUTGenerator(lut_dim=lut_dim, identity_init=identity_init, max_delta=max_delta).to(device)
    D_A = PatchDiscriminator().to(device)
    D_B = PatchDiscriminator().to(device)

    lr_G = float(get(cfg, "train.lr_G", get(cfg, "train.lr", 2e-4)))
    lr_D = float(get(cfg, "train.lr_D", get(cfg, "train.lr", 2e-4)))

    # update frequency (NEW)
    d_every = int(get(cfg, "train.d_every", 1))  # e.g. 2 => D updates every 2 steps
    g_every = int(get(cfg, "train.g_every", 1))  # e.g. 1 => G updates every step

    opt_G = torch.optim.Adam(
        list(G_AB.parameters()) + list(G_BA.parameters()),
        lr=lr_G, betas=(0.5, 0.999)
    )
    opt_D = torch.optim.Adam(
        list(D_A.parameters()) + list(D_B.parameters()),
        lr=lr_D, betas=(0.5, 0.999)
    )

    print(f"[LR] lr_G={lr_G} lr_D={lr_D}")
    print(f"[Update] d_every={d_every} g_every={g_every}")

    amp = bool(get(cfg, "train.amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    grad_clip = float(get(cfg, "train.grad_clip", 0.0))
    epochs = int(get(cfg, "train.epochs", 200))

    lambda_adv = float(get(cfg, "loss.lambda_adv", 1.0))
    lambda_cyc = float(get(cfg, "loss.lambda_cyc", 10.0))
    lambda_id = float(get(cfg, "loss.lambda_id", 0.5))
    lambda_tv = float(get(cfg, "loss.lambda_tv", 0.0))

    skin_white = float(get(cfg, "loss.skin_white", 0.0))
    skin_desat = float(get(cfg, "loss.skin_desat", 0.0))
    lambda_skin_hue = float(get(cfg, "loss.lambda_skin_hue", 1.0))
    lambda_skin_Y = float(get(cfg, "loss.lambda_skin_Y", 0.4))
    lambda_skin_sat = float(get(cfg, "loss.lambda_skin_sat", 0.2))

    # ----- logging -----
    writer = SummaryWriter(log_dir=os.path.join(exp_dir, "tb"))

    log_every = int(get(cfg, "log.log_every", 50))
    sample_every = int(get(cfg, "log.sample_every", 500))
    ckpt_every = int(get(cfg, "log.ckpt_every", 1000))
    val_every = int(get(cfg, "log.val_every", 1000))

    # ----- resume -----
    start_epoch = 0
    global_step = 0
    resume_enabled = bool(get(cfg, "resume.enabled", True))
    resume_path = get(cfg, "resume.path", "") or ""
    resume_tag = get(cfg, "resume.tag", "latest")

    if resume_enabled:
        ckpt_path = resume_path
        if not ckpt_path:
            ckpt_path = find_latest_ckpt(exp_dir) if resume_tag == "latest" else None

        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            G_AB.load_state_dict(ckpt["G_AB"], strict=False)
            G_BA.load_state_dict(ckpt["G_BA"], strict=False)
            D_A.load_state_dict(ckpt["D_A"])
            D_B.load_state_dict(ckpt["D_B"])
            opt_G.load_state_dict(ckpt["opt_G"])
            opt_D.load_state_dict(ckpt["opt_D"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"]
            global_step = ckpt["global_step"]
            if "rng_state" in ckpt and ckpt["rng_state"] is not None:
                set_rng_state(ckpt["rng_state"])
            print(f"[Resume] Loaded: {ckpt_path} (epoch={start_epoch}, step={global_step})")

    # ----- progress log -----
    progress_every = int(get(cfg, "log.progress_every", get(cfg, "log.log_every", 50)))
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch

    ema_step_time = None
    ema_beta = 0.98
    _last_tick = time.time()

    def fmt_eta(seconds: float) -> str:
        seconds = max(0, int(seconds))
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    # ----- checkpoint helper -----
    def save_ckpt(tag: str = "latest", epoch_for_save: int = 0):
        ckpt_dir = os.path.join(exp_dir, "checkpoints")
        ensure_dir(ckpt_dir)

        if tag == "latest":
            path = os.path.join(ckpt_dir, "latest.pt")
        else:
            path = os.path.join(ckpt_dir, f"{tag}.pt")

        payload = {
            "epoch": epoch_for_save,
            "global_step": global_step,
            "G_AB": G_AB.state_dict(),
            "G_BA": G_BA.state_dict(),
            "D_A": D_A.state_dict(),
            "D_B": D_B.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "scaler": scaler.state_dict(),
            "rng_state": get_rng_state(),
        }
        save_checkpoint(path, payload)

        if tag != "latest":
            save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), payload)

    # ----- validation -----
    @torch.no_grad()
    def run_val():
        G_AB.eval(); G_BA.eval(); D_A.eval(); D_B.eval()
        tot = {"G": 0.0, "D": 0.0, "n": 0}
        for batch in val_loader:
            A = batch["A"].to(device)
            B = batch["B"].to(device)

            lut_AB = G_AB(A); fake_B = apply_lut_trilinear(A, lut_AB)
            lut_BA = G_BA(B); fake_A = apply_lut_trilinear(B, lut_BA)

            d = lsgan_loss(D_A(fake_A), False) + lsgan_loss(D_A(A), True) \
              + lsgan_loss(D_B(fake_B), False) + lsgan_loss(D_B(B), True)

            adv = lsgan_loss(D_B(fake_B), True) + lsgan_loss(D_A(fake_A), True)
            rec_A = apply_lut_trilinear(fake_B, G_BA(fake_B))
            rec_B = apply_lut_trilinear(fake_A, G_AB(fake_A))
            cyc = (rec_A - A).abs().mean() + (rec_B - B).abs().mean()
            g = adv + lambda_cyc * cyc

            tot["D"] += d.item()
            tot["G"] += g.item()
            tot["n"] += 1

        tot["D"] /= max(1, tot["n"])
        tot["G"] /= max(1, tot["n"])
        writer.add_scalar("val/D", tot["D"], global_step)
        writer.add_scalar("val/G", tot["G"], global_step)
        G_AB.train(); G_BA.train(); D_A.train(); D_B.train()

    print(f"[Exp] {exp_dir}")

    # ----- training loop -----
    try:
        for epoch in range(start_epoch, epochs):
            for batch in train_loader:
                A = batch["A"].to(device, non_blocking=True)
                B = batch["B"].to(device, non_blocking=True)

                # ---- forward (every step) ----
                # NOTE: we compute fakes every step so both D/G updates can be skipped independently
                with torch.cuda.amp.autocast(enabled=amp):
                    lut_AB = G_AB(A)
                    fake_B = apply_lut_trilinear(A, lut_AB)

                    lut_BA = G_BA(B)
                    fake_A = apply_lut_trilinear(B, lut_BA)

                # -------- train D (every d_every steps) --------
                if (global_step % d_every) == 0:
                    with torch.cuda.amp.autocast(enabled=amp):
                        loss_D_A = (lsgan_loss(D_A(A), True) + lsgan_loss(D_A(fake_A.detach()), False)) * 0.5
                        loss_D_B = (lsgan_loss(D_B(B), True) + lsgan_loss(D_B(fake_B.detach()), False)) * 0.5
                        loss_D = loss_D_A + loss_D_B

                    opt_D.zero_grad(set_to_none=True)
                    scaler.scale(loss_D).backward()
                    if grad_clip > 0:
                        scaler.unscale_(opt_D)
                        torch.nn.utils.clip_grad_norm_(list(D_A.parameters()) + list(D_B.parameters()), grad_clip)
                    scaler.step(opt_D)

                # -------- train G (every g_every steps) --------
                if (global_step % g_every) == 0:
                    with torch.cuda.amp.autocast(enabled=amp):
                        loss_G_adv = lsgan_loss(D_B(fake_B), True) + lsgan_loss(D_A(fake_A), True)

                        rec_A = apply_lut_trilinear(fake_B, G_BA(fake_B))
                        rec_B = apply_lut_trilinear(fake_A, G_AB(fake_A))
                        loss_cyc = (rec_A - A).abs().mean() + (rec_B - B).abs().mean()

                        idt_A = apply_lut_trilinear(A, G_BA(A))
                        idt_B = apply_lut_trilinear(B, G_AB(B))
                        loss_id = (idt_A - A).abs().mean() + (idt_B - B).abs().mean()

                        loss_G = lambda_adv * loss_G_adv + lambda_cyc * loss_cyc + lambda_id * loss_id

                        if lambda_tv > 0:
                            loss_tv = lut_tv_loss(lut_AB) + lut_tv_loss(lut_BA)
                            loss_G = loss_G + lambda_tv * loss_tv

                        # -------- skin protection (Scheme A) --------
                        # A, fake_B are in [-1,1] because of Normalize(0.5,0.5)
                        A01 = (A + 1) * 0.5
                        out01 = (fake_B + 1) * 0.5

                        Y, Cb, Cr = rgb_to_ycbcr01(A01)
                        Y2, Cb2, Cr2 = rgb_to_ycbcr01(out01)

                        mask_skin = skin_mask_ycbcr(Cb, Cr).detach()  # detach: avoid "cheating" the mask

                        # --- 1) Hue lock: keep Cb/Cr close (avoid green/yellow cast) ---
                        # loss_skin_hue = (((Cb2 - Cb).abs() + (Cr2 - Cr).abs()) * mask_skin).mean()
                        err_hue = (Cb2 - Cb).abs() + (Cr2 - Cr).abs()
                        loss_skin_hue = (err_hue * mask_skin).sum() / (mask_skin.sum() + 1e-6)
                        loss_G = loss_G + lambda_skin_hue * loss_skin_hue

                        # --- 2) Luma range: allow a bit brighter, but prevent "plastic white" / "dirty gray" ---
                        # want Y2 in [Y - down, Y + up]
                        down = 0.02
                        up = 0.06
                        # loss_skin_Y = (torch.relu((Y - down) - Y2) + torch.relu(Y2 - (Y + up)))
                        # loss_skin_Y = (loss_skin_Y * mask_skin).mean()
                        err_Y = torch.relu((Y - down) - Y2) + torch.relu(Y2 - (Y + up))
                        loss_skin_Y = (err_Y * mask_skin).sum() / (mask_skin.sum() + 1e-6)
                        loss_G = loss_G + lambda_skin_Y * loss_skin_Y

                        # --- 3) Saturation range in chroma: allow slight desat, but forbid oversat or too much desat ---
                        chroma  = torch.sqrt((Cb - 0.5) ** 2 + (Cr - 0.5) ** 2 + 1e-6)
                        chroma2 = torch.sqrt((Cb2 - 0.5) ** 2 + (Cr2 - 0.5) ** 2 + 1e-6)

                        desat_max = 0.04  # allow at most this much desaturation
                        # loss_skin_sat = torch.relu(chroma2 - chroma) + torch.relu((chroma - desat_max) - chroma2)
                        # loss_skin_sat = (loss_skin_sat * mask_skin).mean()
                        err_sat = torch.relu(chroma2 - chroma) + torch.relu((chroma - desat_max) - chroma2)
                        loss_skin_sat = (err_sat * mask_skin).sum() / (mask_skin.sum() + 1e-6)
                        loss_G = loss_G + lambda_skin_sat * loss_skin_sat

                        # optional: encourage slightly brighter skin (whiten) without hue shift
                        if skin_white > 0:
                            # want Y2 >= Y + margin
                            margin = 0.03
                            loss_skin_white = (torch.relu((Y + margin) - Y2) * mask_skin).mean()
                            loss_G = loss_G + skin_white * loss_skin_white

                        # optional: encourage slight desaturation (do not allow more saturated skin)
                        if skin_desat > 0:
                            chroma  = torch.sqrt((Cb - 0.5) ** 2 + (Cr - 0.5) ** 2 + 1e-6)
                            chroma2 = torch.sqrt((Cb2 - 0.5) ** 2 + (Cr2 - 0.5) ** 2 + 1e-6)
                            loss_skin_desat = (torch.relu(chroma2 - chroma) * mask_skin).mean()
                            loss_G = loss_G + skin_desat * loss_skin_desat

                    opt_G.zero_grad(set_to_none=True)
                    scaler.scale(loss_G).backward()
                    if grad_clip > 0:
                        scaler.unscale_(opt_G)
                        torch.nn.utils.clip_grad_norm_(list(G_AB.parameters()) + list(G_BA.parameters()), grad_clip)
                    scaler.step(opt_G)

                scaler.update()
                global_step += 1

                # -------- logging / hooks --------
                now = time.time()
                dt = now - _last_tick
                _last_tick = now
                if ema_step_time is None:
                    ema_step_time = dt
                else:
                    ema_step_time = ema_beta * ema_step_time + (1 - ema_beta) * dt

                if (global_step % progress_every) == 0:
                    step_in_epoch = (global_step - epoch * steps_per_epoch)
                    step_in_epoch = max(1, min(steps_per_epoch, step_in_epoch))
                    done_steps = (epoch * steps_per_epoch + step_in_epoch)
                    remain_steps = max(0, total_steps - done_steps)
                    eta = fmt_eta(remain_steps * ema_step_time)
                    pct = 100.0 * done_steps / max(1, total_steps)
                    print(
                        f"[Progress] epoch {epoch+1:03d}/{epochs:03d} | "
                        f"step {global_step:08d} | "
                        f"{step_in_epoch:04d}/{steps_per_epoch:04d} ({pct:5.1f}%) | "
                        f"lossD {loss_D.item():.4f} | lossG {loss_G.item():.4f} | "
                        f"{ema_step_time*1000:.1f} ms/step | ETA {eta}",
                        flush=True
                    )

                if global_step % log_every == 0:
                    writer.add_scalar("train/loss_D", loss_D.item(), global_step)
                    writer.add_scalar("train/loss_G", loss_G.item(), global_step)
                    writer.add_scalar("train/loss_G_adv", loss_G_adv.item(), global_step)
                    writer.add_scalar("train/loss_cyc", loss_cyc.item(), global_step)
                    writer.add_scalar("train/loss_id", loss_id.item(), global_step)
                    writer.add_scalar("train/loss_tv", loss_tv.item(), global_step)
                    writer.add_scalar("train/loss_skin_hue", loss_skin_hue.item(), global_step)
                    writer.add_scalar("train/loss_skin_Y", loss_skin_Y.item(), global_step)
                    writer.add_scalar("train/loss_skin_sat", loss_skin_sat.item(), global_step)

                if global_step % sample_every == 0:
                    save_sample(writer, exp_dir, global_step, G_AB, batch, device)

                if global_step % val_every == 0:
                    run_val()

                if global_step % ckpt_every == 0:
                    save_ckpt(tag=f"step_{global_step:08d}", epoch_for_save=epoch)

            save_ckpt(tag="latest", epoch_for_save=epoch)

    except KeyboardInterrupt:
        print("\n[Interrupt] Caught Ctrl+C. Saving latest checkpoint...")
        save_ckpt(tag="latest", epoch_for_save=epoch)
        print("[Saved] latest checkpoint. Exiting.")

    finally:
        try:
            writer.flush()
            writer.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()

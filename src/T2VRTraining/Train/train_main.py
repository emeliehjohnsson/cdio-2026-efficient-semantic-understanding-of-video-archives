import sys
from pathlib import Path
import csv
import logging
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from torch.utils.data import DataLoader, random_split
from torch.nn import functional as F

from Utils.dataloading import load_split
from Utils.T2VRdataset import VideoDatabase, T2VRDataset, collate_t2vr
from Utils.modelloading import get_model
import torch

import math
import random

from grad_cache import GradCache

logger = logging.getLogger(__name__)


@torch.inference_mode()
def test(dataloader: DataLoader, model: torch.nn.Module) -> dict[str, float]:
    """Text-to-video R@1/5/10 (%), one first-listed caption per video.

    Encodes each supplied video once, stores embeddings on CPU, and ranks each
    caption against EVERY supplied test video. Scoring is chunked to avoid an
    entire N-by-N similarity matrix. Assumes each video occurs once in the loader.
    """
    if dataloader.drop_last:
        raise ValueError("Test DataLoader must use drop_last=False")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    video_batches, text_batches = [], []
    try:
        for batch in dataloader:
            if any(not captions for captions in batch["captions"]):
                raise ValueError("Every test video must have a caption")
            captions = [[captions[0]] for captions in batch["captions"]]
            outputs = model(batch["video"].to(device, non_blocking=True), captions)
            video_batches.append(outputs["video_embeddings"].float().cpu())
            text_batches.append(outputs["text_embeddings"].float().cpu())

        if not video_batches:
            raise ValueError("Test DataLoader is empty")
        videos = F.normalize(torch.cat(video_batches), dim=-1)
        texts = F.normalize(torch.cat(text_batches), dim=-1)
        num_videos = videos.shape[0]
        hits = {1: 0, 5: 0, 10: 0}

        # Row j of texts matches row j of videos, regardless of loader order.
        for start in range(0, num_videos, 256):
            queries = texts[start : start + 256]
            similarities = queries @ videos.T
            predictions = similarities.topk(min(10, num_videos), dim=1).indices
            targets = torch.arange(start, start + len(queries)).unsqueeze(1)
            for k in hits:
                correct = predictions[:, : min(k, num_videos)].eq(targets).any(dim=1)
                hits[k] += correct.sum().item()

        metrics = {f"R{k}": 100.0 * count / num_videos for k, count in hits.items()}
        logger.info(
            "Validation (%d videos): R@1=%.2f%%  R@5=%.2f%%  R@10=%.2f%%",
            num_videos,
            metrics["R1"],
            metrics["R5"],
            metrics["R10"],
        )
        return metrics
    finally:
        model.train(was_training)


def main():
    gpu = config["gpu"]
    logging.basicConfig(
        filename=config.get("train_log_path", f"gpu_{gpu}_train.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
        filemode="w",
    )
    run_start = time.perf_counter()
    logger.info("Training run started with config: %s", config)
    random.seed(config["seed"])

    device = torch.device(f"cuda:{gpu}")
    logger.info("Device: %s; GPU: %s", device, torch.cuda.get_device_name(device))
    model, cached_model = get_model()
    model.to(device)

    # Build the temporary frame database ONCE and share it between both splits.
    logger.info("Loading or building video database: %s", config["npy_database_path"])
    video_db = VideoDatabase(model_dim=model.image_dim, transform=model.preprocess)
    logger.info("Video database ready")

    logger.info("Reading training split from %s", config["dataset_path_to_training_split"])
    with open(config["dataset_path_to_training_split"], encoding="utf-8") as f:
        train_split = [line.strip() for line in f if line.strip()]

    logger.info("Creating training dataset")
    full_train_dataset = T2VRDataset(video_db, train_split)
    logger.info("Splitting training dataset into training and validation subsets")

    num_validation = config["num_validation_videos"]

    train_dataset, validation_dataset = random_split(
        full_train_dataset,
        [
            len(full_train_dataset) - num_validation,
            num_validation,
        ],
        generator=torch.Generator().manual_seed(config.get("seed", config["seed"])),
    )

    logger.info(
        "Creating dataloaders: %d training videos, %d validation videos",
        len(train_dataset), len(validation_dataset),
    )
    training_dataloader = DataLoader(
        train_dataset,
        batch_size=config["grad_cache_total_bz"],
        shuffle=True,
        collate_fn=collate_t2vr,
        num_workers=1,
        prefetch_factor=1,
        persistent_workers=False,
        pin_memory=True,
        drop_last=True,
    )
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate_t2vr,
        num_workers=1,
        prefetch_factor=1,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=False,
    )

    optimizer_config = config["optimizer_config"]
    if optimizer_config["method"] != "AdamW":
        raise ValueError("This loop implements AdamW")
    adam = optimizer_config["AdamW_settings"]
    lr_config = config["learning_rate"]

    encoder_ids = {id(p) for p in model.base_encoder_module.parameters()}
    encoder_params = [
        p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids
    ]
    new_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_config["pretrained_encoder_lr"]},
            {"params": new_params, "lr": lr_config["model_weights_lr"]},
        ],
        betas=(adam["Beta1"], adam["Beta2"]),
        eps=adam["Epsilon"],
        weight_decay=lr_config["weight_decay"],
    )

    epochs = config["epochs"]
    total_steps = epochs * len(training_dataloader)
    if total_steps <= 0:
        raise ValueError("Need positive epochs and at least one training batch")
    schedule = config["learning_rate_scheduler"]
    if (
        schedule["warmup_scheduler"] != "linear"
        or schedule["decay_scheduler"] != "cosine"
    ):
        raise ValueError("This loop implements linear warmup followed by cosine decay")
    warmup = schedule["linear_warmup_settings"]
    warmup_fraction = warmup["num_steps_in_pct_optimizer_steps"]
    start_factor = warmup["rate"]  # e.g. 0.01 = start at 1% of configured LRs.
    if not 0 <= warmup_fraction < 1 or not 0 < start_factor <= 1:
        raise ValueError("Require 0 <= warmup fraction < 1 and 0 < rate <= 1")
    warmup_steps = int(total_steps * warmup_fraction)

    def lr_multiplier(step):
        if warmup_steps and step < warmup_steps:
            return start_factor + (1.0 - start_factor) * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    best_r1 = float("-inf")

    log_fields = [
        "epoch",
        "elapsed_seconds",
        "epoch_seconds",
        "mean_loss",
        "R1",
        "R5",
        "R10",
    ]

    # Starts a new log for this run.
    with open(f"gpu_{gpu}_log.txt", "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()
    logger.info("Writing epoch metrics to gpu_%s_log.txt", gpu)

    best_r1 = float("-inf")

    def clip_loss(repr: torch.Tensor) -> torch.Tensor:
        #assumes repr shape [B, 2D] ie. use the correct class in modelloading
        video_embeddings, text_embeddings = repr.chunk(2, dim=-1)

        scale = model.base_encoder_module.logit_scale.exp().clamp(max=100.0)
        logits = scale * (video_embeddings @ text_embeddings.T)  # [B,M]
        targets = torch.arange(logits.shape[0], device=logits.device)

        return F.cross_entropy(logits, targets) +  F.cross_entropy(logits.T, targets)

    gradient_cache = GradCache(
        models=[cached_model],
        chunk_sizes=config["batch_size"],
        loss_fn=clip_loss,
        fp16=False)

    # clip4clip freezes the first linear layer, which for PE (should be abstracted) is the
    # first convolutional layer
    model.base_encoder_module.visual.conv1.requires_grad_(False)

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum, videos_seen = 0.0, 0

        for batch_index, batch in enumerate(training_dataloader, start=1):
            # Select captions ONCE, before GradCache's forward and replay passes.
            captions = [random.choice(group) for group in batch["captions"]]
            tokens = model.tokenizer(captions).to(device)

            optimizer.zero_grad(set_to_none=True)

            loss = gradient_cache(
                {
                    "videos": batch["video"],  # Keep the large video batch on CPU.
                    "tokens": tokens,
                }
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config["gradient_clipping_global_norm"],
            )
            optimizer.step()
            scheduler.step()

            batch_loss = loss.item()
            num_videos = len(batch["video"])
            loss_sum += batch_loss * num_videos
            videos_seen += num_videos

            if (batch_index == 1 or batch_index % 10 == 0 or batch_index == len(training_dataloader)):
                encoder_lr = optimizer.param_groups[0]["lr"]
                model_lr = optimizer.param_groups[1]["lr"]

                logger.info(
                    "Epoch %d/%d | Batch %d/%d | Loss: %.4f | Avg loss: %.4f | "
                    "Encoder LR: %.2e | Model LR: %.2e",
                    epoch + 1,
                    epochs,
                    batch_index,
                    len(training_dataloader),
                    batch_loss,
                    loss_sum / videos_seen,
                    encoder_lr,
                    model_lr,
                )

        mean_loss = loss_sum / videos_seen
        metrics = test(validation_dataloader, model)

        if metrics["R1"] > best_r1:
            best_r1 = metrics["R1"]

            checkpoint_path = (
                Path(config["save_path_checkpoints"])
                / f"gpu_{gpu}_{config['checkpoint_name']}.pt"
            )
            logger.info("Saving checkpoint to %s", checkpoint_path)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "validation_metrics": metrics,
                },
                checkpoint_path,
            )

            logger.info(
                "Saved checkpoint to %s: validation R@1=%.2f%%",
                checkpoint_path,
                best_r1,
            )

        now = time.perf_counter()
        elapsed_seconds = now - run_start
        epoch_seconds = now - epoch_start

        with open(f"gpu_{gpu}_log.txt", "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writerow(
                {
                    "epoch": epoch + 1,
                    "elapsed_seconds": elapsed_seconds,
                    "epoch_seconds": epoch_seconds,
                    "mean_loss": mean_loss,
                    "R1": metrics["R1"],
                    "R5": metrics["R5"],
                    "R10": metrics["R10"],
                }
            )

        logger.info(
            "Epoch %d/%d | Mean loss: %.4f | Validation R@1: %.2f%% | "
            "Epoch time: %.1f min | Elapsed: %.1f min",
            epoch + 1,
            epochs,
            mean_loss,
            metrics["R1"],
            epoch_seconds / 60,
            elapsed_seconds / 60,
        )

    video_db.close()
    logger.info("Training run finished in %.1fs", time.perf_counter() - run_start)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Training run failed")
        raise

import sys
import logging
from pathlib import Path
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config

from torch.utils.data import DataLoader, random_split
from torch.nn import functional as F

from Utils.T2VRdataset import VideoDatabase, T2VRDataset, collate_t2vr
from Utils.modelloading import get_model
import torch
import random

logger = logging.getLogger(__name__)


@torch.inference_mode()
def test(dataloader: DataLoader, model: torch.nn.Module, print_every=10) -> dict[str, float]:
    """Text-to-video R@1/5/10 (%), one first-listed caption per video.

    Encodes each supplied video once, stores embeddings on CPU, and ranks each
    caption against EVERY supplied test video. Scoring is chunked to avoid an
    entire N-by-N similarity matrix. Assumes each video occurs once in the loader.
    """
    if dataloader.drop_last:
        raise ValueError("Test DataLoader must use drop_last=False")
    assert isinstance(print_every, int) and print_every > 0, (
        "print_every must be a positive integer"
    )
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    video_batches, text_batches = [], []
    num_batches = len(dataloader)
    videos_processed = 0
    try:
        for batch_index, batch in enumerate(dataloader, start=1):
            batch_size = len(batch["video"])
            assert batch_size > 0, "Evaluation batch must contain at least one video"
            assert len(batch["captions"]) == batch_size, (
                "Expected one caption group per video"
            )
            if any(not captions for captions in batch["captions"]):
                raise ValueError("Every test video must have a caption")

            captions = [[captions[0]] for captions in batch["captions"]]
            outputs = model(
                batch["video"].to(device, non_blocking=True),
                captions,
            )
            video_batches.append(outputs["video_embeddings"].float().cpu())
            text_batches.append(outputs["text_embeddings"].float().cpu())
            video_embeddings, text_embeddings = video_batches[-1], text_batches[-1]
            assert video_embeddings.ndim == 2, "Expected video embeddings shaped [B,D]"
            assert text_embeddings.shape == video_embeddings.shape, (
                "Text and video embedding shapes must match"
            )
            assert video_embeddings.shape[0] == batch_size, (
                "Expected one embedding per video"
            )
            assert video_embeddings.shape[1] > 0, "Embedding dimension must be positive"
            videos_processed += batch_size

            if batch_index % print_every == 0 or batch_index == num_batches:
                logger.info(
                    "Evaluation: batch %d/%d | Videos encoded: %d",
                    batch_index,
                    num_batches,
                    videos_processed,
                )

        if not video_batches:
            raise ValueError("Test DataLoader is empty")
        videos = F.normalize(torch.cat(video_batches), dim=-1)
        texts = F.normalize(torch.cat(text_batches), dim=-1)
        num_videos = videos.shape[0]
        assert num_videos == videos_processed, (
            "Encoded video count does not match processed video count"
        )
        assert texts.shape == videos.shape, (
            "Expected one text embedding per video with matching dimensions"
        )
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
            "Test (%d videos): R@1=%.2f%%  R@5=%.2f%%  R@10=%.2f%%",
            num_videos,
            metrics["R1"],
            metrics["R5"],
            metrics["R10"],
        )
        return metrics
    finally:
        model.train(was_training)


def main():
    logging.basicConfig(
        filename=config.get("test_log_path", "test_pretrained.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
        filemode="w",
    )
    run_start = time.perf_counter()
    logger.info("Evaluation run started with config: %s", config)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    checkpoint_path = (
        Path(config["save_path_checkpoints"])
        / f"gpu_{config['gpu']}_{config['checkpoint_name']}.pt"
    )

    assert checkpoint_path.is_file(), f"Checkpoint not found: {checkpoint_path}"
    split_path = Path(config["dataset_path_to_training_split"])
    assert split_path.is_file(), f"Training split not found: {split_path}"
    assert config["batch_size"] > 0, "batch_size must be positive"

    logger.info(
        "Initializing the base model from %s",
        config["path_to_pretrained_encoder_weights"],
    )
    model, _ = get_model()
    model.to(device).eval()

    logger.info("Loading or building video database: %s", config["npy_database_path"])
    video_db = VideoDatabase(model_dim=model.image_dim, transform=model.preprocess)
    try:
        logger.info("Reading training split from %s", split_path)
        with split_path.open(encoding="utf-8") as f:
            train_split = [line.strip() for line in f if line.strip()]
        assert train_split, f"Training split is empty: {split_path}"
        full_train_dataset = T2VRDataset(video_db, train_split)
        num_validation = config["num_validation_videos"]
        assert isinstance(num_validation, int) and 0 < num_validation <= len(full_train_dataset), (
            f"num_validation_videos must be between 1 and {len(full_train_dataset)}"
        )

        _, validation_dataset = random_split(
            full_train_dataset,
            [len(full_train_dataset) - num_validation, num_validation],
            generator=torch.Generator().manual_seed(config["seed"]),
        )
        logger.info("Creating evaluation dataloader: %d videos", len(validation_dataset))
        validation_dataloader = DataLoader(
            validation_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            collate_fn=collate_t2vr,
            num_workers=0,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )

        logger.info("Evaluating the base model")
        base_metrics = test(validation_dataloader, model)

        logger.info("Loading fine-tuned checkpoint from %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        assert "model_state_dict" in checkpoint, "Checkpoint is missing model_state_dict"
        assert "epoch" in checkpoint, "Checkpoint is missing epoch"
        assert "validation_metrics" in checkpoint, "Checkpoint is missing validation_metrics"
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Loaded fine-tuned checkpoint from epoch %s", checkpoint["epoch"])
        logger.info("Checkpoint validation metrics: %s", checkpoint["validation_metrics"])
        del checkpoint

        logger.info("Evaluating the fine-tuned model")
        fine_tuned_metrics = test(validation_dataloader, model)
    finally:
        video_db.close()

    lines = [
        f"Validation recall over {num_validation} videos",
        f"{'Metric':<8}{'Base':>10}{'Fine-tuned':>14}{'Change':>13}",
    ]
    for k in (1, 5, 10):
        metric = f"R@{k}"
        base = base_metrics[f"R{k}"]
        fine_tuned = fine_tuned_metrics[f"R{k}"]
        change = f"{fine_tuned - base:+.2f} pp"
        lines.append(f"{metric:<8}{base:>9.2f}%{fine_tuned:>13.2f}%{change:>13}")

    comparison = "\n".join(lines)
    print(comparison)
    logger.info("\n%s", comparison)
    logger.info("Evaluation run finished in %.1fs", time.perf_counter() - run_start)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Evaluation run failed")
        raise

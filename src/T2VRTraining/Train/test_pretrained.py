import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from torch.utils.data import DataLoader, random_split
from torch.nn import functional as F

from Utils.dataloading import load_split
from Utils.T2VRdataset import VideoDatabase, T2VRDataset, collate_t2vr
from Utils.modelloading import get_model
import torch
import random
import math

@torch.inference_mode()
def test(dataloader: DataLoader, model: torch.nn.Module, print_every=10) -> dict[str, float]:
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
    num_batches = len(dataloader)
    videos_processed = 0
    try:
        for batch_index, batch in enumerate(dataloader, start=1):
            if any(not captions for captions in batch["captions"]):
                raise ValueError("Every test video must have a caption")

            captions = [[captions[0]] for captions in batch["captions"]]
            outputs = model(
                batch["video"].to(device, non_blocking=True),
                captions,
            )
            video_batches.append(outputs["video_embeddings"].float().cpu())
            text_batches.append(outputs["text_embeddings"].float().cpu())
            videos_processed += len(batch["video"])

            if batch_index % print_every == 0 or batch_index == num_batches:
                print(
                    f"Evaluation: batch {batch_index}/{num_batches} | "
                    f"Videos encoded: {videos_processed}",
                    flush=True,
                )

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
        print(
            f"Test ({num_videos} videos): "
            f"R@1={metrics['R1']:.2f}%  "
            f"R@5={metrics['R5']:.2f}%  "
            f"R@10={metrics['R10']:.2f}%"
        )
        return metrics
    finally:
        model.train(was_training)

def main():
    random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model()

    checkpoint = torch.load(
        "one_cap_best_model.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(checkpoint["validation_metrics"])

    # Build the temporary frame database ONCE and share it between both splits.
    print("Building database")
    video_db = VideoDatabase(model_dim=model.image_dim, transform=model.preprocess)
    print("Built database")
    with open(config["dataset_path_to_training_split"], encoding="utf-8") as f:
        train_split = [line.strip() for line in f if line.strip()]
    print("Making train dataset")
    full_train_dataset = T2VRDataset(video_db, train_split)
    print("Making test dataset, for now test dataset == validation dataset")
    num_validation = config["num_validation_videos"]

    train_dataset, validation_dataset = random_split(
        full_train_dataset,
        [
            len(full_train_dataset) - num_validation,
            num_validation,
        ],
        generator=torch.Generator().manual_seed(config.get("seed", config["seed"])),
    )

    print("creating dataloaders")
    training_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_t2vr,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate_t2vr,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    test(validation_dataloader, model)

if __name__ == "__main__":
    main()

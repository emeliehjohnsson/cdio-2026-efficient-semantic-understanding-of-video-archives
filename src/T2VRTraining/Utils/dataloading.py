from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from torch.utils.data import DataLoader

def load_split(path_to_split: str) -> list[str]:
    with open(path_to_split, "r") as split:
        video_ids = [line.strip() for line in split]
    return video_ids


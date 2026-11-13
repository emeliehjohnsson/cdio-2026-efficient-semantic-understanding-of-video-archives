import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from torch.utils.data import DataLoader

from Utils.dataloading import load_split, get_data_loader


def main():
    train_split = load_split(config["dataset_path_to_training_split"])
    dataloader = get_data_loader(train_split)

    "model": "PE" #valid choices: PE 

if __name__ == "__main__":
    main()

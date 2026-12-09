"""Plot loss and validation metrics / 绘制训练曲线。"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', required=True, type=Path)
    args = parser.parse_args()
    history = pd.read_csv(args.history)
    for columns, filename in [(['train_loss','val_loss'],'loss.png'),
                              (['val_dice_micro','val_dice_positive','val_iou_micro'],'metrics.png')]:
        fig, ax = plt.subplots()
        for column in columns:
            ax.plot(history.epoch, history[column], label=column)
        ax.set_xlabel('Epoch')
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.history.parent/filename, dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    main()

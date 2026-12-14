from batcher import make_datasets
from extracter import prepare_dataset
from model import MLP
from plots import (plot_history, plot_pr_curves, plot_confusion,
                   plot_threshold_tradeoff, plot_evaluation, best_threshold)
import sys
from pathlib import Path
import json

def main(args):
    if len(args) < 1:
        print("usage: python main.py [model_name] [dataset_name]")
        return 0
    weight_path = Path(f"models/{args[0]}.weights.h5")
    history_path = Path(f"histories/{args[0]}.history.json")
    dataset_path = Path(f"datasets/{args[1]}.csv")
    data = prepare_dataset(
        str(dataset_path), target="Class",
        time_col="Time", time_mode="cyclic", time_period=86400,
        val_size=0.16, test_size=0.20,
        log_cols=["Amount"]
    )
    model = MLP(data)
    ds = make_datasets(data, batch_size=512, balance="oversample", pos_ratio=0.3)
    if weight_path.is_dir() or history_path.is_dir():
        print(f"The path {str(weight_path)} or {str(history_path)} exists but it's a directory")
        return 0
    elif weight_path.is_file() and history_path.is_file():
        print(f"Loading weights and history from {str(weight_path)} and {str(history_path)}...")
        model.load_weights(str(weight_path))
        with open(str(history_path), "r") as f:
            h = json.load(f)

        p_test = model.predict(ds["test"]).ravel()
        plot_evaluation(h, data.y_test, p_test, save_path=f"plots/eval_{args[0]}.png")
        return 1

    else:
        print(f"Creating {str(weight_path)} and {str(history_path)} files by training the model...")
        history_obj = model.fit(ds["train"], validation_data=ds["test"], epochs=100, verbose=1)
        model.save_weights(str(weight_path))
        h = history_obj.history
        with open(str(history_path), "w") as f:
            json.dump(h, f)

        p_test = model.predict(ds["test"]).ravel()
        plot_evaluation(h, data.y_test, p_test, save_path=f"plots/eval_{args[0]}.png")
        return 1


if __name__ == "__main__":
    main(sys.argv[1:])

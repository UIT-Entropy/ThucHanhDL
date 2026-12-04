import matplotlib.pyplot as plt


def plot_history(history):
    steps = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(steps, [row["train_loss"] for row in history], marker="o")
    axes[0].set(xlabel="Epoch", ylabel="Train loss", xticks=steps)
    axes[1].plot(steps, [row["dev_rouge_l"] for row in history], marker="o")
    axes[1].set(xlabel="Epoch", ylabel="Dev ROUGE-L", xticks=steps)
    figure.tight_layout()
    plt.show()

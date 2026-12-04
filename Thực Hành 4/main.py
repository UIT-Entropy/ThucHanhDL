import argparse

from training.experiments import ATTENTION, run_assignment


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignment", type=int, choices=ATTENTION, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_assignment(args.assignment, args.epochs, args.batch_size)

"""Settings shared by all scripts. Edit EXIT_COSTS after measuring MACs."""

NUM_EXITS = 4

# Normalized cumulative compute needed to reach each exit (final exit = 1.0).
# Default assumes the 4 ResNet-18 stages cost about the same.
# Replace with measured MACs from the repo (see SPEC Step 2).
EXIT_COSTS = [0.25, 0.50, 0.75, 1.00]

# Confidence threshold used as the main reference point (matches earlier results).
MAIN_THETA = 0.9

# Confidence thresholds used to set the compute budgets for the halting comparison.
BUDGET_THETAS = [0.5, 0.7, 0.8, 0.9, 0.95]

# Seeds for training the halting head (the eval split stays fixed).
HEAD_SEEDS = [0, 1, 2]

# Seed for splitting the test set into calibration and evaluation halves.
SPLIT_SEED = 0

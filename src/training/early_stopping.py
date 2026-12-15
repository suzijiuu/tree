"""Validation patience with strict lexicographic improvement."""
from dataclasses import dataclass


@dataclass
class ValidationPatience:
    patience: int = 0
    best: tuple | None = None
    best_round: int | None = None
    stale_rounds: int = 0

    def __post_init__(self):
        if isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience < 0:
            raise ValueError('early_stopping_patience must be a nonnegative integer')

    def update(self, selection, round_no):
        selection = tuple(selection)
        if self.best is None or selection > self.best:
            self.best, self.best_round, self.stale_rounds = selection, round_no, 0
        elif round_no > 0:
            self.stale_rounds += 1
        return bool(self.patience and self.stale_rounds >= self.patience)

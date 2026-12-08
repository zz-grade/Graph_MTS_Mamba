"""Exact finite-score ordering and tie behavior of the pinned author code."""
import math

NOTICE = ('TEST accuracy used for checkpoint selection; author score = TEST accuracy '
          '- 1e-5 * TEST loss (mean of batch means); equal score replaces checkpoint; '
          'patience=10; stop at TEST accuracy=1.0; not an independent test estimate')


class AuthorSelector:
    def __init__(self, patience=10):
        self.patience = patience
        self.best_score = self.best_accuracy = self.best_epoch = None
        self.stale = 0
        self.stopped = False

    def observe(self, accuracy, loss, epoch):
        if not math.isfinite(loss) or not math.isfinite(accuracy):
            # Unlike the author's initial -inf checkpoint, fail explicitly so
            # a numerically broken run cannot be recorded as a completed result.
            raise FloatingPointError('Nonfinite author TEST selection statistic')
        score = accuracy - 1e-5 * loss
        improved = self.best_score is None or score >= self.best_score
        if improved:
            self.best_score, self.best_accuracy, self.best_epoch = score, accuracy, epoch
            self.stale = 0
        else:
            self.stale += 1
        self.stopped = self.stale >= self.patience or accuracy == 1.0
        return improved

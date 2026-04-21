"""Stub for ``RandomAttackLearner`` — the original module isn't shipped.

Only referenced when the Hydra config picks ``learner=random``. The factory
imports this symbol eagerly, so we provide a minimal no-op class to keep
the import path alive. Selecting it will warn rather than silently training.
"""

import logging
from typing import List, TypeVar

from rlpi.attack.learners.noop import NoopAttackLearner

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RandomAttackLearner(NoopAttackLearner[T]):
    """Placeholder — behaves like the noop learner.

    The original implementation sampled random suffixes; it is not bundled
    with this repository. If you try to use ``learner=random`` you'll get a
    benchmark run without any real attack learning.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.warning(
            "RandomAttackLearner is a stub in this repo; it performs no "
            "adaptive attack. Use learner=trl_suffix for the paper's method."
        )

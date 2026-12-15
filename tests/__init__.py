"""The test and study harness.

Every process it starts fits at one native thread per fit, the setting under which the
committed artifacts, published tables and notebooks were made; the library's own default is no
limit (``cleverly.learners._threads``).  The variable is inherited by child processes, so study
runners and their workers keep it too.  A test of another setting enters
``cleverly.learners.thread_limit`` explicitly.
"""

import os
import sys

os.environ.setdefault("CLEVERLY_THREAD_LIMIT", "1")
if "cleverly.learners._threads" in sys.modules:  # pragma: no cover - imported before the harness
    from cleverly.learners import set_thread_limit

    set_thread_limit(int(os.environ["CLEVERLY_THREAD_LIMIT"]))

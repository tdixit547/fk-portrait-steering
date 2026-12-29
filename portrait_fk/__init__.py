"""FK steering for identity- and style-aware portraits, with particle-tree tracing."""

import os

# numpy's maths library reserves memory for every processor thread, 0.7 GB on a laptop. Nothing here needs those threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

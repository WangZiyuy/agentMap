"""Bounded node inference; preparation and result consumption stay on caller thread."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def ordered_prepared_results(prepared, workers=1):
    """Yield (metadata, result) in input order. Work is a callable or ready result.

    The input iterator prepares candidates serially. At most `workers` decisions
    are in flight; no worker writes shared cluster state. Exceptions propagate
    before the caller commits cluster proposals. The executor always joins.
    """
    workers = int(workers)
    if not 1 <= workers <= 16:
        raise ValueError('NODE_ANALYSIS_WORKERS must be between 1 and 16')
    if workers == 1:
        for meta, work in prepared:
            yield meta, work() if callable(work) else work
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='node-decision') as pool:
        try:
            for meta, work in prepared:
                future = pool.submit(work) if callable(work) else None
                pending.append((meta, future, work if future is None else None))
                if len(pending) >= workers:
                    item, future, value = pending.popleft()
                    yield item, future.result() if future is not None else value
            while pending:
                item, future, value = pending.popleft()
                yield item, future.result() if future is not None else value
        finally:
            for _, future, _ in pending:
                if future is not None:
                    future.cancel()

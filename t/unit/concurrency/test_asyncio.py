"""Unit tests for the asyncio concurrency pool."""
import operator

from celery.utils.functional import noop


class test_asyncio_TaskPool:

    def test_on_apply(self):
        from celery.concurrency import asyncio as aiopool
        x = aiopool.TaskPool()
        try:
            x.on_apply(operator.add, (2, 2), {}, noop, noop)
        finally:
            x.stop()

    def test_info(self):
        from celery.concurrency import asyncio as aiopool
        x = aiopool.TaskPool()
        try:
            assert x.info
            assert 'max-concurrency' in x.info
        finally:
            x.stop()

    def test_on_stop(self):
        from celery.concurrency import asyncio as aiopool
        import pytest
        x = aiopool.TaskPool()
        x.on_stop()
        with pytest.raises(RuntimeError):
            x.on_apply(operator.add, (2, 2), {}, noop, noop)

    def test_pool_registered(self):
        from celery.concurrency import ALIASES
        assert 'asyncio' in ALIASES

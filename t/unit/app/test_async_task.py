"""Unit tests for native asyncio task support."""
import asyncio

import pytest

from celery.app.trace import build_tracer, trace_task


class test_async_task_tracer:
    """Tests for async task execution in the tracer."""

    def setup_method(self):
        @self.app.task(shared=False)
        async def async_add(x, y):
            return x + y

        self.async_add = async_add

        @self.app.task(shared=False)
        async def async_with_await(x):
            await asyncio.sleep(0)
            return x * 2

        self.async_with_await = async_with_await

        @self.app.task(shared=False)
        def sync_add(x, y):
            return x + y

        self.sync_add = sync_add

    def test_async_task_via_tracer(self):
        """Test that async task functions are executed correctly via the tracer."""
        task = self.app._tasks[self.async_add.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-1', (4, 6), {}, {})
        assert result.retval == 10

    def test_async_task_with_await(self):
        """Test that async tasks using await work correctly."""
        task = self.app._tasks[self.async_with_await.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-2', (5,), {}, {})
        assert result.retval == 10

    def test_sync_task_still_works(self):
        """Test that sync tasks are not affected by async support."""
        task = self.app._tasks[self.sync_add.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-3', (3, 7), {}, {})
        assert result.retval == 10

    def test_async_task_with_kwargs(self):
        """Test async task with keyword arguments."""
        @self.app.task(shared=False)
        async def async_greet(name, greeting='Hello'):
            return f'{greeting}, {name}!'

        task = self.app._tasks[async_greet.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-4', (), {'name': 'World', 'greeting': 'Hi'}, {})
        assert result.retval == 'Hi, World!'

    def test_async_task_exception_handling(self):
        """Test that exceptions in async tasks are properly caught."""
        @self.app.task(shared=False)
        async def async_fail():
            raise ValueError('async error')

        task = self.app._tasks[async_fail.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=False, app=self.app,
        )
        result = tracer('test-id-5', (), {}, {})
        assert result.info is not None
        assert result.info.state == 'FAILURE'

    def test_async_task_exception_propagate(self):
        """Test that exceptions in async tasks propagate when configured."""
        @self.app.task(shared=False)
        async def async_fail():
            raise ValueError('async error')

        task = self.app._tasks[async_fail.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        with pytest.raises(ValueError, match='async error'):
            tracer('test-id-6', (), {}, {})

    def test_async_task_trace_task_function(self):
        """Test async task via the trace_task() convenience function."""
        task = self.app._tasks[self.async_add.name]
        result = trace_task(task, 'test-id-7', (2, 3), {}, app=self.app, eager=True)
        assert result.retval == 5

    def test_async_task_returning_none(self):
        """Test async task that returns None."""
        @self.app.task(shared=False)
        async def async_none():
            await asyncio.sleep(0)
            return None

        task = self.app._tasks[async_none.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-8', (), {}, {})
        assert result.retval is None

    def test_async_task_returning_complex_type(self):
        """Test async task returning complex data types."""
        @self.app.task(shared=False)
        async def async_complex():
            await asyncio.sleep(0)
            return {'key': [1, 2, 3], 'nested': {'a': True}}

        task = self.app._tasks[async_complex.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-id-9', (), {}, {})
        assert result.retval == {'key': [1, 2, 3], 'nested': {'a': True}}


class test_async_task_direct_call:
    """Tests for calling async tasks directly (via Task.__call__)."""

    def setup_method(self):
        @self.app.task(shared=False)
        async def async_multiply(x, y):
            return x * y

        self.async_multiply = async_multiply

    def test_direct_call_async_task(self):
        """Test that calling an async task directly works."""
        result = self.async_multiply(3, 4)
        assert result == 12

    def test_direct_call_async_task_with_kwargs(self):
        """Test direct call with keyword arguments."""
        result = self.async_multiply(x=5, y=6)
        assert result == 30

    def test_direct_call_with_await_inside(self):
        """Test direct call of async task that uses await."""
        @self.app.task(shared=False)
        async def async_with_sleep():
            await asyncio.sleep(0)
            return 'done'

        result = async_with_sleep()
        assert result == 'done'


class test_async_task_eager_mode:
    """Tests for async tasks in eager mode."""

    def setup_method(self):
        self.app.conf.task_always_eager = True
        self.app.conf.task_store_eager_result = True

        @self.app.task(shared=False)
        async def async_add(x, y):
            return x + y

        self.async_add = async_add

        @self.app.task(shared=False)
        async def async_concat(*strings):
            await asyncio.sleep(0)
            return ''.join(strings)

        self.async_concat = async_concat

    def test_apply_async_eager(self):
        """Test async task with apply_async in eager mode."""
        result = self.async_add.apply_async(args=(10, 20))
        assert result.get() == 30

    def test_delay_eager(self):
        """Test async task with delay() in eager mode."""
        result = self.async_add.delay(7, 8)
        assert result.get() == 15

    def test_apply_eager(self):
        """Test async task with apply() (explicit eager)."""
        result = self.async_add.apply(args=(100, 200))
        assert result.get() == 300

    def test_async_task_with_varargs_eager(self):
        """Test async task with variable arguments in eager mode."""
        result = self.async_concat.apply(args=('hello', ' ', 'world'))
        assert result.get() == 'hello world'

    def test_eager_result_state(self):
        """Test that eager result has correct state for async tasks."""
        result = self.async_add.apply(args=(1, 2))
        assert result.state == 'SUCCESS'
        assert result.get() == 3

    def test_eager_failure_state(self):
        """Test that eager result has correct failure state for async tasks."""
        @self.app.task(shared=False)
        async def async_fail():
            raise ValueError('test error')

        result = async_fail.apply()
        assert result.state == 'FAILURE'


class test_async_task_bound:
    """Tests for bound async tasks (with self/bind=True)."""

    def setup_method(self):
        @self.app.task(bind=True, shared=False)
        async def async_bound_task(self, x, y):
            return x + y

        self.async_bound_task = async_bound_task

    def test_bound_async_task_tracer(self):
        """Test bound async task via tracer."""
        task = self.app._tasks[self.async_bound_task.name]
        tracer = build_tracer(
            task.name, task, eager=True,
            propagate=True, app=self.app,
        )
        result = tracer('test-bound-1', (10, 20), {}, {})
        assert result.retval == 30

    def test_bound_async_task_eager(self):
        """Test bound async task in eager mode."""
        self.app.conf.task_always_eager = True
        result = self.async_bound_task.apply(args=(5, 15))
        assert result.get() == 20

    def test_bound_async_task_access_request(self):
        """Test that bound async tasks can access self.request."""
        @self.app.task(bind=True, shared=False)
        async def async_get_id(self):
            return self.request.id

        self.app.conf.task_always_eager = True
        result = async_get_id.apply(task_id='custom-id-123')
        assert result.get() == 'custom-id-123'

"""The API's request checks and job queue, without Forge."""

import threading
import time
import unittest

from merge_studio import forge_api
from merge_studio.forge_api import ApiError, JobCancelled, JobQueue

CHOICES = [("Weighted Sum", "weighted_sum"), ("Add Difference", "add_difference")]


def wait_for(job, statuses=forge_api.FINISHED, timeout=5.0):
    end = time.time() + timeout
    while job.status not in statuses:
        if time.time() > end:
            raise AssertionError(f"job stuck in {job.status}")
        time.sleep(0.01)


class PickChoiceTests(unittest.TestCase):
    def test_accepts_key_label_and_any_case(self):
        self.assertEqual(forge_api.pick_choice("weighted_sum", CHOICES, "mode"), "weighted_sum")
        self.assertEqual(forge_api.pick_choice("Add Difference", CHOICES, "mode"), "add_difference")
        self.assertEqual(forge_api.pick_choice("WEIGHTED_SUM", CHOICES, "mode"), "weighted_sum")

    def test_default_when_missing_and_error_when_required(self):
        self.assertEqual(forge_api.pick_choice(None, CHOICES, "mode", "weighted_sum"), "weighted_sum")
        with self.assertRaises(ApiError) as ctx:
            forge_api.pick_choice("", CHOICES, "mode")
        self.assertEqual(ctx.exception.status, 400)

    def test_unknown_value_lists_the_keys(self):
        with self.assertRaises(ApiError) as ctx:
            forge_api.pick_choice("lerp", CHOICES, "mode")
        self.assertIn("weighted_sum", ctx.exception.message)


class RequestCheckTests(unittest.TestCase):
    def test_output_name_gets_extension_and_refuses_paths(self):
        self.assertEqual(forge_api.safetensors_name("mix"), "mix.safetensors")
        self.assertEqual(forge_api.safetensors_name("mix.safetensors"), "mix.safetensors")
        for bad in ("../mix", "sub/mix", "C:\\x\\mix", "", "  "):
            with self.assertRaises(ApiError, msg=bad):
                forge_api.safetensors_name(bad)

    def test_unknown_fields_are_refused(self):
        forge_api.reject_unknown({"primary": "a"}, {"primary"}, "merge")
        with self.assertRaises(ApiError) as ctx:
            forge_api.reject_unknown({"primay": "a"}, {"primary"}, "merge")
        self.assertIn("primay", ctx.exception.message)

    def test_lora_list_accepts_dicts_and_pairs(self):
        self.assertEqual(
            forge_api.lora_list([{"name": "a", "strength": 0.5}, ["b", 2], "c", {"name": "d", "weight": "0.3"}]),
            [("a", 0.5), ("b", 2.0), ("c", 1.0), ("d", 0.3)],
        )
        with self.assertRaises(ApiError):
            forge_api.lora_list([{"strength": 1}])

    def test_numbers_and_bools(self):
        self.assertEqual(forge_api.as_float("0.25", "x"), 0.25)
        self.assertEqual(forge_api.as_int(None, "x", 7), 7)
        self.assertTrue(forge_api.as_bool("yes", False))
        self.assertFalse(forge_api.as_bool("false", True))
        with self.assertRaises(ApiError):
            forge_api.as_float("half", "x")

    def test_jsonable_flattens_engine_types(self):
        import dataclasses

        @dataclasses.dataclass
        class Note:
            keys: tuple
            tags: set

        out = forge_api.jsonable({"n": Note(("a", "b"), {1}), 2: object})
        self.assertEqual(out["n"], {"keys": ["a", "b"], "tags": [1]})
        self.assertIsInstance(out["2"], str)

    def test_every_action_declares_its_fields(self):
        self.assertEqual(
            set(forge_api._FIELDS),
            {"merge", "bake", "quantize", "repair", "extract-lora", "lora-merge"},
        )
        self.assertTrue(set(forge_api._RECIPE_TO_API.values()) <= forge_api._FIELDS["merge"])


class JobQueueTests(unittest.TestCase):
    def test_runs_in_order_one_at_a_time_inside_the_lock(self):
        lock = threading.Lock()
        seen, running = [], []
        q = JobQueue(lock=lock)

        def make(i):
            def run(job):
                self.assertTrue(lock.locked())
                running.append(i)
                self.assertEqual(len(running), 1)
                time.sleep(0.02)
                seen.append(i)
                running.remove(i)
                return {"i": i}
            return run

        jobs = [q.submit("merge", {}, make(i), cancellable=True) for i in range(4)]
        for job in jobs:
            wait_for(job)
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertEqual([j.status for j in jobs], ["done"] * 4)
        self.assertEqual(q.describe(jobs[0])["result"], {"i": 0})
        self.assertEqual(q.describe(jobs[0])["progress"], 1.0)

    def test_failure_is_recorded_and_the_queue_goes_on(self):
        ended = []
        q = JobQueue(on_end=lambda job: ended.append(job.id))

        def boom(job):
            raise ValueError("bad header")

        bad = q.submit("merge", {}, boom, cancellable=True)
        good = q.submit("merge", {}, lambda job: "ok", cancellable=True)
        wait_for(good)
        self.assertEqual(bad.status, "failed")
        self.assertIn("bad header", bad.error)
        self.assertEqual(good.status, "done")
        self.assertEqual(ended, [bad.id, good.id])

    def test_queued_job_is_cancelled_without_running(self):
        gate = threading.Event()
        ran = []
        q = JobQueue()
        first = q.submit("merge", {}, lambda job: gate.wait(5), cancellable=False)
        second = q.submit("merge", {}, lambda job: ran.append(1), cancellable=False)
        wait_for(first, (forge_api.STATUS_RUNNING,))
        q.cancel(second.id)
        gate.set()
        wait_for(second)
        self.assertEqual(second.status, "cancelled")
        self.assertEqual(ran, [])

    def test_running_job_is_interrupted_when_it_can_stop(self):
        flag = threading.Event()
        q = JobQueue(interrupt=flag.set)

        def run(job):
            while not flag.is_set():
                time.sleep(0.01)
            raise JobCancelled()

        job = q.submit("merge", {}, run, cancellable=True)
        wait_for(job, (forge_api.STATUS_RUNNING,))
        q.cancel(job.id)
        wait_for(job)
        self.assertEqual(job.status, "cancelled")

    def test_running_job_that_cannot_stop_says_so(self):
        gate = threading.Event()
        q = JobQueue()
        job = q.submit("repair", {}, lambda job: gate.wait(5), cancellable=False)
        wait_for(job, (forge_api.STATUS_RUNNING,))
        with self.assertRaises(ApiError) as ctx:
            q.cancel(job.id)
        self.assertEqual(ctx.exception.status, 409)
        gate.set()
        wait_for(job)
        with self.assertRaises(ApiError) as ctx:
            q.cancel(job.id)
        self.assertEqual(ctx.exception.status, 409)
        with self.assertRaises(ApiError) as ctx:
            q.cancel("ms-999")
        self.assertEqual(ctx.exception.status, 404)

    def test_progress_comes_from_the_probe_while_running(self):
        gate = threading.Event()
        q = JobQueue(probe=lambda: (0.4, "Merging (4/10)"))
        job = q.submit("merge", {}, lambda job: gate.wait(5), cancellable=True)
        wait_for(job, (forge_api.STATUS_RUNNING,))
        described = q.describe(job)
        self.assertEqual((described["progress"], described["message"]), (0.4, "Merging (4/10)"))
        gate.set()
        wait_for(job)


if __name__ == "__main__":
    unittest.main()

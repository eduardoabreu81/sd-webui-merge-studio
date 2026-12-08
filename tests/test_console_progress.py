"""Console progress: one bar per counted phase, one line per other report."""

import unittest

from merge_studio.console_progress import ConsoleProgress


class FakeBar:
    def __init__(self, log, **kwargs):
        self.log = log
        self.total = kwargs["total"]
        self.desc = kwargs["desc"]
        self.n = 0
        self.closed = False
        log.append(("open", self.desc, self.total))

    def update(self, step):
        self.n += step

    def close(self):
        self.closed = True
        self.log.append(("close", self.desc, self.n))


def console(unit="layers"):
    log = []
    lines = []
    progress = ConsoleProgress(unit, bar_factory=lambda **kw: FakeBar(log, **kw), printer=lines.append)
    return progress, log, lines


class ConsoleProgressTests(unittest.TestCase):
    def test_counted_reports_share_one_bar(self):
        progress, log, lines = console()
        for i in range(1, 4):
            progress.message(f"Merging UNet ({i}/5): layers.{i}.weight")

        self.assertEqual(log, [("open", "[Merge Studio] Merging UNet", 5)])
        self.assertEqual(lines, [])

    def test_the_bar_closes_when_it_reaches_its_total(self):
        progress, log, _ = console()
        progress.message("Quantizing (1/2): a")
        progress.message("Quantizing (2/2): b")

        self.assertEqual(log[-1], ("close", "[Merge Studio] Quantizing", 2))

    def test_a_new_phase_ends_the_previous_bar(self):
        progress, log, _ = console()
        progress.message("Merging UNet (3/10): x")
        progress.message("Merging CLIP (1/4): y")

        self.assertEqual(
            log,
            [
                ("open", "[Merge Studio] Merging UNet", 10),
                ("close", "[Merge Studio] Merging UNet", 3),
                ("open", "[Merge Studio] Merging CLIP", 4),
            ],
        )

    def test_other_reports_are_one_line_each_and_end_the_bar(self):
        progress, log, lines = console()
        progress.message("Merging UNet (3/10): x")
        progress.message("Saving file...")

        self.assertEqual(log[-1], ("close", "[Merge Studio] Merging UNet", 3))
        self.assertEqual(lines, ["[Merge Studio] Saving file..."])

    def test_direct_counts_for_extraction(self):
        progress, log, _ = console("modules")
        progress.update("Extracting juggmev1.safetensors", 1, 378)
        progress.update("Extracting juggmev1.safetensors", 200, 378)
        progress.update("Extracting juggmev1.safetensors", 378, 378)

        self.assertEqual(log[0], ("open", "[Merge Studio] Extracting juggmev1.safetensors", 378))
        self.assertEqual(log[-1], ("close", "[Merge Studio] Extracting juggmev1.safetensors", 378))
        self.assertEqual(len(log), 2)

    def test_a_zero_total_draws_nothing(self):
        progress, log, lines = console()
        progress.update("Anything", 0, 0)
        self.assertEqual((log, lines), ([], []))

    def test_close_is_safe_to_repeat(self):
        progress, log, _ = console()
        progress.close()
        progress.message("Quantizing (1/3): a")
        progress.close()
        progress.close()
        self.assertEqual(sum(1 for entry in log if entry[0] == "close"), 1)


if __name__ == "__main__":
    unittest.main()

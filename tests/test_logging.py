import io
import unittest

from main import _TeeStream


class ConsoleLoggingTests(unittest.TestCase):
    def test_tee_stream_mirrors_output_and_flushes(self):
        console = io.StringIO()
        log_file = io.StringIO()
        stream = _TeeStream(console, log_file)
        print("B5 iteration log", file=stream, flush=True)
        self.assertEqual(console.getvalue(), "B5 iteration log\n")
        self.assertEqual(log_file.getvalue(), console.getvalue())


if __name__ == "__main__":
    unittest.main()

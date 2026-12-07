from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

from rsi_framework.tool_output import ToolOutput, _install_tool_outputs, _outputs, read_tool_output
from rsi_framework.tools import _install_tools


class ToolOutputTests(unittest.TestCase):
    def test_small_output_is_complete_without_a_store(self):
        raw = b"x" * 4093 + b"\r\n\xff"
        with ToolOutput() as output:
            output.write(raw)
            first, metadata = output.finish()
        self.assertEqual(first, raw.decode("utf-8", errors="replace"))
        self.assertIsNone(metadata)

    def test_worker_pages_reconstruct_both_valid_and_invalid_utf8(self):
        raw = ("水\r\n🚀ab\rde\n".encode("utf-8") + b"\xff\xe2\x82\r") * 5001
        expected = raw.decode("utf-8", errors="replace")
        with _install_tools([]):
            with ToolOutput() as output:
                for offset in range(0, len(raw), 301):
                    output.write(raw[offset:offset + 301])
                first, metadata = output.finish()
            self.assertEqual(first, expected[:4096])
            self.assertEqual(metadata, {
                "sha256": sha256(raw).hexdigest(),
                "total_bytes": len(raw),
                "total_chars": len(expected),
                "next_offset": 4096,
            })

            digest = metadata["sha256"]
            parts = [first]
            next_offset = metadata["next_offset"]
            while next_offset is not None:
                page = read_tool_output(digest, next_offset, 1313)
                self.assertEqual(page["total_chars"], len(expected))
                parts.append(page["text"])
                next_offset = page["next_offset"]
            self.assertEqual("".join(parts), expected)
            self.assertEqual(read_tool_output(digest, 4093, 65_536)["text"], expected[4093:])
            self.assertEqual(read_tool_output(digest, len(expected), 1), {
                "total_chars": len(expected), "next_offset": None, "text": "",
            })
        self.assertIsNone(read_tool_output(digest, 0, 1))

    def test_duplicate_output_reuses_the_retained_file_and_closes_it_after_use(self):
        raw = b"12345678" * 600
        with _install_tool_outputs():
            store = _outputs.get()
            with ToolOutput() as output:
                output.write(raw)
                first, metadata = output.finish()
            digest = metadata["sha256"]
            saved = store[digest]

            with ToolOutput() as duplicate:
                duplicate.write(raw)
                self.assertEqual(duplicate.finish(), (first, metadata))
            self.assertEqual(len(store), 1)
            self.assertIs(store[digest], saved)
            self.assertFalse(saved.reader.closed)
        self.assertTrue(saved.reader.closed)

    def test_failed_capture_cannot_publish_a_page(self):
        class BrokenCapture(BytesIO):
            def flush(self):
                raise OSError("No space left on device")

        capture = BrokenCapture()
        with _install_tool_outputs(), patch(
            "rsi_framework.tool_output.SpooledTemporaryFile", return_value=capture,
        ):
            with self.assertRaisesRegex(OSError, "No space"):
                with ToolOutput() as output:
                    output.write(b"a" * 8_000)
                    output.finish()
            self.assertTrue(capture.closed)
            self.assertEqual(_outputs.get(), {})

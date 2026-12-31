"""Exercise the actual CLI transport without Android, credentials or runtime data."""
import base64
import contextlib
import io
import json
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import threading
import unittest
from unittest import mock




CLIENT = runpy.run_path(str(Path(__file__).parents[1] / "bootstrap" / "android-call"))
CALL = CLIENT["call"]


class AndroidCallTest(unittest.TestCase):
    def exchange(self, request, make_response):
        observed, errors = [], []
        with tempfile.TemporaryDirectory(prefix="obo-rpc-") as directory:
            address = str(Path(directory) / "socket")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(address)
                listener.listen(1)
                listener.settimeout(2)

                def serve():
                    try:
                        with listener.accept()[0] as connection:
                            connection.settimeout(2)
                            with connection.makefile("rb") as stream:
                                received = json.loads(stream.readline())
                            observed.append(received)
                            response = make_response(received)
                            for start in range(0, len(response), 3):
                                connection.sendall(response[start:start + 3])
                    except Exception as error:
                        errors.append(error)

                worker = threading.Thread(target=serve)
                worker.start()
                result = CALL(request, address, 2)
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
        self.assertEqual(len(observed), 1)
        return result, observed[0]

    def test_fragmented_unicode_and_typed_payload_are_lossless(self):
        request = {"method": "content.call", "params": {"arg": "Строка\n第二行",
                   "extras": {"id": {"type": "long", "value": "9223372036854775807"}}}}
        result, received = self.exchange(request, lambda p: (json.dumps(
            {"id": p["id"], "ok": True, "result": p["params"]}, ensure_ascii=False) + "\n").encode())
        self.assertEqual(result["result"], request["params"])
        self.assertEqual(received["params"], request["params"])
        self.assertNotIn("id", request)

    def test_lost_response_is_unknown_and_does_not_repeat_mutation(self):
        result, _ = self.exchange({"method": "content.insert"}, lambda p: b'{"ok":true')
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["outcome"], "unknown")
        self.assertFalse(result["error"]["retry_automatically"])

    def test_unavailable_socket_has_not_dispatched(self):
        with tempfile.TemporaryDirectory(prefix="obo-rpc-") as directory:
            result = CALL({"method": "capabilities"}, str(Path(directory) / "absent"), 1)
        self.assertEqual(result["error"]["outcome"], "not_dispatched")

    def test_mismatched_response_cannot_confirm_an_operation(self):
        result, _ = self.exchange({"method": "content.insert"},
                                  lambda p: b'{"id":"someone-else","ok":true}\n')
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["outcome"], "unknown")

    def test_permission_error_before_parsing_preserves_real_refusal(self):
        failure = {"id": None, "ok": False, "error": {"type": "java.lang.SecurityException",
                   "message": "Root or host UID required", "outcome": "not_dispatched"}}
        result, _ = self.exchange({"method": "capabilities"}, lambda p: (json.dumps(failure) + "\n").encode())
        self.assertEqual(result, failure)

    def read_to(self, source, page_bytes, fail_at=None):
        """--output against a host that answers at most `page_bytes` a call: the answer, the folder and what was asked."""
        asked = []

        def host(listener):
            while True:
                try:
                    connection = listener.accept()[0]
                except OSError:
                    return
                with connection, connection.makefile("rb") as stream:
                    request = json.loads(stream.readline())
                    offset, length = request["params"].get("offset", 0), request["params"]["length"]
                    asked.append((offset, length))
                    answer = {"id": request["id"], "ok": False, "error": {"message": "provider gone"}}
                    if offset != fail_at:
                        page = source[offset:offset + min(page_bytes, length)]
                        end = offset + len(page)
                        answer = {"id": request["id"], "ok": True, "result": {
                            "source_uri": request["params"]["uri"], "data_base64": base64.b64encode(page).decode(),
                            "next_offset": end if end < len(source) else None}}
                    connection.sendall((json.dumps(answer) + "\n").encode())

        with tempfile.TemporaryDirectory(prefix="obo-rpc-") as directory:
            folder = Path(directory) / "out"
            folder.mkdir()
            (folder / "video.mp4").write_bytes(b"an earlier copy")
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(Path(directory) / "socket"))
            listener.listen(1)
            worker = threading.Thread(target=host, args=(listener,), daemon=True)
            worker.start()
            try:
                result = CLIENT["read_to"](folder / "video.mp4", {"method": "content.read", "params": {
                    "uri": "content://media/7"}}, str(Path(directory) / "socket"), 2)
            finally:
                listener.close()
            return result, {path.name: path.read_bytes() for path in folder.iterdir()}, asked

    def test_output_follows_the_pages_to_the_end_of_a_file(self):
        source = bytes(range(256)) * 3
        result, files, asked = self.read_to(source, 300)
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"]["written_bytes"], len(source))
        self.assertEqual(files, {"video.mp4": source})
        self.assertEqual(asked, [(at, 2 * 1024 * 1024) for at in (0, 300, 600)])  # an older host has no limit of its own

    def test_a_page_that_fails_leaves_the_earlier_file_and_no_partial_one(self):
        result, files, _asked = self.read_to(bytes(1000), 300, fail_at=600)
        self.assertEqual(result["error"]["message"], "provider gone")
        self.assertEqual(files, {"video.mp4": b"an earlier copy"})

    def test_output_takes_one_whole_read_and_nothing_else(self):
        for request in ({"method": "content.write", "params": {}}, {"method": "content.read", "params": []},
                        {"method": "content.read", "params": {"uri": "content://media/7", "length": 512}},
                        {"method": "content.read", "params": {"uri": "content://media/7", "offset": 4}}, []):
            with self.assertRaisesRegex(ValueError, "content.read request without offset and length"):
                CLIENT["read_to"](Path("unused"), request, "unused", 1)

    def test_a_file_that_cannot_be_written_here_is_said_to_be_unsaved(self):
        with tempfile.TemporaryDirectory(prefix="obo-rpc-") as directory:
            folder, request = Path(directory), Path(directory) / "request.json"
            request.write_text(json.dumps({"method": "content.read", "params": {"uri": "content://media/7"}}))
            (folder / "refused.json").write_text(json.dumps({"method": "content.write", "params": {}}))
            for asked, output, outcome in ((request, folder / "absent/video.mp4", "not_saved"), (request, folder, "not_saved"),
                                           (folder / "refused.json", folder / "video.mp4", "not_dispatched"),
                                           (folder / "no-request.json", folder / "video.mp4", "not_dispatched")):
                command, said = ["android-call", "--request", str(asked), "--output", str(output)], io.StringIO()
                with mock.patch.object(sys, "argv", command), contextlib.redirect_stdout(said):
                    self.assertEqual(CLIENT["main"](), 1)
                self.assertEqual(json.loads(said.getvalue())["error"]["outcome"], outcome)


if __name__ == "__main__":
    unittest.main()

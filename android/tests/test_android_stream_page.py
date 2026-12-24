"""Execute the bridge's own paging of a byte stream on a JVM; no device, provider or JSON takes part."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


HARNESS = """package ai.ouroboros.android;
import java.io.*;
import java.util.*;
public class PageTest {
    /** A file of any length without its bytes: the byte at a position is computed, and a skip only moves. At the end it
        answers -1, as Android's AssetFileDescriptor does for a source of declared length. */
    static final class Synthetic extends InputStream {
        final long size; long at;
        Synthetic(long size) { this.size = size; }
        static byte byteAt(long position) { return (byte) (position * 31 + (position >>> 16)); }
        public int read() { return at >= size ? -1 : byteAt(at++) & 0xff; }
        public long skip(long count) { if (at == size) return -1; long moved = Math.min(count, size - at); at += moved; return moved; }
    }
    static void require(boolean value, String detail) { if (!value) throw new AssertionError(detail); }

    /** Read a file the way a caller does: the next request starts where the last answer said. */
    static long follow(long size, long from, String length, List<Integer> pages) throws IOException {
        long at = from;
        while (true) {
            StreamPage page = StreamPage.read(new Synthetic(size), Long.toString(at), length);
            require(page.offset == at, "answered from " + page.offset + " instead of " + at);
            for (int i = 0; i < page.bytes.length; i++)
                require(page.bytes[i] == Synthetic.byteAt(at + i), "wrong byte at " + (at + i));
            pages.add(page.bytes.length); at += page.bytes.length;
            require(page.more == (at < size), "wrong end at " + at);
            if (page.next() == null) return at;
            require(page.next() == at, "next page starts at " + page.next() + " instead of " + at);
        }
    }
    public static void main(String[] args) throws Exception {
        List<Integer> pages = new ArrayList<>();
        int max = StreamPage.MAX_BYTES;
        if (args[0].equals("whole_file_request")) {
            require(follow(64L * max + 5, 0, "5000000000", pages) == 64L * max + 5, "bytes lost");
            require(pages.size() == 65 && Collections.max(pages) == max && pages.get(64) == 5 && max == 2 * 1024 * 1024, "pages " + pages);
        } else if (args[0].equals("past_two_gib")) {
            long size = (1L << 31) + 70000;
            require(follow(size, (1L << 31) - 65536, "65536", pages) == size, "bytes lost");
            require(pages.equals(Arrays.asList(65536, 65536, 4464)), "pages " + pages);
        } else if (args[0].equals("past_the_end")) {
            StreamPage page = StreamPage.read(new Synthetic(10), "25", "65536");
            require(page.offset == 10 && page.bytes.length == 0 && page.next() == null, "invented bytes");
        } else {
            for (String[] bad : new String[][] {{"-1", "1"}, {"1.5", "1"}, {"null", "1"}, {"0", "0"}, {"0", "-1"},
                    {"0", "-2147483649"}})  // an int would read this one as 2147483647
                try { StreamPage.read(new Synthetic(10), bad[0], bad[1]); throw new AssertionError("accepted " + bad[0] + "," + bad[1]); }
                catch (IllegalArgumentException refused) { }
        }
        System.out.println("PASS " + args[0]);
    }
}
"""


@pytest.fixture(scope="module")
def page_java(tmp_path_factory):
    java_home = os.environ.get("JAVA_HOME")
    javac = str(Path(java_home) / "bin/javac") if java_home else shutil.which("javac")
    java = str(Path(java_home) / "bin/java") if java_home else shutil.which("java")
    if not javac or not java:
        pytest.skip("The paging check requires the build JDK")
    output = tmp_path_factory.mktemp("android-stream-page-java")
    package = output / "ai/ouroboros/android"
    package.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "host/src/ai/ouroboros/android/StreamPage.java"
    shutil.copy2(source, package / source.name)
    (package / "PageTest.java").write_text(HARNESS, encoding="utf-8")
    compiled = subprocess.run([javac, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-d", str(output),
        *map(str, output.rglob("*.java"))], capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    def invoke(scenario):
        # A heap that holds one page many times over and never the 128 MiB file.
        result = subprocess.run([java, "-Xmx64m", "-cp", str(output), "ai.ouroboros.android.PageTest", scenario],
            capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.startswith("PASS " + scenario), result.stdout

    return invoke


@pytest.mark.parametrize("scenario", ["whole_file_request", "past_two_gib", "past_the_end", "bad_numbers"])
def test_a_file_of_any_size_is_read_to_its_end_in_bounded_pages(page_java, scenario):
    page_java(scenario)

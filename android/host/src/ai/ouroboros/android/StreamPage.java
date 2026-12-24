package ai.ouroboros.android;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;

/** One page of a byte stream: a file of any size is read in pages that fit the host's heap. */
final class StreamPage {
    /** Half the frame that bounds a request, so a page read here still fits, as Base64, into one content.write. */
    static final int MAX_BYTES = 2 * 1024 * 1024;

    final long offset;
    final byte[] bytes;
    final boolean more;

    private StreamPage(long offset, byte[] bytes, boolean more) {
        this.offset = offset;
        this.bytes = bytes;
        this.more = more;
    }

    /**
     * At most {@code length} bytes, never more than {@link #MAX_BYTES}, from {@code offset} or the stream's earlier end.
     * Both are numbers as the request wrote them; a file, and so either of them, can pass what an int counts.
     */
    static StreamPage read(InputStream input, String offset, String length) throws IOException {
        long from = Long.parseLong(offset), asked = Long.parseLong(length), skipped = 0;
        if (from < 0) throw new IllegalArgumentException("offset must be nonnegative");
        if (asked <= 0) throw new IllegalArgumentException("length must be positive");
        int wanted = (int) Math.min(asked, MAX_BYTES);
        while (skipped < from) {
            long count = input.skip(from - skipped);
            if (count <= 0) { if (input.read() == -1) break; count = 1; }  // a source of declared length answers -1 at its end
            skipped += count;
        }
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        byte[] buffer = new byte[Math.min(wanted, 65536)]; int count;
        while (bytes.size() < wanted && (count = input.read(buffer, 0, Math.min(buffer.length, wanted - bytes.size()))) != -1)
            bytes.write(buffer, 0, count);
        return new StreamPage(skipped, bytes.toByteArray(), input.read() != -1);
    }

    /** Where the next page starts, or null after the last one. */
    Long next() { return more ? offset + bytes.length : null; }
}

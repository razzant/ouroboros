package ai.ouroboros.android;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.TimeUnit;
import java.util.List;
import java.util.LinkedHashSet;
import org.json.JSONObject;

/** Native host operations. The shared launcher owns every core generation. */
final class RuntimeClient {
    static final String CONTROL = "/data/local/ouroboros-phone/bin/core-control";
    static volatile int port = 8765;

    static String baseUrl() { return "http://localhost:" + port; }

    /** A connection to this phone's own core. A Wi-Fi proxy set without exceptions takes even localhost, Panic included. */
    static HttpURLConnection open(String url) throws java.io.IOException {
        return (HttpURLConnection) new URL(url).openConnection(java.net.Proxy.NO_PROXY);
    }

    /** The core took a command but did not confirm it: a Panic still stops, and it must not be resent. */
    static final class Unconfirmed extends java.io.IOException {
        Unconfirmed(String message, Throwable cause) { super(message, cause); }
    }

    static JSONObject request(String path, String method) throws Exception {
        return request(path, method, new JSONObject());
    }

    /** Compact core census for the native status dialog: never waits for the default view's full binding maps. */
    static JSONObject state() throws Exception {
        return request("/api/state?view=compact", "GET");
    }

    /** Panic over HTTP: done only when the core says its stop is saved ({@code "persisted": true}, that very value:
     *  optBoolean takes the string "true" too); any other success, an older core's answered before its save
     *  included, confirms nothing (#5015). */
    static JSONObject panic() throws Exception {
        JSONObject reply = request("/api/command", "POST", new JSONObject().put("cmd", "/panic"));
        if (reply == null || !Boolean.TRUE.equals(reply.opt("persisted")))
            throw new Unconfirmed("The core did not say the stop is saved", null);
        return reply;
    }

    static JSONObject request(String path, String method, JSONObject payload) throws Exception {
        HttpURLConnection connection = open(baseUrl() + path);
        connection.setConnectTimeout(3000);
        connection.setReadTimeout(5000);
        connection.setRequestMethod(method);
        boolean command = !method.equals("GET");
        byte[] bytes = payload.toString().getBytes(StandardCharsets.UTF_8);
        try {
            if (command) {
                connection.setDoOutput(true);
                connection.setRequestProperty("Content-Type", "application/json");
                // Streamed with its length, never buffered: no HTTP stack resends a command on a new connection,
                // and the connection is made here, so a core that is not running fails before any byte (#5015).
                connection.setFixedLengthStreamingMode(bytes.length);
                connection.connect();
            }
            int status;
            String body;
            try {
                if (command) {
                    try (java.io.OutputStream stream = connection.getOutputStream()) {
                        stream.write(bytes);
                    }
                }
                status = connection.getResponseCode();
                if (status < 0) throw new java.io.IOException("The reply is not HTTP");
                InputStream stream = status >= 400 ? connection.getErrorStream() : connection.getInputStream();
                body = stream == null ? "" : read(stream);
            } catch (java.io.IOException dropped) {
                // From its first byte a command may have reached the core, which may exit once it took it: a reply
                // that never came whole confirms nothing (#5015).
                if (!command) throw dropped;
                throw new Unconfirmed("Sent; no complete reply arrived", dropped);
            }
            if (status == 503 && body.contains("\"panic_unconfirmed\""))
                throw new Unconfirmed("HTTP 503: " + body, null);
            JSONObject reply = null;
            try { reply = new JSONObject(body); }
            catch (org.json.JSONException incomplete) {
                // A command's reply cut short confirms nothing, a refusal included (#5015).
                if (command) throw new Unconfirmed("Sent; the reply was incomplete", incomplete);
                if (status >= 200 && status < 300) throw incomplete;
            }
            if (status < 200 || status >= 300) throw new java.io.IOException("HTTP " + status + ": " + body);
            return reply;
        } finally { connection.disconnect(); }
    }

    static String control(String action, String intent) throws Exception {
        // Arguments come only from native Start/boot/status actions, never WebView JS.
        String output = rootCommand(CONTROL + " " + action + " " + intent, null);
        if (action.equals("port")) {
            int discovered = Integer.parseInt(output);
            if (discovered < 1 || discovered > 65535) throw new java.io.IOException("Invalid runtime port");
            port = discovered;
        }
        return output;
    }

    /** Stop, saved where the launcher of a core that is starting, or hangs, ends it. The same root call says the port
     *  to ask, when it can read one. */
    static void saveStop() throws Exception {
        String[] said = rootCommand(CONTROL + " panic owner", null).trim().split(" ");
        if (!said[0].equals("saved")) throw new java.io.IOException("Stop was not saved: " + said[0]);
        if (said.length > 1) port = Integer.parseInt(said[1]);
    }

    /** What stands at Panic's name, as Start's last argument: digits or one word. Empty when nobody could say (an older
     *  script takes no such question): the start then looks itself. */
    static String stood() {
        try {
            String said = control("stood", "owner");
            if (said.matches("none|[0-9]+ [0-9]+")) return " '" + said + "'";
        } catch (Exception unknown) { /* Start asks root again, and says what is wrong with it. */ }
        return "";
    }

    /** How the script's status begins when the core has ended at a saved Stop. */
    static final String ENDED = "Stopped with Panic";

    /** What stands of a Stop, in the words of the script's status: empty when none stands, null when nobody could say. */
    static String standingStop() {
        try {
            String said = control("status", "owner");
            return said.startsWith("Recorded runtime endpoint") ? "" : said;  // so begins a status without a Stop
        } catch (Exception unknown) { return null; }
    }

    static String dnsConfiguration(List<InetAddress> servers) {
        LinkedHashSet<String> addresses = new LinkedHashSet<>();
        for (InetAddress server : servers) addresses.add(server.getHostAddress());
        StringBuilder text = new StringBuilder();
        for (String address : addresses) text.append("nameserver ").append(address).append('\n');
        return text.toString();
    }

    static String dnsWriteCommand(String path) {
        // path is a native constant; DNS bytes enter through stdin, never shell syntax.
        String target = "'" + path.replace("'", "'\\''") + "'";
        return "set -e; target=" + target + "; temporary=$(mktemp \"${target}.ouroboros.XXXXXX\"); "
                + "trap 'rm -f \"$temporary\"' EXIT; cat > \"$temporary\"; "
                + "test -s \"$temporary\" || exit 0; "
                + "if ! cmp -s \"$temporary\" \"$target\"; then chmod 644 \"$temporary\"; "
                + "mv \"$temporary\" \"$target\"; fi";
    }

    static void updateDns(String configuration) throws Exception {
        if (configuration.isEmpty()) return;
        rootCommand(dnsWriteCommand("/data/local/ouroboros-phone/rootfs/etc/resolv.conf"), configuration);
    }

    private static String rootCommand(String command, String input) throws Exception {
        Process process = new ProcessBuilder("su", "-c", command)
                .redirectErrorStream(true).start();
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Thread reader = new Thread(() -> {
            try (InputStream stream = process.getInputStream()) {
                byte[] buffer = new byte[4096]; int count;
                while ((count = stream.read(buffer)) >= 0) bytes.write(buffer, 0, count);
            } catch (Exception ignored) { /* Process exit and status remain authoritative. */ }
        }, "ouroboros-control-output");
        reader.start();
        try {
            try (java.io.OutputStream stream = process.getOutputStream()) {
                if (input != null) stream.write(input.getBytes(StandardCharsets.UTF_8));
            }
            if (!process.waitFor(30, TimeUnit.SECONDS))
                throw new java.io.IOException("The action is not yet confirmed. Check its status before retrying.");
            reader.join(1000);
            String output = bytes.toString("UTF-8").trim();
            if (process.exitValue() != 0) throw new java.io.IOException(output);
            return output;
        } finally {
            if (process.isAlive()) process.destroy();
        }
    }

    static String read(InputStream stream) throws Exception {
        try (InputStream input = stream; ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192]; int count;
            while ((count = input.read(buffer)) >= 0) bytes.write(buffer, 0, count);
            return bytes.toString("UTF-8");
        }
    }
}

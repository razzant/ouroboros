"""Execute the actual CoreService with deterministic work queues and Android stubs,
and the actual RuntimeClient against a scripted local core socket."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading

import pytest


STUBS = {
    "android/Manifest.java": "package android; public final class Manifest { public static final class permission { public static final String ACCESS_BACKGROUND_LOCATION=\"android.permission.ACCESS_BACKGROUND_LOCATION\", ACCESS_COARSE_LOCATION=\"android.permission.ACCESS_COARSE_LOCATION\", ACCESS_FINE_LOCATION=\"android.permission.ACCESS_FINE_LOCATION\"; }}",
    "android/R.java": "package android; public final class R { public static class drawable { public static final int ic_menu_manage=1; }}",
    "android/content/Intent.java": """package android.content; public class Intent {
        private String action; public Intent() {} public Intent(Object c, Class<?> cls) {}
        public String getAction() { return action; }
        public Intent putExtra(String name, boolean value) { return this; }
        public Intent setAction(String value) { action=value; return this; }}""",
    "android/os/IBinder.java": "package android.os; public interface IBinder {}",
    "android/os/Looper.java": "package android.os; public class Looper {}",
    "android/os/Handler.java": "package android.os; public class Handler { public Handler(Looper l) {} }",
    "android/os/Build.java": "package android.os; public class Build { public static class VERSION { public static int SDK_INT=36; }}",
    "android/content/pm/PackageManager.java": "package android.content.pm; public class PackageManager { public static final int PERMISSION_GRANTED=0; }",
    "android/content/pm/ServiceInfo.java": "package android.content.pm; public class ServiceInfo { public static final int FOREGROUND_SERVICE_TYPE_LOCATION=8, FOREGROUND_SERVICE_TYPE_SPECIAL_USE=1073741824; }",
    "android/os/SystemClock.java": """package android.os; public class SystemClock {
        private static long now; public static long elapsedRealtime() { now+=120000; return now; }}""",
    "android/net/Network.java": "package android.net; public class Network {}",
    "android/net/LinkProperties.java": """package android.net; public class LinkProperties {
        public java.util.List<java.net.InetAddress> getDnsServers() { return java.util.Collections.emptyList(); }
        public boolean isPrivateDnsActive() { return false; }}""",
    "android/net/ConnectivityManager.java": """package android.net; public class ConnectivityManager {
        public static class NetworkCallback {
            public void onAvailable(Network n) {} public void onLost(Network n) {}
            public void onLinkPropertiesChanged(Network n, LinkProperties p) {} }
        public void registerDefaultNetworkCallback(NetworkCallback c, android.os.Handler h) {}
        public void unregisterNetworkCallback(NetworkCallback c) {}
        public Network getActiveNetwork() { return null; }
        public LinkProperties getLinkProperties(Network n) { return null; }}""",
    "android/util/Log.java": "package android.util; public class Log { public static int e(String t,String m,Throwable e) { return 0; }}",
    "android/app/PendingIntent.java": """package android.app; public class PendingIntent {
        public static final int FLAG_UPDATE_CURRENT=1, FLAG_IMMUTABLE=2;
        public static PendingIntent getActivity(Object c,int n,android.content.Intent i,int f) { return new PendingIntent(); }
        public static PendingIntent getService(Object c,int n,android.content.Intent i,int f) { return new PendingIntent(); }}""",
    "android/app/Notification.java": """package android.app; public class Notification {
        public String text; public static class Action { public static class Builder {
            public Builder(Object icon,String text,PendingIntent intent) {} public Action build() { return new Action(); }}}
        public static class Builder { private Notification n=new Notification();
            public Builder(Object c,String channel) {} public Builder setSmallIcon(int i) { return this; }
            public Builder setContentTitle(String t) { return this; }
            public Builder setContentText(String t) { n.text=t; return this; }
            public Builder setContentIntent(PendingIntent i) { return this; }
            public Builder addAction(Action a) { return this; } public Builder setOngoing(boolean b) { return this; }
            public Notification build() { return n; }}}""",
    "android/app/NotificationChannel.java": """package android.app; public class NotificationChannel {
        public NotificationChannel(String id,String name,int importance) {} }""",
    "android/app/NotificationManager.java": """package android.app; public class NotificationManager {
        public static final int IMPORTANCE_LOW=2; public final java.util.List<String> messages=new java.util.ArrayList<>();
        public void createNotificationChannel(NotificationChannel c) {}
        public void notify(int id,Notification n) { messages.add(n.text); }
        public void cancel(int id) { messages.add("cancelled "+id); }}""",
    "android/app/Service.java": """package android.app; public class Service {
        public static final int START_STICKY=1, START_NOT_STICKY=2, STOP_FOREGROUND_REMOVE=1, STOP_FOREGROUND_DETACH=2;
        public final NotificationManager notifications=new NotificationManager();
        public final java.util.Set<String> grants=new java.util.HashSet<>(); public int foregroundType;
        public int checkSelfPermission(String permission) { return grants.contains(permission) ? 0 : -1; }
        public <T> T getSystemService(Class<T> cls) { return cls.cast(cls==NotificationManager.class
            ? notifications : new android.net.ConnectivityManager()); }
        public android.os.Looper getMainLooper() { return new android.os.Looper(); }
        public void onCreate() {} public void onDestroy() {}
        public int onStartCommand(android.content.Intent i,int flags,int id) { return 0; }
        public boolean held; public final java.util.List<Integer> ended=new java.util.ArrayList<>();
        public void startForeground(int id,Notification n) { startForeground(id,n,0); }
        public void startForeground(int id,Notification n,int type) { held=true; foregroundType=type; notifications.messages.add(n.text); }
        public void stopForeground(int flags) { held=false; } public void stopSelf(int id) { ended.add(id); }
        public android.os.IBinder onBind(android.content.Intent i) { return null; }}""",
    "org/json/JSONObject.java": """package org.json; public class JSONObject {
        public JSONObject put(String key,Object value) { return this; }}""",
    "ai/ouroboros/android/MainActivity.java": "package ai.ouroboros.android; public class MainActivity {}",
    "ai/ouroboros/android/AndroidBridge.java": """package ai.ouroboros.android; class AndroidBridge {
        static AndroidBridge start(Object c) throws java.io.IOException { return new AndroidBridge(); }
        void close() {} }""",
    "ai/ouroboros/android/RuntimeClient.java": """package ai.ouroboros.android; class RuntimeClient {
        static final java.util.List<String> calls=new java.util.ArrayList<>();
        static final class Unconfirmed extends java.io.IOException { Unconfirmed(String m) { super(m); } }
        static boolean stopped=true, healthFailure=false, controlFailure=false, panicUnconfirmed=false,
            unanswered=false, unsaved=false;
        static Runnable onHealth, onStood, onStart, onCommand;
        static String startResult="running", answered="";
        static String stood() {
            if (onStood!=null) { Runnable hook=onStood; onStood=null; hook.run(); }
            return " 'none'";
        }
        static String dnsConfiguration(java.util.List<java.net.InetAddress> values) { return ""; }
        static void updateDns(String value) {}
        static String control(String action,String intent) throws Exception {
            answered=intent.substring((intent+" ").indexOf(' ')); intent=intent.split(" ")[0];
            calls.add(action+":"+intent);
            if (action.equals("start") && onStart!=null) { Runnable hook=onStart; onStart=null; hook.run(); }
            if (action.equals("start")) {
                if (controlFailure) throw new java.io.IOException("control-failure");
                if (intent.equals("automatic") && stopped) return "stopped";
                stopped=false; return startResult;
            } return "8765";
        }
        static void saveStop() throws Exception {
            calls.add("panic:owner"); if (unsaved) throw new java.io.IOException("Permission denied");
        }
        static org.json.JSONObject request(String path,String method) throws Exception {
            return request(path,method,new org.json.JSONObject());
        }
        static org.json.JSONObject panic() throws Exception {
            return request("/api/command","POST",new org.json.JSONObject().put("cmd","/panic"));
        }
        static org.json.JSONObject request(String path,String method,org.json.JSONObject body) throws Exception {
            calls.add(path);
            if (path.equals("/api/command") && onCommand!=null) { Runnable hook=onCommand; onCommand=null; hook.run(); }
            if (path.equals("/api/command") && unanswered) throw new java.net.ConnectException("refused");
            if (path.equals("/api/command")) stopped=true;
            if (path.equals("/api/command") && panicUnconfirmed) throw new Unconfirmed("HTTP 503: panic_unconfirmed");
            if (path.equals("/api/health") && onHealth!=null) { Runnable hook=onHealth; onHealth=null; hook.run(); }
            if (path.equals("/api/health") && healthFailure) throw new java.io.IOException("health-failure");
            return new org.json.JSONObject();
        }}""",
}

HARNESS = """package ai.ouroboros.android;
import android.content.Intent;
import java.lang.reflect.Field;
import java.util.*;
import java.util.concurrent.*;
public class LifecycleTest {
    static final String PENDING="Start requested. Core readiness is not yet confirmed; check status later.";
    static class Queue extends AbstractExecutorService {
        final ArrayDeque<Runnable> items=new ArrayDeque<>(); boolean closed;
        public void execute(Runnable r) { items.add(r); }
        public void shutdown() { closed=true; }
        public List<Runnable> shutdownNow() { closed=true; items.clear(); return Collections.emptyList(); }
        public boolean isShutdown() { return closed; } public boolean isTerminated() { return closed; }
        public boolean awaitTermination(long t,TimeUnit u) { return closed; }
        void drain() { while (!items.isEmpty()) items.remove().run(); }
    }
    static void require(boolean value,String detail) {
        if (!value) throw new AssertionError(detail+"; calls="+RuntimeClient.calls);
    }
    static void inject(CoreService service,String name,Queue queue) throws Exception {
        Field field=CoreService.class.getDeclaredField(name); field.setAccessible(true);
        ((ExecutorService)field.get(service)).shutdownNow(); field.set(service,queue);
    }
    static void send(CoreService service,String action,int id) {
        int result=service.onStartCommand(action==null ? null : new Intent().setAction(action),0,id);
        require(result==("panic".equals(action) ? 2 : 1),"sticky return differs");
    }
    public static void main(String[] args) throws Exception {
        CoreService service=new CoreService(); Queue work=new Queue(), urgent=new Queue();
        inject(service,"work",work); inject(service,"urgent",urgent);
        service.onCreate(); work.drain(); service.notifications.messages.clear();
        String scenario=args[0];
        try {
            if (scenario.equals("panic_during_start_observation")) {
                RuntimeClient.startResult="starting"; RuntimeClient.healthFailure=true;
                RuntimeClient.onHealth=()-> { send(service,"panic",2); urgent.drain(); };
                send(service,"start",1); work.drain();
                require(RuntimeClient.stopped && RuntimeClient.calls.contains("/api/command"),"in-flight Panic lost");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith(PENDING)
                    || m.startsWith("Action failed")),"stale start outcome overwrote Panic");
            } else if (scenario.equals("panic_unconfirmed")) {
                RuntimeClient.panicUnconfirmed=true;
                send(service,"panic",1); urgent.drain();
                require(RuntimeClient.calls.contains("/api/command"),"Panic not sent");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith("Action failed")),
                    "an accepted but unconfirmed Panic was reported as a failed action");
                require(service.notifications.messages.stream().anyMatch(m->m.startsWith("Stop saved.")),
                    "the unconfirmed Panic was not reported");
            } else if (scenario.startsWith("overtaken_")) { // a slow root shell works for Start, and Stop is pressed meanwhile
                boolean asking=scenario.endsWith("question");
                Runnable stop=()-> { send(service,"panic",2); urgent.drain(); };
                RuntimeClient.startResult="starting"; RuntimeClient.unanswered=true;
                if (asking) RuntimeClient.onStood=stop; else RuntimeClient.onStart=stop;
                send(service,"start",1); work.drain();
                require(RuntimeClient.calls.equals(asking ? Arrays.asList("panic:owner","/api/command")
                    : Arrays.asList("start:owner","panic:owner","/api/command")),
                    "a start that may have taken the Stop for the one it answers opened a core");
                require(asking || RuntimeClient.answered.equals(" 'none'"),"the launcher is not told what stood at Start");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith("The core is starting")),
                    "a stopped start was told as one going on");
            } else if (scenario.startsWith("stop_")) { // saved first, then the core is asked, whatever became of the other
                RuntimeClient.unsaved=scenario.contains("unsaved");
                RuntimeClient.unanswered=!scenario.endsWith("confirmed"); // the core is starting, or hangs
                send(service,"panic",1); urgent.drain();
                require(RuntimeClient.calls.subList(RuntimeClient.calls.size()-2,RuntimeClient.calls.size())
                    .equals(Arrays.asList("panic:owner","/api/command")),"not saved once and then asked once");
                String told=RuntimeClient.unsaved ? "Stop was not confirmed." : "Stop saved.";
                require(service.notifications.messages.stream().filter(m->m.startsWith("Stop ")).collect(java.util.stream.Collectors.toList())
                    .stream().allMatch(m->m.startsWith(told)),"the wrong outcome was told");
                require(service.notifications.messages.stream().anyMatch(m->m.startsWith("Stop "))==RuntimeClient.unanswered,
                    "a stop the core confirmed needs no line, any other has one");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith("Action failed")),
                    "a Stop left the agent's own ongoing notification behind");
            } else if (scenario.equals("overtaken_stop")) { // the core hangs on Stop, and Start is pressed meanwhile
                RuntimeClient.unanswered=true; RuntimeClient.onCommand=()-> send(service,"start",2);
                send(service,"panic",1); urgent.drain();
                require(service.held && service.ended.equals(Arrays.asList(1)),"the older Stop took the Start's foreground");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith("Stop ")),"an outdated Stop was told");
                RuntimeClient.unanswered=false; work.drain();
                require(service.notifications.messages.contains("cancelled 2"),"the last Stop's notice outlived a Start");
                require(service.held && !RuntimeClient.stopped,"the newer Start did not go on");
            } else if (scenario.equals("starting_pending")) {
                RuntimeClient.startResult="starting"; RuntimeClient.healthFailure=true;
                send(service,"start",1); work.drain();
                require(service.notifications.messages.stream().anyMatch(m->m.startsWith(PENDING)),"missing unconfirmed readiness");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith("Action failed")),"start was falsely reported failed");
                require(Collections.frequency(RuntimeClient.calls,"start:owner")==1,"start was repeated");
            } else if (scenario.equals("health_failure") || scenario.equals("control_failure")) {
                RuntimeClient.healthFailure=scenario.equals("health_failure");
                RuntimeClient.controlFailure=scenario.equals("control_failure");
                send(service,RuntimeClient.healthFailure ? "status" : "start",1); work.drain();
                String cause=RuntimeClient.healthFailure ? "health-failure" : "control-failure";
                require(service.notifications.messages.stream().anyMatch(m->m.startsWith("Action failed") && m.contains(cause)),"ordinary failure hidden");
                require(service.notifications.messages.stream().noneMatch(m->m.startsWith(PENDING)),"ordinary failure became readiness pending");
            } else if (scenario.equals("sticky_status")) {
                send(service,null,1); work.drain();
                require(RuntimeClient.calls.stream().noneMatch(c->c.startsWith("start:")),"sticky restoration replayed Start");
            } else if (scenario.equals("foreground_special_only") || scenario.equals("foreground_location")) {
                if (scenario.equals("foreground_location")) {
                    service.grants.add("android.permission.ACCESS_BACKGROUND_LOCATION");
                    service.grants.add("android.permission.ACCESS_COARSE_LOCATION");
                }
                send(service,"status",1); work.drain();
                int special=android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE;
                require((service.foregroundType & special) != 0,"special-use foreground type missing");
                require(((service.foregroundType & android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION) != 0)
                    == scenario.equals("foreground_location"),"location foreground type did not follow background grant");
            } else {
                String[] actions=scenario.split("_"); send(service,actions[0],1); send(service,actions[1],2);
                urgent.drain(); work.drain();
                if (scenario.equals("start_boot") || scenario.equals("boot_start") || scenario.equals("panic_start")) {
                    require(Collections.frequency(RuntimeClient.calls,"start:owner")==1,"owner Start lost or duplicated");
                    require(!RuntimeClient.stopped,"owner Start did not resume");
                    require(!RuntimeClient.calls.contains("/api/command"),"superseded Panic still executed");
                } else {
                    require(RuntimeClient.stopped,"Panic allowed automatic resume");
                    require(!RuntimeClient.calls.contains("start:owner"),"queued Start survived Panic");
                    require(Collections.frequency(RuntimeClient.calls,"/api/command")==1,"Panic lost or duplicated");
                }
            }
            System.out.println("PASS "+scenario+" calls="+RuntimeClient.calls);
        } finally { service.onDestroy(); work.drain(); urgent.drain(); }
    }
}
"""


@pytest.fixture(scope="module")
def lifecycle_java(tmp_path_factory):
    output = tmp_path_factory.mktemp("android-lifecycle-java")
    java_home = os.environ.get("JAVA_HOME")
    javac = str(Path(java_home) / "bin/javac") if java_home else shutil.which("javac")
    java = str(Path(java_home) / "bin/java") if java_home else shutil.which("java")
    if not javac or not java:
        pytest.skip("The service execution check requires the build JDK")
    for name, text in STUBS.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    package = output / "ai/ouroboros/android"
    source = Path(__file__).resolve().parents[1] / "host/src/ai/ouroboros/android/CoreService.java"
    shutil.copy2(source, package / source.name)
    (package / "LifecycleTest.java").write_text(HARNESS, encoding="utf-8")
    compiled = subprocess.run([javac, "-encoding", "UTF-8", "-d", str(output),
        *map(str, output.rglob("*.java"))], capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    def invoke(scenario):
        result = subprocess.run([java, "-Dfile.encoding=UTF-8", "-cp", str(output),
            "ai.ouroboros.android.LifecycleTest", scenario], capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.startswith("PASS " + scenario), result.stdout

    return invoke


@pytest.mark.parametrize("scenario", ["start_boot", "boot_start", "start_panic", "panic_boot",
                                    "panic_start", "sticky_status"])
def test_service_orders_owner_and_automatic_intents(lifecycle_java, scenario):
    lifecycle_java(scenario)


@pytest.mark.parametrize("scenario", ["starting_pending", "health_failure", "control_failure",
                                    "panic_during_start_observation", "panic_unconfirmed"])
def test_start_observation_is_distinct_from_action_failure(lifecycle_java, scenario):
    lifecycle_java(scenario)


@pytest.mark.parametrize("scenario", ["stop_confirmed", "stop_unanswered", "stop_unsaved_confirmed",
                                      "stop_unsaved_unanswered"])
def test_a_stop_is_saved_before_the_core_is_asked_and_neither_needs_the_other(lifecycle_java, scenario):
    lifecycle_java(scenario)


def test_an_older_stop_takes_nothing_from_a_newer_start(lifecycle_java):
    lifecycle_java("overtaken_stop")


@pytest.mark.parametrize("scenario", ["overtaken_question", "overtaken_start"])
def test_a_stop_pressed_while_a_start_is_opening_ends_it(lifecycle_java, scenario):
    """Before the start asked its shell to open a core none is opened; after it the launcher ends at that Stop's file."""
    lifecycle_java(scenario)


@pytest.mark.parametrize("scenario", ["foreground_special_only", "foreground_location"])
def test_foreground_service_type_discloses_background_location_grant(lifecycle_java, scenario):
    lifecycle_java(scenario)


REPLY_STUBS = {  # Android's org.json: a checked JSONException, a cut object does not parse, optBoolean takes "true"
    "org/json/JSONException.java": """package org.json; public class JSONException extends Exception {
        public JSONException(String m) { super(m); }}""",
    "org/json/JSONObject.java": """package org.json; public class JSONObject {
        private String text = "{}";
        public JSONObject() {}
        public JSONObject(String source) throws JSONException {
            text = source.trim();
            if (!text.startsWith("{") || !text.endsWith("}")) throw new JSONException("End of input at " + text);
        }
        public JSONObject put(String key, Object value) throws JSONException {
            text = "{\\"" + key + "\\":\\"" + value + "\\"}"; return this; }
        public Object opt(String key) {
            String flat = text.replace(" ", ""), name = "\\"" + key + "\\":";
            if (!flat.contains(name)) return null;
            String value = flat.substring(flat.indexOf(name) + name.length()).split("[,}]")[0];
            return value.equals("true") || value.equals("false") ? (Object) Boolean.valueOf(value) : value.replace("\\"", ""); }
        public boolean optBoolean(String key) { return "true".equalsIgnoreCase(String.valueOf(opt(key))); }
        public String toString() { return text; }}""",
    "ai/ouroboros/android/ReplyTest.java": """package ai.ouroboros.android;
public class ReplyTest {
    public static void main(String[] args) throws Exception {
        RuntimeClient.port = Integer.parseInt(args[0]);
        try {
            System.out.println("OK " + (args[1].equals("GET") ? RuntimeClient.state()
                    : args[1].equals("stood") ? RuntimeClient.stood()
                    : args[1].equals("standing") ? RuntimeClient.standingStop() : RuntimeClient.panic()));
        } catch (RuntimeClient.Unconfirmed unconfirmed) {
            System.out.println("UNCONFIRMED " + unconfirmed.getMessage() + " | " + unconfirmed.getCause());
        } catch (Exception failed) {
            System.out.println("FAILED " + failed);
        }
    }
}""",
}


def _reply(status, body, length=None, headers=""):
    length = len(body) if length is None else length
    return (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {length}\r\n{headers}"
            f"Connection: close\r\n\r\n").encode() + body


_CORE = {  # what the scripted core does once it has read one whole request
    "ok": lambda c, _l: c.sendall(_reply("200 OK", b'{"status":"ok","persisted":true}')),
    "old_core": lambda c, _l: c.sendall(_reply("200 OK", b'{"status":"ok"}')),  # answered before any save
    "said_true": lambda c, _l: c.sendall(_reply("200 OK", b'{"status":"ok","persisted":"true"}')),
    "said_false": lambda c, _l: c.sendall(_reply("200 OK", b'{"status":"ok","persisted":false}')),
    "unconfirmed": lambda c, _l: c.sendall(_reply("503 Service Unavailable",
                                                  b'{"error":"not saved","code":"panic_unconfirmed"}')),
    "refusal": lambda c, _l: c.sendall(_reply("503 Service Unavailable",
                                              b'{"error":"Panic emergency owner is unavailable."}')),
    "truncated": lambda c, _l: c.sendall(_reply("200 OK", b'{"status":', length=40)),
    "truncated_refusal": lambda c, _l: c.sendall(_reply("503 Service Unavailable", b'{"error":"Panic emerg',
                                                        length=60)),
    "dropped_body": lambda c, _l: c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                            b"Transfer-Encoding: chunked\r\n\r\n40\r\n{\"status\":"),
    "not_http": lambda c, _l: c.sendall(b"not an HTTP reply\r\n\r\n"),
    "no_reply": lambda c, _l: None,
    "no_reply_then_gone": lambda c, listener: listener.close(),  # a resend, were there one, would find no core
}


class _ScriptedCore(threading.Thread):
    def __init__(self, behaviour):
        super().__init__(daemon=True)
        self.behaviour, self.requests = _CORE[behaviour], []
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.port = self.listener.getsockname()[1]

    def run(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return  # closed
            with connection:
                connection.settimeout(10)
                data = b""
                while b"\r\n\r\n" not in data and (chunk := connection.recv(4096)):
                    data += chunk
                head, _, body = data.partition(b"\r\n\r\n")
                length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                               if line.lower().startswith(b"content-length:")), 0)
                while len(body) < length and (chunk := connection.recv(4096)):
                    body += chunk
                self.requests.append(head.split(b"\r\n", 1)[0].decode() + " " + body.decode())
                self.behaviour(connection, self.listener)


@pytest.fixture(scope="module")
def runtime_reply(tmp_path_factory):
    output = tmp_path_factory.mktemp("android-runtime-reply")
    java_home = os.environ.get("JAVA_HOME")
    javac = str(Path(java_home) / "bin/javac") if java_home else shutil.which("javac")
    java = str(Path(java_home) / "bin/java") if java_home else shutil.which("java")
    if not javac or not java:
        pytest.skip("The reply check requires the build JDK")
    for name, text in REPLY_STUBS.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    source = Path(__file__).resolve().parents[1] / "host/src/ai/ouroboros/android/RuntimeClient.java"
    shutil.copy2(source, output / "ai/ouroboros/android" / source.name)
    compiled = subprocess.run([javac, "-encoding", "UTF-8", "-d", str(output),
        *map(str, output.rglob("*.java"))], capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    def invoke(behaviour, method="POST", **environ):
        core = None
        if behaviour == "refused":  # no core listens: the connection is never made
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
        else:
            core = _ScriptedCore(behaviour)
            core.start()
            port = core.port
        try:
            result = subprocess.run([java, "-Djava.net.preferIPv4Stack=true", "-cp", str(output),
                "ai.ouroboros.android.ReplyTest", str(port), method], env={**os.environ, **environ},
                capture_output=True, text=True, timeout=30)
        finally:
            if core is not None:
                core.listener.close()
                core.join(10)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout.strip(), (core.requests if core is not None else [])

    return invoke


@pytest.mark.parametrize("behaviour,outcome", [
    ("ok", 'OK {"status":"ok","persisted":true}'),
    ("old_core", "UNCONFIRMED The core did not say the stop is saved"),  # a success without the saved stop
    ("said_true", "UNCONFIRMED The core did not say the stop is saved"),  # a string is not the core's own answer
    ("said_false", "UNCONFIRMED The core did not say the stop is saved"),
    ("unconfirmed", "UNCONFIRMED HTTP 503"),
    ("refusal", "FAILED java.io.IOException: HTTP 503"),  # a complete refusal: no stop was taken
    ("refused", "FAILED java.net.ConnectException"),  # never connected: ordinary failure
    ("truncated", "UNCONFIRMED "),  # a cut body (the JDK reads it short; Android's stack raises)
    ("truncated_refusal", "UNCONFIRMED "),  # cut: refusal or not is unknown
    ("dropped_body", "UNCONFIRMED "),  # the body's read fails
    ("not_http", "UNCONFIRMED "),  # not HTTP: the JDK raises "Invalid Http response"; a -1 status is the same case
    ("no_reply", "UNCONFIRMED "),
    ("no_reply_then_gone", "UNCONFIRMED "),
])
def test_a_sent_panic_whose_reply_never_came_whole_is_unconfirmed(runtime_reply, behaviour, outcome):
    """#5015: after the command may have been taken, only a complete answer decides; never "Action failed". Exactly
    one POST per press whatever the core does (X6): a streamed body is never resent on a new connection."""
    printed, requests = runtime_reply(behaviour)
    assert printed.startswith(outcome), printed
    assert behaviour == "refused" or len(requests) == 1 and '"cmd":"/panic"' in requests[0], requests


@pytest.mark.parametrize("behaviour", ["old_core", "truncated", "dropped_body", "no_reply"])
def test_a_status_read_cut_short_stays_an_ordinary_failure(runtime_reply, behaviour):
    printed, requests = runtime_reply(behaviour, method="GET")
    expected = 'OK {"status":"ok"}' if behaviour == "old_core" else "FAILED "
    assert printed.startswith(expected), printed
    assert requests and set(requests) == {"GET /api/state?view=compact HTTP/1.1 "}, requests
    assert behaviour != "old_core" or len(requests) == 1, requests


@pytest.mark.parametrize("said,code,handed_on", [
    ("none", 0, "OK  'none'"), ("7 1766600000", 0, "OK  '7 1766600000'"), ("", 0, "OK"),
    ("Usage: core-control start|panic|port|status", 2, "OK"), ("1 2'; reboot; '", 0, "OK")])
def test_start_hands_its_shell_only_an_answer_of_the_expected_shape(runtime_reply, tmp_path, said, code, handed_on):
    """It goes back into a root command line. An older script knows no such question: that Start looks by itself."""
    root = tmp_path / "su"
    root.write_text(f"#!/bin/sh\ncat <<'END'\n{said}\nEND\nexit {code}\n", encoding="utf-8")
    root.chmod(0o755)
    printed, _ = runtime_reply("refused", method="stood", PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert printed == handed_on


@pytest.mark.parametrize("first,code,shown", [
    ("The stop is saved, but the core still answers: it has not ended yet.", 0, "OK {}\nLive core probe"),
    ("Stopped with Panic. Use Start to resume.", 0, "OK {}\nLive core probe"),
    ("Recorded runtime endpoint: http://127.0.0.1:", 0, "OK"), ("Invalid runtime port", 2, "OK null")])
def test_the_notices_window_says_a_standing_stop_in_the_scripts_own_words(runtime_reply, tmp_path, first, code, shown):
    assert first in (Path(__file__).resolve().parents[1] / "bootstrap/core-control").read_text(encoding="utf-8")
    root = tmp_path / "su"
    root.write_text(f"#!/bin/sh\necho '{first}'\necho 'Live core probe'\nexit {code}\n", encoding="utf-8")
    root.chmod(0o755)
    printed, _ = runtime_reply("refused", method="standing", PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert printed == shown.format(first)

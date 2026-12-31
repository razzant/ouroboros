package ai.ouroboros.android;

import android.app.*;
import android.content.Intent;
import android.os.IBinder;
import android.os.Handler;
import android.net.ConnectivityManager;
import android.net.LinkProperties;
import android.net.Network;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Android bridge lifetime, independent of WebView; only the shared launcher supervises the core. */
public final class CoreService extends Service {
    private final ExecutorService work = Executors.newSingleThreadExecutor();
    private final ExecutorService urgent = Executors.newSingleThreadExecutor();
    private final java.util.concurrent.atomic.AtomicInteger operation = new java.util.concurrent.atomic.AtomicInteger();
    private static final String CHANNEL = "ouroboros_runtime";
    private static final long START_OBSERVATION_MS = 60000;
    private AndroidBridge bridge;
    private ConnectivityManager connectivity;
    private ConnectivityManager.NetworkCallback networkCallback;
    private Network currentNetwork;
    private final java.util.concurrent.atomic.AtomicInteger dnsRevision = new java.util.concurrent.atomic.AtomicInteger();
    private volatile boolean closed;
    private volatile String networkNote = "";
    private volatile String runtimeText = "Checking core status";
    private volatile String queuedDns = null;
    private String queuedNetworkNote = null;

    @Override public void onCreate() {
        super.onCreate();
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, "Ouroboros", NotificationManager.IMPORTANCE_LOW));
        connectivity = getSystemService(ConnectivityManager.class);
        networkCallback = new ConnectivityManager.NetworkCallback() {
            @Override public void onAvailable(Network network) { currentNetwork = network; }
            @Override public void onLinkPropertiesChanged(Network network, LinkProperties properties) {
                if (network.equals(currentNetwork)) updateNetworkDns(properties);
            }
            @Override public void onLost(Network network) {
                if (network.equals(currentNetwork)) { currentNetwork = null; updateNetworkDns(null); }
            }
        };
        connectivity.registerDefaultNetworkCallback(networkCallback, new Handler(getMainLooper()));
        currentNetwork = connectivity.getActiveNetwork();
        updateNetworkDns(currentNetwork == null ? null : connectivity.getLinkProperties(currentNetwork));
    }

    private Notification notification(String text) {
        runtimeText = text;
        if (!networkNote.isEmpty()) text += " · " + networkNote;
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Intent stop = new Intent(this, CoreService.class).setAction("panic");
        PendingIntent panic = PendingIntent.getService(this, 1, stop,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL).setSmallIcon(android.R.drawable.ic_menu_manage)
                .setContentTitle("Ouroboros").setContentText(text).setContentIntent(open)
                .addAction(new Notification.Action.Builder(null, "Stop agent", panic).build())
                .setOngoing(true).build();
    }

    private void updateNetworkDns(LinkProperties properties) {
        if (closed) return;
        String dns = properties == null ? "" : RuntimeClient.dnsConfiguration(properties.getDnsServers());
        String note = dns.isEmpty() ? "No current DNS servers; the Linux file was left unchanged" : "";
        if (properties != null && android.os.Build.VERSION.SDK_INT >= 28 && properties.isPrivateDnsActive())
            note += (note.isEmpty() ? "" : "; ") + "Android Private DNS is not transferred to ordinary Linux DNS";
        if (dns.equals(queuedDns) && note.equals(queuedNetworkNote)) return;
        queuedDns = dns; queuedNetworkNote = note;
        networkNote = note;
        int revision = dnsRevision.incrementAndGet();
        work.execute(() -> {
            if (closed || revision != dnsRevision.get()) return;
            try { RuntimeClient.updateDns(dns); }
            catch (Exception error) {
                if (closed || revision != dnsRevision.get()) return;
                queuedDns = null; // A later network/control event may retry after root is granted.
                networkNote = "Could not update Linux DNS";
                android.util.Log.e("OuroborosHost", "Linux DNS update failed", error);
            }
            if (!closed && revision == dnsRevision.get())
                getSystemService(NotificationManager.class).notify(1, notification(runtimeText));
        });
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        // Android may recreate the sticky service after process death. Restore
        // the bridge alone: replaying a previous Start would defeat Panic.
        String action = intent == null || intent.getAction() == null ? "status" : intent.getAction();
        // A late automatic check must not cancel a queued owner Start or Panic.
        int request = ("start".equals(action) || "panic".equals(action))
                ? operation.incrementAndGet() : operation.get();
        startForegroundOwnerNotification();
        if (!"panic".equals(action)) {
            currentNetwork = connectivity.getActiveNetwork();
            updateNetworkDns(currentNetwork == null ? null : connectivity.getLinkProperties(currentNetwork));
        }
        Exception unavailable = null;
        // Socket lifetime is owned on Android's main thread, like onDestroy.
        if (bridge == null && !"panic".equals(action)) {
            try { bridge = AndroidBridge.start(this); }
            catch (java.io.IOException error) { unavailable = error; }
        }
        final Exception bridgeFailure = unavailable;
        ("panic".equals(action) ? urgent : work).execute(() -> {
            try {
                if (request != operation.get()) return;
                boolean starting = false, pressed = "start".equals(action) || "panic".equals(action);
                if (pressed) getSystemService(NotificationManager.class).cancel(2);  // the last Stop's own notice is outdated
                if ("panic".equals(action)) {
                    // Saved first: a core that is starting, or hangs, is ended by its launcher at that file. Then the
                    // core is asked, whatever became of that: it stops at once and says so.
                    boolean saved = false, confirmed = false;
                    try { RuntimeClient.saveStop(); saved = true; }
                    catch (Exception unsaved) { android.util.Log.e("OuroborosHost", "Stop was not saved", unsaved); }
                    try { RuntimeClient.panic(); confirmed = true; }
                    catch (Exception unanswered) {
                        android.util.Log.e("OuroborosHost", "Panic was not confirmed by the core", unanswered);
                    }
                    // A Start pressed while the core was asked holds the foreground by now, and tells its own outcome.
                    boolean newest = request == operation.get();  // read before this service may end, which changes it too
                    if (newest) stopForeground(STOP_FOREGROUND_REMOVE);
                    stopSelf(startId);
                    // Never an ongoing "Action failed" with the agent's own controls (#5015).
                    if (newest && !confirmed)
                        getSystemService(NotificationManager.class).notify(2, new Notification.Builder(this, CHANNEL)
                            .setSmallIcon(android.R.drawable.ic_menu_manage).setContentTitle("Ouroboros")
                            .setContentText(saved ? "Stop saved. The core has not confirmed it; tap to check."
                                    : "Stop was not confirmed. Tap to press Stop again.")
                            .setContentIntent(PendingIntent.getActivity(this, 2,
                                    new Intent(this, MainActivity.class).putExtra("status", true),
                                    PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE)).build());
                    return;
                }
                if (bridgeFailure != null)
                    android.util.Log.e("OuroborosHost", "Native Android tools unavailable", bridgeFailure);
                if ("start".equals(action) || "boot".equals(action)) {
                    // What this start answers is read before this looks again: a Stop pressed until now ends it here,
                    // and one pressed later is another file, at which the launcher ends.
                    String stood = RuntimeClient.stood();
                    if (request != operation.get()) return;
                    String result = RuntimeClient.control("start", ("boot".equals(action) ? "automatic" : "owner") + stood);
                    if (request != operation.get()) return;
                    if (result.equals("stopped")) {
                        getSystemService(NotificationManager.class).notify(1, notification("Stopped by the owner. Choose Start core to continue."));
                        stopForeground(STOP_FOREGROUND_DETACH);
                        stopSelf(startId); return;
                    }
                    starting = result.equals("starting");
                }
                if (starting) getSystemService(NotificationManager.class).notify(1, notification("The core is starting…"));
                long deadline = android.os.SystemClock.elapsedRealtime() + (starting ? START_OBSERVATION_MS : 0);
                while (true) {
                    if (request != operation.get()) return;
                    try {
                        RuntimeClient.control("port", "owner");
                        RuntimeClient.request("/api/health", "GET");
                        break;
                    } catch (Exception error) {
                        if (!starting) throw error;
                        if (android.os.SystemClock.elapsedRealtime() >= deadline) {
                            if (request != operation.get()) return;
                            getSystemService(NotificationManager.class).notify(1, notification(
                                    "Start requested. Core readiness is not yet confirmed; check status later."));
                            return;
                        }
                        Thread.sleep(1000);
                    }
                }
                if (request != operation.get()) return;
                getSystemService(NotificationManager.class).notify(1, notification(bridgeFailure == null
                        ? "The core is running on this phone" : "The core is running. Android tools are unavailable: "
                        + bridgeFailure.getMessage()));
            } catch (Exception error) {
                if (request != operation.get()) return;
                android.util.Log.e("OuroborosHost", "Native control failed: " + action, error);
                getSystemService(NotificationManager.class).notify(1,
                        notification("Action failed. Open status: " + error.getMessage()));
            }
        });
        return "panic".equals(action) ? START_NOT_STICKY : START_STICKY;
    }

    private void startForegroundOwnerNotification() {
        Notification value = notification("Checking core status");
        if (android.os.Build.VERSION.SDK_INT >= 34) {
            int type = android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE;
            boolean background = checkSelfPermission(android.Manifest.permission.ACCESS_BACKGROUND_LOCATION)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED;
            if (background && (checkSelfPermission(android.Manifest.permission.ACCESS_COARSE_LOCATION)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED
                    || checkSelfPermission(android.Manifest.permission.ACCESS_FINE_LOCATION)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED))
                type |= android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION;
            startForeground(1, value, type);
        } else startForeground(1, value);
    }

    @Override public void onDestroy() {
        closed = true; dnsRevision.incrementAndGet();
        if (networkCallback != null) connectivity.unregisterNetworkCallback(networkCallback);
        operation.incrementAndGet();
        if (bridge != null) bridge.close();
        work.shutdownNow(); urgent.shutdown(); super.onDestroy();
    }
    @Override public IBinder onBind(Intent intent) { return null; }
}

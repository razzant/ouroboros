#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#import <time.h>
#import <unistd.h>

static NSString *root, *origin, *scene, *last;
static NSString *phase = @"launch";
static BOOL cover;
static NSWindow *win;
static WKWebView *web;

static NSArray *rect(NSRect r) { return @[@(r.origin.x), @(r.origin.y), @(r.size.width), @(r.size.height)]; }

static void logRow(NSString *kind, NSDictionary *details) {
    NSMutableDictionary *r = [@{
        @"kind":kind, @"phase":phase, @"pid":@(getpid()), @"windowID":@(win.windowNumber),
        @"active":@(NSApp.isActive), @"key":@(win.isKeyWindow), @"hidden":@(NSApp.isHidden),
        @"visible":@(win.isVisible), @"occlusionVisible":@((win.occlusionState & NSWindowOcclusionStateVisible) != 0),
        @"wall_ms":@([NSDate date].timeIntervalSince1970 * 1000),
        @"native_ns":@(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)), @"window":rect(win.frame)
    } mutableCopy];
    if (web) r[@"webScreen"] = rect([win convertRectToScreen:[web convertRect:web.bounds toView:nil]]);
    if (details) [r addEntriesFromDictionary:details];
    NSString *file = [root stringByAppendingPathComponent:cover ? @"cover.jsonl" : @"app.jsonl"];
    NSData *json = [NSJSONSerialization dataWithJSONObject:r options:0 error:NULL];
    FILE *f = fopen(file.fileSystemRepresentation, "a");
    if (f && json) { fwrite(json.bytes, 1, json.length, f); fputc('\n', f); }
    if (f) fclose(f);
}

static NSRect probeFrame(NSRect s) {
    return NSMakeRect(NSMinX(s) + 40, NSMinY(s) + 35, MIN(NSWidth(s) - 80, 1231), MIN(NSHeight(s) - 70, 779));
}

@interface Driver : NSObject <NSApplicationDelegate, WKNavigationDelegate, WKScriptMessageHandler>
@end
@implementation Driver
- (void)snapshot:(NSString *)name {
    if (!NSApp.isActive || NSApp.isHidden || !win.isKeyWindow || !web) { logRow(@"snapshot_unavailable", @{@"tag":name}); return; }
    logRow(@"snapshot_begin", @{@"tag":name});
    [web takeSnapshotWithConfiguration:nil completionHandler:^(NSImage *image, NSError *error) {
        NSBitmapImageRep *bitmap = image ? [[NSBitmapImageRep alloc] initWithData:image.TIFFRepresentation] : nil;
        NSData *png = [bitmap representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        BOOL saved = !error && [png writeToFile:[root stringByAppendingPathComponent:[name stringByAppendingString:@".png"]] atomically:YES];
        logRow(@"snapshot_end", @{@"tag":name, @"saved":@(saved)});
    }];
}
- (void)userContentController:(WKUserContentController *)c didReceiveScriptMessage:(WKScriptMessage *)m {
    if (m.webView != web || !m.frameInfo.mainFrame || ![m.body isKindOfClass:NSDictionary.class]) return;
    NSDictionary *r = m.body;
    logRow(@"js", @{@"js":r});
    NSString *kind = r[@"kind"];
    if ([kind isEqualToString:@"early"] || [kind isEqualToString:@"settled"]) [self snapshot:kind];
}
- (void)webView:(WKWebView *)view decidePolicyForNavigationAction:(WKNavigationAction *)a decisionHandler:(void (^)(WKNavigationActionPolicy))decide {
    decide([a.request.URL.absoluteString hasPrefix:[origin stringByAppendingString:@"/"]]
        ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}
- (void)webView:(WKWebView *)view didFinishNavigation:(WKNavigation *)n { logRow(@"navigation-finished", nil); }
- (void)webViewWebContentProcessDidTerminate:(WKWebView *)view { logRow(@"content-process-terminated", nil); }
- (void)notice:(NSNotification *)n { logRow(n.name, nil); }

- (void)pressNavigation:(NSString *)page {
    if (!NSApp.isActive || !win.isKeyWindow || NSApp.isHidden) { logRow(@"click_missing", @{@"page":page}); return; }
    [web evaluateJavaScript:[NSString stringWithFormat:@"window.__mainfresh.target('%@')", page] completionHandler:^(id result, NSError *error) {
        if (error || ![result isKindOfClass:NSArray.class] || [result count] != 4 || !NSApp.isActive || !win.isKeyWindow) {
            logRow(@"click_missing", @{@"page":page}); return;
        }
        double width = [result[2] doubleValue], height = [result[3] doubleValue];
        if (width <= 0 || height <= 0) { logRow(@"click_missing", @{@"page":page}); return; }
        NSPoint p = NSMakePoint([result[0] doubleValue] * NSWidth(web.bounds) / width,
                                [result[1] doubleValue] * NSHeight(web.bounds) / height);
        if (!web.isFlipped) p.y = NSHeight(web.bounds) - p.y;
        if (!NSPointInRect(p, web.bounds)) { logRow(@"click_missing", @{@"page":page}); return; }
        p = [web convertPoint:p toView:nil];
        for (NSNumber *t in @[@(NSEventTypeLeftMouseDown), @(NSEventTypeLeftMouseUp)]) {
            const NSEventType type = t.unsignedIntegerValue;
            [NSApp postEvent:[NSEvent mouseEventWithType:type location:p modifierFlags:0 timestamp:NSProcessInfo.processInfo.systemUptime
                windowNumber:win.windowNumber context:nil eventNumber:0 clickCount:1 pressure:type == NSEventTypeLeftMouseDown ? 1 : 0] atStart:NO];
        }
        logRow(@"click_enqueued", @{@"page":page});
    }];
}
- (void)tick:(NSTimer *)timer {
    NSString *s = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:cover ? @"cover.command" : @"app.command"]
                                            encoding:NSUTF8StringEncoding error:NULL];
    if (![s hasSuffix:@"\n"] || [s isEqualToString:last]) return;
    last = s;
    NSArray *words = [[s substringToIndex:s.length - 1] componentsSeparatedByString:@" "];
    if (words.count != 2) return;
    phase = words[0];
    NSString *action = words[1];
    logRow(@"command", @{@"action":action});
    if ([action isEqualToString:@"quit"]) [NSApp terminate:nil];
    if (cover) return;
    if ([action isEqualToString:@"hide"]) [NSApp hide:nil];
    if ([action isEqualToString:@"settings"] || [action isEqualToString:@"chat"]) [self pressNavigation:action];
    // Arm only while visible and before the action. No evaluateJavaScript on a hidden page or on native return.
    if ([action isEqualToString:@"arm"]) {
        [web evaluateJavaScript:[NSString stringWithFormat:@"window.__mainfresh.arm('%@')", scene] completionHandler:^(id _, NSError *error) {
            if (error) logRow(@"arm_error", nil);
        }];
    }
}
- (void)applicationDidFinishLaunching:(NSNotification *)n {
    NSRect screen = NSScreen.mainScreen.visibleFrame, pf = probeFrame(screen);
    NSRect frame = cover ? NSMakeRect(NSMaxX(pf) - 150, NSMinY(pf) + 75, 165, NSHeight(pf) - 125) : pf;
    win = [[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable
                                       backing:NSBackingStoreBuffered defer:NO];
    [win setFrame:frame display:NO];
    win.title = cover ? @"Synthetic cover" : @"Main return · synthetic WKWebView";
    if (cover) {
        win.opaque = YES;
        win.backgroundColor = NSColor.systemIndigoColor;
    } else {
        NSString *script = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"probe.js"] encoding:NSUTF8StringEncoding error:NULL];
        NSString *port = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"port"] encoding:NSUTF8StringEncoding error:NULL];
        if (!script.length || port.intValue < 1 || port.intValue > 65535) { logRow(@"missing_fixture", nil); [NSApp terminate:nil]; return; }
        WKWebViewConfiguration *config = [WKWebViewConfiguration new];
        config.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
        [config.userContentController addScriptMessageHandler:self name:@"probe"];
        [config.userContentController addUserScript:[[WKUserScript alloc] initWithSource:script injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES]];
        web = [[WKWebView alloc] initWithFrame:NSZeroRect configuration:config];
        web.navigationDelegate = self;
        web.pageZoom = 1.2;
        win.contentView = web;
        [win makeFirstResponder:web];
        origin = [NSString stringWithFormat:@"http://127.0.0.1:%d", port.intValue];
        [web loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:[origin stringByAppendingString:@"/"]]]];
    }
    for (NSString *name in @[NSApplicationDidBecomeActiveNotification, NSApplicationDidResignActiveNotification,
         NSApplicationDidHideNotification, NSApplicationDidUnhideNotification, NSWindowDidBecomeKeyNotification,
         NSWindowDidResignKeyNotification, NSWindowDidChangeOcclusionStateNotification]) {
        [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(notice:) name:name object:nil];
    }
    [win makeKeyAndOrderFront:nil];
    [NSApp activate];
    logRow(@"launch", @{@"screen":rect(screen), @"os":NSProcessInfo.processInfo.operatingSystemVersionString,
        @"webKit":[[NSBundle bundleForClass:WKWebView.class] objectForInfoDictionaryKey:@"CFBundleVersion"] ?: @"unknown"});
    [NSTimer scheduledTimerWithTimeInterval:0.15 target:self selector:@selector(tick:) userInfo:nil repeats:YES];
}
- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)flag {
    logRow(@"native-reopen", @{@"hadVisibleWindows":@(flag)});
    [NSApp unhide:nil];
    [win makeKeyAndOrderFront:nil];
    return NO;
}
- (void)applicationWillTerminate:(NSNotification *)n { logRow(@"owned-terminate", nil); }
@end

int main(void) {
    @autoreleasepool {
        NSBundle *bundle = NSBundle.mainBundle;
        root = [bundle.bundlePath stringByDeletingLastPathComponent];
        cover = [bundle.bundleIdentifier hasSuffix:@".cover"];
        scene = [bundle objectForInfoDictionaryKey:@"QAWindowScene"];
        if (![@[@"settings", @"hide", @"occlusion"] containsObject:scene]) return 2;
        NSApplication *app = NSApplication.sharedApplication;
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        Driver *driver = [Driver new];
        app.delegate = driver;
        [app run];
    }
    return 0;
}

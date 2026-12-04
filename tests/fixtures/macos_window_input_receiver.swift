// Opt-in receiver for the two-window native cursor experiment. Never logs typed text.
import AppKit
import CoreGraphics
import Darwin

let keyTag: Int64 = 0x4F424B4559
let clickTag: Int64 = 0x4F55524F  // The production input tag.
let letters = "q7m3c8t4v2z6h5n9"
let markOrigins = [(65, 75), (235, 120), (360, 225)]
let decoyWidth: CGFloat = 120
let args = CommandLine.arguments
guard args.count == 4, ["target", "decoy"].contains(args[1]) else { exit(2) }
let role = args[1], title = args[2]
let output: FileHandle = {
    guard FileManager.default.createFile(atPath: args[3], contents: nil),
          let file = FileHandle(forWritingAtPath: args[3]) else { exit(2) }
    return file
}()

func log(_ event: String, _ detail: [String: Any] = [:]) {
    var row = detail
    row["event"] = event
    row["uptime_ns"] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    let data = try! JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
    output.write(data + Data([10]))
}

func mouseReceipt(_ source: String, _ event: NSEvent, window: Int) {
    guard let cg = event.cgEvent, cg.getIntegerValueField(.eventSourceUserData) == clickTag else { return }
    let local = event.locationInWindow
    let global = cg.location
    log(source, ["phase": event.type == .leftMouseDown ? "down" : "up", "window": window,
                 "local": [local.x, local.y], "global": [global.x, global.y]])
}

final class ReceiverApplication: NSApplication {
    override func nextEvent(matching mask: NSEvent.EventTypeMask, until expiration: Date?,
                            inMode mode: RunLoop.Mode, dequeue: Bool) -> NSEvent? {
        let next = super.nextEvent(matching: mask, until: expiration, inMode: mode, dequeue: dequeue)
        if dequeue, let event = next {
            switch event.type {
            case .leftMouseDown, .leftMouseUp:
                // NSButton's normal tracking loop can dequeue mouse-up itself.
                mouseReceipt("queued_mouse", event, window: event.windowNumber)
                if event.cgEvent?.getIntegerValueField(.eventSourceUserData) != clickTag {
                    log("untagged", ["kind": "mouse"])
                }
            case .keyDown, .keyUp:
                if event.cgEvent?.getIntegerValueField(.eventSourceUserData) != keyTag {
                    log("untagged", ["kind": "key"])
                }
            default: break
            }
        }
        return next
    }
}

final class ReceiverWindow: NSWindow {
    var typing = false
    var canary: NSTextView?

    override func sendEvent(_ event: NSEvent) {
        let tag = event.cgEvent?.getIntegerValueField(.eventSourceUserData)
        if event.type == .keyDown || event.type == .keyUp {
            guard tag == keyTag && typing else { return }
            if event.type == .keyDown { log("key", ["window": windowNumber]) }
        } else if event.type == .leftMouseDown || event.type == .leftMouseUp {
            guard tag == clickTag else { return }
            mouseReceipt("window_mouse", event, window: windowNumber)
        }
        super.sendEvent(event)
    }

    override func becomeKey() {
        super.becomeKey()
        log("key_window", ["window": windowNumber, "key": true])
    }

    override func resignKey() {
        super.resignKey()
        log("key_window", ["window": windowNumber, "key": false])
    }
}

final class Targets: NSView {
    var repaintCount = 0
    override var isFlipped: Bool { true }
    override func draw(_ rect: NSRect) {
        NSColor(srgbRed: 0.12, green: 0.48, blue: 0.24, alpha: 1).setFill()
        bounds.fill()
        NSColor(srgbRed: 0.12, green: 0.75, blue: 0.95, alpha: 1).setFill()
        for (x, y) in markOrigins {
            NSRect(x: x - 10, y: y - 7, width: 46, height: 4).fill()
            NSRect(x: x - 10, y: y + 29, width: 46, height: 4).fill()
        }
        if repaintCount > 0 {
            if repaintCount % 2 == 1 {
                NSColor(srgbRed: 0.95, green: 0.92, blue: 0.09, alpha: 1).setFill()
            } else {
                NSColor(srgbRed: 0.09, green: 0.15, blue: 0.94, alpha: 1).setFill()
            }
            NSRect(x: 18, y: 36, width: 34, height: 24).fill()
        }
    }
}

final class Fixture: NSObject, NSApplicationDelegate {
    var windows: [String: ReceiverWindow] = [:]
    var effects = 0

    @objc func buttonPressed(_ button: NSButton) {
        effects += 1
        log("effect", ["window": button.window?.windowNumber ?? 0, "button": button.tag, "count": effects])
    }

    func applicationDidBecomeActive(_ note: Notification) { log("activated") }
    func applicationDidResignActive(_ note: Notification) { log("deactivated") }

    func applicationDidFinishLaunching(_ note: Notification) {
        show(role)
        DispatchQueue.global().async {
            while let line = readLine() {
                DispatchQueue.main.async { self.command(line) }
            }
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }

    func show(_ role: String) {
        let rect = NSRect(x: 0, y: 0, width: role == "decoy" ? decoyWidth : 490, height: 312)
        let win = ReceiverWindow(contentRect: rect, styleMask: [.titled], backing: .buffered, defer: false)
        win.isReleasedWhenClosed = false
        win.title = title + "-" + role
        let visible = NSScreen.main!.visibleFrame
        let offset: CGFloat = role == "decoy" ? 26 : 0
        win.setFrameTopLeftPoint(NSPoint(x: visible.minX + 60 + offset, y: visible.maxY - 45 - offset))
        if role == "target" {
            let targets = Targets(frame: rect)
            for (index, (x, y)) in markOrigins.enumerated() {
                let button = NSButton(title: String(index + 1), target: self, action: #selector(buttonPressed(_:)))
                button.frame = NSRect(x: x - 6, y: y, width: 38, height: 26)
                button.tag = index
                targets.addSubview(button)
            }
            win.contentView = targets
            win.orderFrontRegardless()
        } else {
            let text = NSTextView(frame: rect)
            text.isRichText = false
            text.isAutomaticQuoteSubstitutionEnabled = false
            text.isAutomaticTextReplacementEnabled = false
            text.backgroundColor = NSColor(srgbRed: 0.76, green: 0.52, blue: 0.25, alpha: 1)
            win.contentView = text
            win.canary = text
            win.makeKeyAndOrderFront(nil)
            win.makeFirstResponder(text)
            NSApp.activate(ignoringOtherApps: true)
        }
        windows[role] = win
        let marks = role == "target" ? markOrigins.map { (x, y) in
            let local = win.contentView!.convert(NSPoint(x: x + 13, y: y + 13), to: nil)
            let screen = win.convertPoint(toScreen: local)
            return ["local": [local.x, local.y],
                    "global": [screen.x, CGDisplayBounds(CGMainDisplayID()).height - screen.y]]
        } : []
        log("ready", ["role": role, "window": win.windowNumber, "pid": Int(getpid()), "title": win.title, "marks": marks])
    }

    func command(_ line: String) {
        let parts = line.split(separator: " ")
        switch parts.first {
        case "quit": NSApp.terminate(nil)
        case "ping": log("pong")
        case "same":
            if windows["decoy"] == nil { show("decoy") }
        case "front":
            guard parts.count == 2, let index = Int(parts[1]), markOrigins.indices.contains(index),
                  let win = windows["decoy"], let text = win.canary, let screen = NSScreen.main else { return }
            let visible = screen.visibleFrame
            // Cover the button while leaving part of the pinned marker beside this window.
            let right = visible.minX + 60 + CGFloat(markOrigins[index].0 + 13 + 22)
            win.setFrameTopLeftPoint(NSPoint(x: right - decoyWidth, y: visible.maxY - 71))
            win.makeKeyAndOrderFront(nil)
            win.makeFirstResponder(text)
            NSApp.activate(ignoringOtherApps: true)
            log("ordered")
        case "state":
            guard let win = windows["decoy"] else { return }
            log("state", ["window": win.windowNumber, "key": win.isKeyWindow,
                          "text_responder": win.firstResponder === win.canary,
                          "active": NSApp.isActive])
        case "move":
            guard let win = windows["target"] else { return }
            win.setFrameOrigin(NSPoint(x: win.frame.minX + 8, y: win.frame.minY))
            log("moved")
        case "repaint":
            guard let view = windows["target"]?.contentView as? Targets else { return }
            view.repaintCount += 1
            view.needsDisplay = true
            view.displayIfNeeded()
            log("repainted", ["swatch": view.repaintCount % 2 == 1 ? "yellow" : "blue"])
        case "type":
            guard parts.count == 2, let count = Int(parts[1]), (1...256).contains(count),
                  let win = windows["decoy"], let text = win.canary, win.isKeyWindow,
                  win.firstResponder === text, NSApp.isActive, !win.typing else {
                log("canary_refused")
                return
            }
            text.string = ""
            win.typing = true
            let units = Array(letters.utf16)
            DispatchQueue.global().async {
                for i in 0..<count {
                    var char = units[i % units.count]
                    for down in [true, false] {
                        let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)!
                        event.flags = []
                        event.setIntegerValueField(.eventSourceUserData, value: keyTag)
                        event.keyboardSetUnicodeString(stringLength: 1, unicodeString: &char)
                        event.postToPid(getpid())
                    }
                    usleep(24_000)
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                    win.typing = false
                    let actual = Array(text.string.utf16)
                    let exact = actual.count == count && actual.enumerated().allSatisfy { $0.element == units[$0.offset % units.count] }
                    log("typed", ["exact": exact, "count": actual.count, "expected": count])
                }
            }
        default: break
        }
    }
}

let app = ReceiverApplication.shared
app.setActivationPolicy(.regular)
let fixture = Fixture()
app.delegate = fixture
app.run()

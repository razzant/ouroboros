"""A non-key AppKit cursor above one target and below its occluders, on the main thread."""

from __future__ import annotations

MARK_WIDTH, MARK_HEIGHT = 104, 24


class Cursor:
    def __init__(self, quartz):
        import AppKit as kit

        self.quartz = quartz
        app = kit.NSApplication.sharedApplication()
        if not app.setActivationPolicy_(kit.NSApplicationActivationPolicyProhibited):
            raise RuntimeError("A nonactivating cursor is unavailable")

        class OuroborosCursorPanel(kit.NSPanel):
            def canBecomeKeyWindow(self):
                return False

            def canBecomeMainWindow(self):
                return False

        class OuroborosCursorView(kit.NSView):
            def isFlipped(self):
                return True

            def drawRect_(self, _rect):
                tip_x, tip_y, dx, dy = self.tip
                arrow = kit.NSBezierPath.bezierPath()
                for index, (x, y) in enumerate(((0, 0), (0, 16), (5, 12), (9, 18), (12, 16), (8, 10), (15, 10))):
                    point = tip_x + x * dx, tip_y + y * dy
                    if index:
                        arrow.lineToPoint_(point)
                    else:
                        arrow.moveToPoint_(point)
                arrow.closePath()
                crimson.setFill()
                arrow.fill()
                pill_x = 18 if dx == 1 else 0
                kit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    ((pill_x, 1), (86, 22)), 11, 11
                ).fill()
                title.drawInRect_withAttributes_(((pill_x + 10, 4), (70, 17)), ink)

        from Foundation import NSString

        # web/ui.css: --tone-crimson and --tone-crimson-ink in both themes.
        crimson = kit.NSColor.colorWithSRGBRed_green_blue_alpha_(211 / 255, 45 / 255, 67 / 255, 1.0)
        title = NSString.stringWithString_("Ouroboros")
        ink = {kit.NSForegroundColorAttributeName: kit.NSColor.whiteColor(),
               kit.NSFontAttributeName: kit.NSFont.systemFontOfSize_weight_(12, kit.NSFontWeightSemibold)}
        # PyObjC registers subclasses by name for the interpreter's lifetime.
        self._panel = OuroborosCursorPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (MARK_WIDTH, MARK_HEIGHT)),
            kit.NSWindowStyleMaskBorderless | kit.NSWindowStyleMaskNonactivatingPanel,
            kit.NSBackingStoreBuffered, False,
        )
        self._panel.setOpaque_(False)
        self._panel.setBackgroundColor_(kit.NSColor.clearColor())
        self._panel.setHasShadow_(False)
        self._panel.setHidesOnDeactivate_(False)
        self._panel.setIgnoresMouseEvents_(True)
        self._panel.setLevel_(kit.NSNormalWindowLevel)
        self._panel.setCollectionBehavior_(kit.NSWindowCollectionBehaviorTransient |
                                           kit.NSWindowCollectionBehaviorIgnoresCycle)
        self._panel.setTitle_("Ouroboros cursor")
        self._view = OuroborosCursorView.alloc().initWithFrame_(((0, 0), (MARK_WIDTH, MARK_HEIGHT)))
        self._panel.setContentView_(self._view)

    def show(self, window_id, bounds, point):
        bx, by, w, h = bounds
        x, y = point
        if w < MARK_WIDTH or h < MARK_HEIGHT:
            raise ValueError("The cursor label does not fit inside the window")
        dx = 1 if x + MARK_WIDTH <= bx + w else -1
        dy = 1 if y + MARK_HEIGHT <= by + h else -1
        left = x if dx == 1 else max(bx, x - MARK_WIDTH + 1)
        top = y if dy == 1 else max(by, y - MARK_HEIGHT + 1)
        left = min(left, bx + w - MARK_WIDTH)
        top = min(top, by + h - MARK_HEIGHT)
        self._view.tip = x - left, y - top, dx, dy
        main = self.quartz.CGDisplayBounds(self.quartz.CGMainDisplayID())
        self._panel.setFrameOrigin_((left, main.size.height - top - MARK_HEIGHT))
        self._view.setNeedsDisplay_(True)
        self._panel.orderWindow_relativeTo_(1, window_id)  # NSWindowAbove, relative to this exact window
        self._panel.displayIfNeeded()

    def pin(self, window_id):
        q = self.quartz
        rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
        ids = [row[q.kCGWindowNumber] for row in rows]
        marker = self._panel.windowNumber()
        if marker not in ids or window_id not in ids:
            return False
        # Re-establish adjacency if a window was inserted above the target.
        if ids.index(marker) + 1 != ids.index(window_id):
            self._panel.orderWindow_relativeTo_(1, window_id)
            rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
            ids = [row[q.kCGWindowNumber] for row in rows]
        return marker in ids and window_id in ids and ids.index(marker) + 1 == ids.index(window_id)

    def hide(self):
        self._panel.orderOut_(None)

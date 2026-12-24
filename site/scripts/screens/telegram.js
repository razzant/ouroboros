// The part of Telegram's own object that the Mini App talks to: the guide's phone is Telegram on an iPhone.
{
  const nothing = () => {};
  const button = { isVisible: false, show: nothing, hide: nothing, onClick: nothing, offClick: nothing };
  const edges = { top: 0, bottom: 0, left: 0, right: 0 };
  window.Telegram = {
    WebApp: {
      version: "9.1", platform: "ios", initData: "guide", colorScheme: "light", themeParams: {}, isExpanded: true, isFullscreen: true,
      viewportHeight: innerHeight, viewportStableHeight: innerHeight, safeAreaInset: edges, contentSafeAreaInset: { ...edges, top: 42 },
      BackButton: button, SettingsButton: button, HapticFeedback: { impactOccurred: nothing, selectionChanged: nothing, notificationOccurred: nothing },
      isVersionAtLeast: () => true,
      ...Object.fromEntries(["ready", "expand", "onEvent", "offEvent", "openLink", "shareMessage", "hideKeyboard", "setHeaderColor", "setBackgroundColor",
        "setBottomBarColor", "enableVerticalSwipes", "disableVerticalSwipes"].map((name) => [name, nothing])),
    },
  };
}

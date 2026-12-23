# One clean Linux host for scripts/probe_linux_host_abi.py (#4752): a temporary experiment, not a release image.
# The host brings its own current Mesa, libglvnd and display server; GTK and WebKit must come from the AppImage.
# Package versions are the archive's on the day of the build, and the probe records them.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
ARG EXTRA_PACKAGES=""
# GTK aborts without the MIME database, which every desktop has. Weston is not installed on X11-only hosts:
# it brings libwayland-server, which Mesa itself no longer needs and a real X11 desktop may lack.
RUN set -eu; \
    if command -v pacman; then \
        pacman -Syu --noconfirm --needed python git dbus strace binutils mesa mesa-utils libglvnd \
            xorg-server-xvfb openbox ttf-dejavu shared-mime-info $EXTRA_PACKAGES; \
    else \
        apt-get update; \
        apt-get -y --no-install-recommends dist-upgrade; \
        apt-get install -y --no-install-recommends ca-certificates python3 git dbus strace binutils \
            libegl1 libgl1 libgles2 libegl-mesa0 libglx-mesa0 libgl1-mesa-dri libgbm1 libdrm2 mesa-utils \
            xvfb openbox fonts-dejavu-core shared-mime-info $EXTRA_PACKAGES; \
    fi
# Some desktops have no libGLESv2, but the EGL tool's package depends on it: that row loses the file, not the package.
ARG WITHOUT_GLES=""
RUN set -eu; \
    if [ -n "$WITHOUT_GLES" ]; then rm -v /usr/lib/x86_64-linux-gnu/libGLESv2.so*; ldconfig; fi; \
    for tool in Xvfb openbox dbus-run-session eglinfo strace readelf git python3; do command -v "$tool"; done; \
    if ldconfig -p | grep -E 'libgtk-3|libwebkit2gtk|libjavascriptcoregtk'; then exit 1; fi; \
    install -d -m 1777 /tmp/.X11-unix; \
    useradd --create-home --uid 4752 probe
USER probe

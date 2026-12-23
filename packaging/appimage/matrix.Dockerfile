# Deliberately separate build and clean desktop roots. Neither is a release image.
ARG UBUNTU_IMAGE=ubuntu:22.04@sha256:0a9887931b0e38af2e3487ed39e29436b0535c4f3f52e57745baaf79d1898956
# A current host for the same AppImage (#4752): its Mesa is newer than the libraries the package ships.
ARG MODERN_IMAGE=ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
FROM ${UBUNTU_IMAGE} AS common
ARG DEBIAN_FRONTEND=noninteractive
# The ordinary Ubuntu archive, accepted only with this image's archive keyring.
# The dated snapshot answered 503 for every suite (run 39601252706), so apt
# inputs are the archive state at build time and are not reproducible; the
# build keeps the signed InRelease files and exact package/source versions.
# Upgrading the image first keeps every installed version fetchable as source.
RUN printf '%s\n' \
    'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu jammy main universe' \
    'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu jammy-updates main universe' \
    'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://security.ubuntu.com/ubuntu jammy-security main universe' \
    > /etc/apt/sources.list \
    && apt-get update && apt-get -y --no-install-recommends dist-upgrade \
    && apt-get install -y --no-install-recommends ca-certificates python3 git curl
FROM common AS builder
RUN sed -n 's/^deb /deb-src /p' /etc/apt/sources.list > /etc/apt/sources.list.d/native-sources.list \
    && apt-get update && apt-get -y --no-install-recommends dist-upgrade
# Jammy's libwebkit2gtk-4.1-dev does not depend on the WebKit2 typelib package.
RUN apt-get install -y --no-install-recommends build-essential pkg-config file \
    libgirepository1.0-dev libcairo2-dev libwebkit2gtk-4.1-dev gir1.2-webkit2-4.1 \
    libgtk-3-bin librsvg2-common glib-networking gsettings-desktop-schemas \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good bubblewrap xdg-dbus-proxy \
    adwaita-icon-theme hicolor-icon-theme shared-mime-info
RUN curl -fLsS https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-unknown-linux-gnu.tar.gz -o /tmp/uv.tar.gz \
    && echo 'f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9  /tmp/uv.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz -C /opt && ln -s /opt/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv
FROM common AS desktop
# libGL/libEGL/libGLESv2 (libglvnd), Mesa, gbm and drm are the declared host
# graphics ABI. The shipped libepoxy aborts when a non-GLX GLES2 context needs
# libGLESv2.so.2 and dlopen fails (run 39636484833 had no libgles2).
RUN apt-get install -y --no-install-recommends xvfb openbox wmctrl x11-utils x11-apps xdotool \
    dbus-x11 fonts-dejavu-core libgl1-mesa-dri libgl1 libegl1 libgles2 libgbm1 libdrm2 imagemagick \
    && for package in libwebkit2gtk-4.1-0 libgtk-3-0 gir1.2-webkit2-4.1 python3-gi; do \
         if dpkg-query -W "$package" 2>/dev/null; then exit 1; fi; \
       done
# No WebKit sandbox variable is set either way; qualification records WebKit's
# own choice and never runs as root or privileged.
RUN useradd -m -u 1000 qualifier
USER qualifier
FROM ${MODERN_IMAGE} AS modern-desktop
ARG DEBIAN_FRONTEND=noninteractive
# The newer release's own signed archive: a display server, the observer's tools
# and the host graphics ABI. GTK and WebKit must come from the AppImage, which
# needs the MIME database every desktop has. libwayland-server is not asked for:
# Mesa no longer needs it, so an X11 desktop may lack it.
RUN apt-get update && apt-get -y --no-install-recommends dist-upgrade \
    && apt-get install -y --no-install-recommends ca-certificates python3 git dbus xauth xvfb openbox \
    wmctrl x11-utils xdotool imagemagick fonts-dejavu-core shared-mime-info \
    libegl1 libgl1 libgles2 libegl-mesa0 libglx-mesa0 libgl1-mesa-dri libgbm1 libdrm2 \
    && for tool in xvfb-run xauth mcookie openbox dbus-run-session wmctrl xwininfo xprop xdotool import git; do \
         command -v "$tool" || { echo "missing: $tool"; exit 1; }; \
       done \
    && { command -v magick || command -v convert; } \
    && if ldconfig -p | grep -E 'libgtk-3|libwebkit|libjavascriptcoregtk|libgirepository'; then exit 1; fi \
    && install -d -m 1777 /tmp/.X11-unix
RUN useradd -m -u 1001 qualifier
USER qualifier
# The same host without the GLES front-end: a real desktop can lack it, and the
# shipped libepoxy then aborts any window (run 51216558304). Only the file goes,
# so that nothing else differs from the host above.
FROM modern-desktop AS without-gles
USER root
RUN rm -v /usr/lib/x86_64-linux-gnu/libGLESv2.so* && ldconfig \
    && if ldconfig -p | grep libGLESv2; then exit 1; fi
USER qualifier
# Two more hosts, only for scripts/probe_linux_host_abi.py. Weston brings the
# host's own libwayland-server, so no X11 host may have it.
FROM modern-desktop AS wayland-desktop
USER root
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends weston && command -v weston \
    && if ldconfig -p | grep -E 'libgtk-3|libwebkit|libjavascriptcoregtk|libgirepository'; then exit 1; fi
USER qualifier
# Arch's own glib2 brings libgirepository-2.0; the package uses its libgirepository-1.0.
FROM archlinux:base@sha256:ff915a70e9b20e35d4bd0b596df4d5955ad252c3df03b9fcc8f71890ea5ae334 AS arch-desktop
RUN pacman -Syu --noconfirm --needed python git dbus mesa libglvnd xorg-server-xvfb openbox \
    ttf-dejavu shared-mime-info \
    && for tool in Xvfb openbox dbus-run-session git python3; do \
         command -v "$tool" || { echo "missing: $tool"; exit 1; }; \
       done \
    && if ldconfig -p | grep -E 'libgtk-3|libwebkit|libjavascriptcoregtk'; then exit 1; fi \
    && install -d -m 1777 /tmp/.X11-unix && useradd --create-home --uid 1001 qualifier
# It closes a window as a person does. Without it the probe says so and still measures the rest.
RUN pacman -S --noconfirm wmctrl || echo 'wmctrl is not in the archive'
USER qualifier

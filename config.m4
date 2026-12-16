PHP_REQUIRE_CXX()

PHP_ADD_INCLUDE([$abs_srcdir/src])

dnl This self-contained build always ships the extension as a dynamic module.
ext_shared=yes

dnl Required decode dependencies: libjpeg-turbo (pkg-config name libjpeg) and
dnl libpng.  These are the JPEG/PNG core path; the GD adapter is compiled in but
dnl resolves its symbol at runtime, so it must never gate these libraries.

if ! command -v pkg-config >/dev/null 2>&1; then
  AC_MSG_ERROR([pkg-config is required to locate libjpeg-turbo and libpng])
fi

dnl --- libjpeg-turbo -------------------------------------------------------
if ! pkg-config --exists libjpeg 2>/dev/null; then
  AC_MSG_ERROR([libjpeg-turbo (pkg-config 'libjpeg') is required for JPEG decode])
fi
JPEG_INCDIR="$(pkg-config --variable=includedir libjpeg)"
JPEG_LIBDIR="$(pkg-config --variable=libdir libjpeg)"
PHP_ADD_INCLUDE([$JPEG_INCDIR])
PHP_ADD_LIBRARY_WITH_PATH([jpeg], [$JPEG_LIBDIR], [ORT_VISION_SHARED_LIBADD])

dnl --- libpng ---------------------------------------------------------------
if ! pkg-config --exists libpng 2>/dev/null; then
  AC_MSG_ERROR([libpng (pkg-config 'libpng') is required for PNG decode])
fi
PNG_INCDIR="$(pkg-config --variable=includedir libpng)"
PNG_LIBDIR="$(pkg-config --variable=libdir libpng)"
PHP_ADD_INCLUDE([$PNG_INCDIR])
PHP_ADD_LIBRARY_WITH_PATH([png16], [$PNG_LIBDIR], [ORT_VISION_SHARED_LIBADD])

dnl zlib is pulled in by libpng; link it explicitly for the standalone build.
PHP_ADD_LIBRARY([z], [1], [ORT_VISION_SHARED_LIBADD])

dnl Let the platform pick its default C++ runtime, like the core extension.
case $host_os in
  darwin*|freebsd*|openbsd*|netbsd*)
    PHP_ADD_LIBRARY([c++], [1], [ORT_VISION_SHARED_LIBADD])
    ;;
  *)
    PHP_ADD_LIBRARY([stdc++], [1], [ORT_VISION_SHARED_LIBADD])
    ;;
esac

dnl --- Core public ABI header (resolved at runtime, not linked) -------------
dnl The vision extension only consumes the versioned C ABI; it does not link
dnl against core or ORT.  The header is installed by core's `make install`;
dnl fall back to the sibling core checkout for the local spike when it has not
dnl been installed yet.
dnl The sibling core checkout may sit beside this extension (local spike) or
dnl inside the vision checkout (CI nested checkout); add both candidate include
dnl dirs.  A missing -I path is harmless to the compiler.
PHP_ADD_INCLUDE([$abs_srcdir/../ext-onnxruntime/include])
PHP_ADD_INCLUDE([$abs_srcdir/ext-onnxruntime/include])

dnl The GD adapter reads PHP bundled GD internals and needs the bundled gd.h
dnl development header.  When that header is absent the file compiles a stub
dnl that reports unavailable; the JPEG/PNG self-decode path must not depend on
dnl GD headers.  The adapter still resolves its accessor symbol lazily at runtime.
PHP_GD_HEADER="$(php-config --include-dir)/ext/gd/libgd/gd.h"
if test -f "$PHP_GD_HEADER"; then
  AC_DEFINE([HAVE_PHP_GD_HEADER], [1], [PHP bundled GD development header present])
fi

dnl dl is required for dlsym on Linux; macOS provides it in the system runtime.
case $host_os in
  linux*)
    PHP_ADD_LIBRARY([dl], [1], [ORT_VISION_SHARED_LIBADD])
    ;;
esac

dnl Export the accumulated shared-module library line so it reaches the link.
PHP_SUBST([ORT_VISION_SHARED_LIBADD])

PHP_NEW_EXTENSION([ort_vision],
  [src/vision.cpp src/image_buffer.cpp src/decoder.cpp src/jpeg_decoder.cpp src/png_decoder.cpp src/exif_orientation.cpp src/gd_adapter.cpp src/core_bridge.cpp src/preprocess.cpp src/detection.cpp],
  [$ext_shared],,
  [-std=c++17 -DZEND_ENABLE_STATIC_TSRMLS_CACHE=1])

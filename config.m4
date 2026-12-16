PHP_REQUIRE_CXX()

PHP_ADD_INCLUDE([$abs_srcdir/src])

dnl This self-contained build always ships the extension as a dynamic module.
ext_shared=yes

dnl Required decode dependencies: libjpeg-turbo (pkg-config name libjpeg) and
dnl libpng.  These are the JPEG/PNG core path; GD is an optional adapter and
dnl must never be a precondition for them.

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
PHP_ADD_INCLUDE([$abs_srcdir/../ext-onnxruntime/include])

dnl --- Optional GD adapter (not on the JPEG/PNG path) ----------------------
dnl The real GD pixel read is wired behind HAVE_ORT_VISION_GD.  The stubbed
dnl adapter reports unavailable otherwise; JPEG/PNG decode does not call it.
dnl Use plain AC_ARG_WITH (not PHP_ARG_WITH): phpize's PHP_ALWAYS_SHARED would
dnl otherwise force the optional feature to "yes" and ignore the default off.
AC_ARG_WITH([ort-vision-gd],
  [AS_HELP_STRING([--with-ort-vision-gd], [enable the optional GD input adapter])],
  [],
  [with_ort_vision_gd=no])

AS_IF([test "$with_ort_vision_gd" != "no"], [
  AC_DEFINE([HAVE_ORT_VISION_GD], [1], [Build the optional GD adapter])
])

dnl dl is required for dlsym on Linux; macOS provides it in the system runtime.
case $host_os in
  linux*)
    PHP_ADD_LIBRARY([dl], [1], [ORT_VISION_SHARED_LIBADD])
    ;;
esac

PHP_NEW_EXTENSION([ort_vision],
  [src/vision.cpp src/image_buffer.cpp src/decoder.cpp src/jpeg_decoder.cpp src/png_decoder.cpp src/exif_orientation.cpp src/gd_adapter.cpp src/core_bridge.cpp src/preprocess.cpp src/detection.cpp],
  [$ext_shared],,
  [-std=c++17 -DZEND_ENABLE_STATIC_TSRMLS_CACHE=1])

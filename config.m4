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

dnl --- WebP (optional, libwebp) ----------------------------------------------
dnl Three states, mirroring core's --with-onnxruntime:
dnl   omit      -> codec compiled out, a stub reports unavailable; no HAVE_WEBP.
dnl   bare      -> pkg-config locates the system libwebp.
dnl   =DIR      -> explicit SDK root carrying webp/decode.h and libwebp.
dnl JPEG/PNG stay required; WebP must never gate the self-decode path.
PHP_ARG_WITH([webp],
  [whether to build with WebP decode support],
  [AS_HELP_STRING([--with-webp[=DIR]],
    [WebP decode: DIR = SDK with headers/libs; bare option = search the system package; omit entirely = build without WebP])],
  [no], [no])

PHP_WEBP_INCDIR=""
PHP_WEBP_LIBDIR=""
if test "$PHP_WEBP" != "no"; then
  case "$PHP_WEBP" in
    yes)
      if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libwebp 2>/dev/null; then
        PHP_WEBP_INCDIR="$(pkg-config --variable=includedir libwebp)"
        PHP_WEBP_LIBDIR="$(pkg-config --variable=libdir libwebp)"
      fi
      ;;
    *)
      PHP_WEBP_ROOT="$PHP_WEBP"
      if test ! -d "$PHP_WEBP_ROOT"; then
        AC_MSG_ERROR([WebP SDK directory does not exist: $PHP_WEBP_ROOT])
      fi
      for ortv_cand in "$PHP_WEBP_ROOT/include" "$PHP_WEBP_ROOT"; do
        if test -f "$ortv_cand/webp/decode.h"; then
          PHP_WEBP_INCDIR="$ortv_cand"
          break
        fi
      done
      for ortv_cand_lib in "$PHP_WEBP_ROOT/lib" "$PHP_WEBP_ROOT"; do
        if ls "$ortv_cand_lib"/libwebp.* >/dev/null 2>&1; then
          PHP_WEBP_LIBDIR="$ortv_cand_lib"
          break
        fi
      done
      ;;
  esac
  if test -z "$PHP_WEBP_INCDIR" || test -z "$PHP_WEBP_LIBDIR"; then
    AC_MSG_ERROR([WebP development files (webp/decode.h, libwebp) not found; pass --with-webp=DIR, a bare --with-webp for pkg-config, or omit --with-webp to build without WebP])
  fi
  PHP_ADD_INCLUDE([$PHP_WEBP_INCDIR])
  PHP_ADD_LIBRARY_WITH_PATH([webp], [$PHP_WEBP_LIBDIR], [ORT_VISION_SHARED_LIBADD])
  AC_DEFINE([HAVE_WEBP], [1], [Build with WebP decode support])
fi

dnl --- GIF (optional, giflib) -------------------------------------------------
dnl Three states, same model as WebP.  giflib historically ships no pkg-config
dnl file, so the bare state probes common prefixes directly; pkg-config `giflib`
dnl is used only when a distro provides it.  omit -> stub, no HAVE_GIF.
PHP_ARG_WITH([gif],
  [whether to build with GIF decode support],
  [AS_HELP_STRING([--with-gif[=DIR]],
    [GIF decode: DIR = SDK with headers/libs; bare option = search the system giflib; omit entirely = build without GIF])],
  [no], [no])

PHP_GIF_INCDIR=""
PHP_GIF_LIBDIR=""
if test "$PHP_GIF" != "no"; then
  case "$PHP_GIF" in
    yes)
      if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists giflib 2>/dev/null; then
        PHP_GIF_INCDIR="$(pkg-config --variable=includedir giflib)"
        PHP_GIF_LIBDIR="$(pkg-config --variable=libdir giflib)"
      fi
      if test -z "$PHP_GIF_INCDIR"; then
        for ortv_cand in /usr/include /usr/local/include /opt/homebrew/include /opt/homebrew/opt/giflib/include; do
          if test -f "$ortv_cand/gif_lib.h"; then
            PHP_GIF_INCDIR="$ortv_cand"
            break
          fi
        done
      fi
      if test -z "$PHP_GIF_LIBDIR"; then
        for ortv_cand_lib in "/usr/lib/$host_cpu-linux-gnu" /usr/lib64 /usr/local/lib /opt/homebrew/lib /opt/homebrew/opt/giflib/lib; do
          if ls "$ortv_cand_lib"/libgif.* >/dev/null 2>&1; then
            PHP_GIF_LIBDIR="$ortv_cand_lib"
            break
          fi
        done
      fi
      ;;
    *)
      PHP_GIF_ROOT="$PHP_GIF"
      if test ! -d "$PHP_GIF_ROOT"; then
        AC_MSG_ERROR([GIF SDK directory does not exist: $PHP_GIF_ROOT])
      fi
      for ortv_cand in "$PHP_GIF_ROOT/include" "$PHP_GIF_ROOT"; do
        if test -f "$ortv_cand/gif_lib.h"; then
          PHP_GIF_INCDIR="$ortv_cand"
          break
        fi
      done
      for ortv_cand_lib in "$PHP_GIF_ROOT/lib" "$PHP_GIF_ROOT"; do
        if ls "$ortv_cand_lib"/libgif.* >/dev/null 2>&1; then
          PHP_GIF_LIBDIR="$ortv_cand_lib"
          break
        fi
      done
      ;;
  esac
  if test -z "$PHP_GIF_INCDIR" || test -z "$PHP_GIF_LIBDIR"; then
    AC_MSG_ERROR([giflib development files (gif_lib.h, libgif) not found; pass --with-gif=DIR, a bare --with-gif for system lookup, or omit --with-gif to build without GIF])
  fi
  PHP_ADD_INCLUDE([$PHP_GIF_INCDIR])
  PHP_ADD_LIBRARY_WITH_PATH([gif], [$PHP_GIF_LIBDIR], [ORT_VISION_SHARED_LIBADD])
  AC_DEFINE([HAVE_GIF], [1], [Build with GIF decode support])
fi

dnl --- AVIF (optional, libavif) ------------------------------------------------
dnl Three states, same model as WebP.  bare -> pkg-config locates libavif (and its
dnl AV1 decoder); =DIR -> explicit SDK root carrying avif/avif.h and libavif.
dnl omit -> codec compiled out, a stub reports unavailable; no HAVE_AVIF.
PHP_ARG_WITH([avif],
  [whether to build with AVIF decode support],
  [AS_HELP_STRING([--with-avif[=DIR]],
    [AVIF decode: DIR = SDK with headers/libs; bare option = search the system package; omit entirely = build without AVIF])],
  [no], [no])

PHP_AVIF_INCDIR=""
PHP_AVIF_LIBDIR=""
if test "$PHP_AVIF" != "no"; then
  case "$PHP_AVIF" in
    yes)
      if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libavif 2>/dev/null; then
        PHP_AVIF_INCDIR="$(pkg-config --variable=includedir libavif)"
        PHP_AVIF_LIBDIR="$(pkg-config --variable=libdir libavif)"
      fi
      ;;
    *)
      PHP_AVIF_ROOT="$PHP_AVIF"
      if test ! -d "$PHP_AVIF_ROOT"; then
        AC_MSG_ERROR([AVIF SDK directory does not exist: $PHP_AVIF_ROOT])
      fi
      for ortv_cand in "$PHP_AVIF_ROOT/include" "$PHP_AVIF_ROOT"; do
        if test -f "$ortv_cand/avif/avif.h"; then
          PHP_AVIF_INCDIR="$ortv_cand"
          break
        fi
      done
      for ortv_cand_lib in "$PHP_AVIF_ROOT/lib" "$PHP_AVIF_ROOT"; do
        if ls "$ortv_cand_lib"/libavif.* >/dev/null 2>&1; then
          PHP_AVIF_LIBDIR="$ortv_cand_lib"
          break
        fi
      done
      ;;
  esac
  if test -z "$PHP_AVIF_INCDIR" || test -z "$PHP_AVIF_LIBDIR"; then
    AC_MSG_ERROR([libavif development files (avif/avif.h, libavif) not found; pass --with-avif=DIR, a bare --with-avif for pkg-config, or omit --with-avif to build without AVIF])
  fi
  PHP_ADD_INCLUDE([$PHP_AVIF_INCDIR])
  PHP_ADD_LIBRARY_WITH_PATH([avif], [$PHP_AVIF_LIBDIR], [ORT_VISION_SHARED_LIBADD])
  AC_DEFINE([HAVE_AVIF], [1], [Build with AVIF decode support])
fi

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
dnl against core or ORT.  Locate the ABI header in the sibling/nested core
dnl checkout or in an already-installed core include dir; a missing header
dnl means the core sources/headers are not available for this build.
ORT_VISION_CORE_HEADER=""
for ortv_core_cand in \
  "$abs_srcdir/../ext-onnxruntime/include" \
  "$abs_srcdir/ext-onnxruntime/include" \
  "$($PHP_CONFIG --include-dir)/include" \
  "$($PHP_CONFIG --include-dir)"; do
  if test -f "$ortv_core_cand/php_ort_core_api.h"; then
    ORT_VISION_CORE_HEADER="$ortv_core_cand/php_ort_core_api.h"
    PHP_ADD_INCLUDE([$ortv_core_cand])
    break
  fi
done
if test -z "$ORT_VISION_CORE_HEADER"; then
  AC_MSG_ERROR([core ABI header php_ort_core_api.h not found; place the sibling ext-onnxruntime checkout beside this extension, or install the onnxruntime core extension first])
fi

dnl Probe whether the core extension is already loaded in the target PHP.
dnl Informational only: the module resolves the core ABI lazily at runtime,
dnl so a build-only checkout without the loaded core is not rejected here.
AC_MSG_CHECKING([whether the onnxruntime core extension is loaded])
if "$PHP_EXECUTABLE" -r 'exit(extension_loaded("onnxruntime") ? 0 : 1);' 2>/dev/null; then
  AC_MSG_RESULT([yes])
else
  AC_MSG_RESULT([no; the core ABI is resolved lazily at first use; load onnxruntime before calling vision runners])
fi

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
  [src/vision.cpp src/image_buffer.cpp src/decoder.cpp src/jpeg_decoder.cpp src/png_decoder.cpp src/webp_decoder.cpp src/gif_decoder.cpp src/avif_decoder.cpp src/exif_orientation.cpp src/gd_adapter.cpp src/imagick_adapter.cpp src/recognition.cpp src/db_detection.cpp src/warp.cpp src/classify.cpp src/core_bridge.cpp src/preprocess.cpp src/detection.cpp src/document.cpp src/blazeface.cpp src/movenet.cpp src/segmentation.cpp src/embedding.cpp src/face_align.cpp],
  [$ext_shared],,
  [-std=c++17 -DZEND_ENABLE_STATIC_TSRMLS_CACHE=1])

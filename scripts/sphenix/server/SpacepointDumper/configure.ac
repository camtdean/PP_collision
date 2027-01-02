AC_INIT(spacepointdumper,[1.00])
AC_CONFIG_SRCDIR([configure.ac])

AM_INIT_AUTOMAKE
AC_PROG_CXX(CC g++)

LT_INIT([disable-static])

if test "x$GXX" = xyes; then
   CXXFLAGS="$CXXFLAGS -Wall"
fi

# the poly seeder's TPC-only vertices: in the releases that have them
if test -e "$OFFLINE_MAIN/lib/libtpctrackreco_io.so"; then
   TPCTRACKRECO_IO=-ltpctrackreco_io
fi
AC_SUBST([TPCTRACKRECO_IO])

AC_CONFIG_FILES([Makefile])
AC_OUTPUT

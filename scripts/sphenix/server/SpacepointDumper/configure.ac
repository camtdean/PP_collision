AC_INIT(spacepointdumper,[1.00])
AC_CONFIG_SRCDIR([configure.ac])

AM_INIT_AUTOMAKE
AC_PROG_CXX(CC g++)

LT_INIT([disable-static])

if test "x$GXX" = xyes; then
   CXXFLAGS="$CXXFLAGS -Wall"
fi

AC_CONFIG_FILES([Makefile])
AC_OUTPUT

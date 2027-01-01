"""Tests for NF01BA, the MD03AD callback for the nonlinear part of a Wiener system."""

import ctypes

import numpy as np

from ctrlsys import _slicot


def test_workspace_query_sets_every_size_md03ad_reads():
    nsmp, n, nn = 200, 7, 2
    unset = 123456789
    ipar = np.array([nsmp, 1, nn, unset, unset, unset, unset], dtype=np.int32)
    iflag, nfevl, ldj, info = (ctypes.c_int32(v) for v in (3, 0, 0, 0))
    work = np.zeros(1)

    nf01ba = ctypes.CDLL(_slicot.__file__).nf01ba
    nf01ba.restype = None
    i32, ref = ctypes.c_int32, ctypes.byref
    w = work.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    nf01ba(
        ref(iflag), i32(nsmp), i32(n),
        ipar.ctypes.data_as(ctypes.POINTER(i32)), i32(ipar.size),
        w, i32(nsmp), w, i32(nsmp), w, ref(nfevl), w, w, ref(ldj), w,
        w, i32(1), ref(info),
    )

    assert info.value == 0
    assert ldj.value == nsmp
    np.testing.assert_array_equal(ipar[:5], [nsmp * n, 2 * nn, 0, nsmp, nsmp])

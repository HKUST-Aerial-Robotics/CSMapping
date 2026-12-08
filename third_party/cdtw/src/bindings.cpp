// This binding was written for CSMapping. See ../COPYING for the CDTW license.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>

#include "IntegralFrechet/IntegralFrechet.h"

PYBIND11_MODULE(cdtw_python, module) {
    module.doc() = "CDTW curve matching used by CSMapping";
    module.def(
        "length_matching", &length_matching,
        pybind11::arg("points1"), pybind11::arg("points2"), pybind11::arg("resolution"),
        "Return the matching cost and length intervals on the second curve."
    );
}

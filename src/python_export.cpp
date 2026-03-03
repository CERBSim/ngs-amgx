#include <comp.hpp>
#include <python_comp.hpp>
#include "amgx_preconditioner.hpp"

PYBIND11_MODULE(ngs_amgx, m) {
  cout << "Loading ngs_amgx" << endl;
  namespace py = pybind11;
  py::class_<ngs_amgx::AMGXPreconditioner, std::shared_ptr<ngs_amgx::AMGXPreconditioner>, ngcomp::Preconditioner>(m, "AMGXPreconditioner")
    .def(py::init<std::shared_ptr<ngcomp::BilinearForm>, const ngstd::Flags &>(),
         py::arg("bilinearform"), py::arg("flags"));
}

#include <comp.hpp>
#include <python_comp.hpp>
#include "amgx_preconditioner.hpp"

PYBIND11_MODULE(ngs_amgx, m) {
  cout << "Loading ngs_amgx" << endl;
  namespace py = pybind11;
  py::class_<ngs_amgx::AMGXPreconditioner, std::shared_ptr<ngs_amgx::AMGXPreconditioner>, ngcomp::Preconditioner>(m, "AMGXPreconditioner")
    .def(py::init<std::shared_ptr<ngcomp::BilinearForm>, const ngstd::Flags &>(),
         py::arg("bilinearform"), py::arg("flags"));

  py::class_<ngs_amgx::AMGXMatrix, std::shared_ptr<ngs_amgx::AMGXMatrix>, ngla::BaseMatrix>
    (m, "AMGXMatrix",
     "AMGX applied to an already-assembled SparseMatrix.  A plain BaseMatrix, ")
    .def(py::init<std::shared_ptr<ngla::BaseMatrix>,
                  std::shared_ptr<ngcore::BitArray>,
                  const ngstd::Flags &>(),
         py::arg("matrix"), py::arg("freedofs") = nullptr,
         py::arg("flags") = ngstd::Flags())
    .def("Update", &ngs_amgx::AMGXMatrix::Update,
         "Re-upload the matrix values after a re-assembly.");
}

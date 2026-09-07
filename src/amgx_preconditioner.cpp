#include "amgx_preconditioner.hpp"
#include <devicevector.hpp>
#include <cuda_runtime.h>

extern "C" void amgx_device_gather (const double * x, const int * idx, double * out, int n);
extern "C" void amgx_device_scatter (const double * in, const int * idx, double * y, int n);

#include <amgx_c.h>
#include <cuda_runtime_api.h>
#include <atomic>
#include <mutex>
#include <iostream>
#include <vector>
#include <fstream>
#include <typeinfo>
#include <limits>
#include <type_traits>


namespace ngs_amgx
{
  namespace
  {
    std::mutex amgx_mutex;
    std::atomic<int> amgx_refcount{0};

    // Shared across all AMGX instances so that AMGX uses a single device
    // memory pool.  Destroyed together with AMGX_finalize() when the last
    // instance goes away.
    AMGX_config_handle    shared_rsrc_cfg = nullptr;
    AMGX_resources_handle shared_rsrc     = nullptr;

    const char * default_config =
      "config_version=2, solver(main)=AMG, main:algorithm=AGGREGATION, "
      "main:selector=SIZE_2, main:coarse_solver=DENSE_LU_SOLVER, "
      "main:max_iters=1, main:tolerance=0";

    void PrintCallback(const char *msg, int length)
    {
      if (!msg || length <= 0) return;
      std::cout.write(msg, length);
      std::cout.flush();
    }

    void CheckAMGX(AMGX_RC rc, const char *what)
    {
      if (rc == AMGX_RC_OK) return;
      char msg[4096];
      AMGX_get_error_string(rc, msg, 4096);
      throw ngstd::Exception(std::string("AMGX error in ") + what + ": " + msg);
    }

    AMGX_Mode ParseMode(const std::string &mode)
    {
      if (mode == "hDDI") return AMGX_mode_hDDI;
      if (mode == "hDFI") return AMGX_mode_hDFI;
      if (mode == "hFFI") return AMGX_mode_hFFI;
      if (mode == "dDDI") return AMGX_mode_dDDI;
      if (mode == "dDFI") return AMGX_mode_dDFI;
      if (mode == "dFFI") return AMGX_mode_dFFI;
      if (mode == "hZZI") return AMGX_mode_hZZI;
      if (mode == "hZCI") return AMGX_mode_hZCI;
      if (mode == "hCCI") return AMGX_mode_hCCI;
      if (mode == "dZZI") return AMGX_mode_dZZI;
      if (mode == "dZCI") return AMGX_mode_dZCI;
      if (mode == "dCCI") return AMGX_mode_dCCI;

      throw ngstd::Exception("AMGX mode string not recognized: " + mode);
    }

    bool FileExists(const std::string &path)
    {
      std::ifstream f(path);
      return f.good();
    }

  } // namespace

  // ---------------------------------------------------------------- engine

  AMGXEngine :: ~AMGXEngine ()
  {
    FreeDeviceBuffers();
    std::lock_guard<std::mutex> lock(amgx_mutex);
    FreeResources();
    if (initialized)
    {
      int remaining = --amgx_refcount;
      if (remaining == 0)
      {
        if (shared_rsrc) { AMGX_resources_destroy(shared_rsrc); shared_rsrc = nullptr; }
        if (shared_rsrc_cfg) { AMGX_config_destroy(shared_rsrc_cfg); shared_rsrc_cfg = nullptr; }
        AMGX_finalize();
      }
    }
  }

  void AMGXEngine :: Configure (const ngstd::Flags & flags)
  {
    config_string = flags.GetStringFlag("config", default_config);
    amgx_mode = ParseMode(flags.GetStringFlag("mode", "dDDI"));
  }

  void AMGXEngine :: EnsureInitialized () const
  {
    if (initialized) return;

    std::lock_guard<std::mutex> lock(amgx_mutex);
    if (!initialized)
    {
      if (amgx_refcount++ == 0)
      {
        CheckAMGX(AMGX_initialize(), "AMGX_initialize");
        CheckAMGX(AMGX_register_print_callback(&PrintCallback), "AMGX_register_print_callback");
        int major = 0, minor = 0;
        char *ver = nullptr, *date = nullptr, *time = nullptr;
        AMGX_get_api_version(&major, &minor);
        AMGX_get_build_info_strings(&ver, &date, &time);

        // One shared resource handle (and its backing config) for all instances
        // so that AMGX keeps a single device memory pool.
        CheckAMGX(AMGX_config_create(&shared_rsrc_cfg, ""), "AMGX_config_create(shared)");
        // AMGX_resources_create_simple hardcodes device 0; use the device that
        // is current in this process instead, so AMGX runs on the same GPU as
        // NGSolve's CUDA parts (e.g. selected via NGS_CUDA_DEVICE_INDEX).
        int device = 0;
        cudaError_t cerr = cudaGetDevice(&device);
        if (cerr != cudaSuccess)
          throw ngstd::Exception(std::string("AMGXPreconditioner: cudaGetDevice failed: ")
                                 + cudaGetErrorString(cerr));
        const int devices[1] = { device };
        CheckAMGX(AMGX_resources_create(&shared_rsrc, shared_rsrc_cfg, nullptr, 1, devices),
                  "AMGX_resources_create(shared)");
      }
      initialized = true;
    }
  }

  void AMGXEngine :: FreeResources ()
  {
    FreeDeviceBuffers();
    if (solver) { AMGX_solver_destroy(solver); solver = nullptr; }
    if (amgx_x) { AMGX_vector_destroy(amgx_x); amgx_x = nullptr; }
    if (amgx_b) { AMGX_vector_destroy(amgx_b); amgx_b = nullptr; }
    if (A)      { AMGX_matrix_destroy(A); A = nullptr; }
    // Note: resources (shared_rsrc) are shared - destroyed only at AMGX_finalize time.
    if (cfg)    { AMGX_config_destroy(cfg); cfg = nullptr; }
    setup_done = false;
  }

  void AMGXEngine :: EnsureSetup () const
  {
    if (setup_done) return;
    if (!solver || !A)
      throw ngstd::Exception("AMGXEngine: AMGX solver/matrix not initialized. Call SetMatrix first.");
    CheckAMGX(AMGX_solver_setup(solver, A), "AMGX_solver_setup");
    setup_done = true;
  }

  void AMGXEngine :: SetMatrix (const ngla::BaseMatrix * mat,
                                std::shared_ptr<ngcore::BitArray> freedofs)
  {
    EnsureInitialized();
    if (!mat) throw ngstd::Exception("AMGXEngine: matrix not set");
    auto sp = dynamic_cast<const ngla::SparseMatrix<double>*>(mat);
    if (!sp)
      throw ngstd::Exception("AMGXEngine requires a SparseMatrix<double>");

    free_dofs = freedofs;
    int n = sp->Height();

    std::vector<int> dof2free;
    dof2free.assign(n, -1);
    free_dof_indices.SetAllocSize(n);
    free_dof_indices.SetSize(0);
    for (int i = 0; i < n; ++i)
    {
      if (!free_dofs || free_dofs->Test(i))
      {
        dof2free[i] = static_cast<int>(free_dof_indices.Size());
        free_dof_indices.Append(i);
      }
    }

    std::vector<int> row_ptrs_buf;
    std::vector<int> col_inds_buf;
    std::vector<double> values_buf;

    int n_free = static_cast<int>(free_dof_indices.Size());
    row_ptrs_buf.assign(n_free + 1, 0);
    col_inds_buf.clear();
    values_buf.clear();

    int r = 0;
    for (int gi : free_dof_indices)
    {
      auto cols = sp->GetRowIndices(gi);
      auto vals = sp->GetRowValues(gi);
      if (cols.Size() != vals.Size())
        throw ngstd::Exception("AMGXEngine: row size mismatch");
      for (int j = 0; j < cols.Size(); ++j)
      {
        int gc = cols[j];
        if (gc < 0 || gc >= n) continue;
        int lc = dof2free[gc];
        if (lc >= 0)
        {
          col_inds_buf.push_back(lc);
          values_buf.push_back(vals[j]);
        }
      }
      row_ptrs_buf[++r] = static_cast<int>(col_inds_buf.size());
    }

    int nnz = static_cast<int>(col_inds_buf.size());

    const_cast<AMGXEngine*>(this)->FreeDeviceBuffers();
    if (n_free > 0)
      {
        auto self = const_cast<AMGXEngine*>(this);
        cudaMalloc (&self->d_free_idx, sizeof(int) * n_free);
        cudaMalloc (&self->d_rhs, sizeof(double) * n_free);
        cudaMalloc (&self->d_sol, sizeof(double) * n_free);
        cudaMemcpy (self->d_free_idx, free_dof_indices.Data(), sizeof(int) * n_free, cudaMemcpyHostToDevice);
        self->d_n = n_free;
        self->d_nfull = n;
      }

    bool size_changed = (n_free != last_n) || (nnz != last_nnz);
    if (size_changed)
    {
      FreeResources();
      last_n = n_free;
      last_nnz = nnz;
    }

    if (FileExists(config_string))
    {
      if (!cfg)
        CheckAMGX(AMGX_config_create_from_file(&cfg, config_string.c_str()), "AMGX_config_create_from_file");
    }
    else
    {
      if (!cfg)
        CheckAMGX(AMGX_config_create(&cfg, config_string.c_str()), "AMGX_config_create");
    }
    if (!A)
      CheckAMGX(AMGX_matrix_create(&A, shared_rsrc, amgx_mode), "AMGX_matrix_create");
    if (!amgx_x)
      CheckAMGX(AMGX_vector_create(&amgx_x, shared_rsrc, amgx_mode), "AMGX_vector_create(x)");
    if (!amgx_b)
      CheckAMGX(AMGX_vector_create(&amgx_b, shared_rsrc, amgx_mode), "AMGX_vector_create(b)");
    if (!solver)
      CheckAMGX(AMGX_solver_create(&solver, shared_rsrc, amgx_mode, cfg), "AMGX_solver_create");

    CheckAMGX(AMGX_matrix_upload_all(A, n_free, nnz, 1, 1,
                                    row_ptrs_buf.data(),
                                    col_inds_buf.data(),
                                    values_buf.data(),
                                    nullptr),
              "AMGX_matrix_upload_all");

    setup_done = false;
  }

  void AMGXEngine :: FreeDeviceBuffers ()
  {
    if (d_free_idx) cudaFree(d_free_idx);
    if (d_rhs) cudaFree(d_rhs);
    if (d_sol) cudaFree(d_sol);
    d_free_idx = nullptr; d_rhs = d_sol = nullptr; d_n = d_nfull = 0;
  }

  void AMGXEngine :: Apply (const ngla::BaseVector & x, ngla::BaseVector & y) const
  {
    EnsureInitialized();
    EnsureSetup();

    auto dx = dynamic_cast<const ngla::DeviceVector<double>*> (&x);
    auto dy = dynamic_cast<ngla::DeviceVector<double>*> (&y);
    if (dx && dy && d_n > 0 && int(x.Size()) == d_nfull && int(y.Size()) == d_nfull)
      {
        const double * px = reinterpret_cast<const double*> (dx->DevBufferRO()->DevicePtr()) + dx->DevOffset();
        double * py = reinterpret_cast<double*> (dy->DevBufferRW()->DevicePtr()) + dy->DevOffset();
        amgx_device_gather (px, d_free_idx, d_rhs, d_n);
        cudaMemsetAsync (d_sol, 0, sizeof(double) * d_n, 0);
        CheckAMGX(AMGX_vector_upload(amgx_b, d_n, 1, d_rhs), "AMGX_vector_upload(b, device)");
        CheckAMGX(AMGX_vector_upload(amgx_x, d_n, 1, d_sol), "AMGX_vector_upload(x, device)");
        CheckAMGX(AMGX_solver_solve(solver, amgx_b, amgx_x), "AMGX_solver_solve");
        CheckAMGX(AMGX_vector_download(amgx_x, d_sol), "AMGX_vector_download(device)");
        cudaMemsetAsync (py, 0, sizeof(double) * d_nfull, 0);
        amgx_device_scatter (d_sol, d_free_idx, py, d_n);
        return;
      }

    auto fx = x.FV<double>();
    auto fy = y.FV<double>();
    fy = 0.0;

    int n_free = static_cast<int>(free_dof_indices.Size());
    if (n_free == 0) return;

    auto & rhs = const_cast<std::vector<double>&>(rhs_buf);
    auto & sol = const_cast<std::vector<double>&>(sol_buf);
    rhs.resize(n_free);
    sol.assign(n_free, 0.0);

    for (int i = 0; i < n_free; ++i)
      rhs[i] = fx[free_dof_indices[i]];

    CheckAMGX(AMGX_vector_upload(amgx_b, n_free, 1, rhs.data()), "AMGX_vector_upload(b)");
    CheckAMGX(AMGX_vector_upload(amgx_x, n_free, 1, sol.data()), "AMGX_vector_upload(x)");
    CheckAMGX(AMGX_solver_solve(solver, amgx_b, amgx_x), "AMGX_solver_solve");
    CheckAMGX(AMGX_vector_download(amgx_x, sol.data()), "AMGX_vector_download");

    for (int i = 0; i < n_free; ++i)
      fy[free_dof_indices[i]] = sol[i];
  }

  // ------------------------------------------------------- form-based wrapper

  AMGXPreconditioner :: AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                                            const ngstd::Flags & flags)
    : ngcomp::Preconditioner(bfa, flags)
  {
    engine.Configure(flags);
    free_dofs = bfa->GetFESpace()->GetFreeDofs(bfa->UsesEliminateInternal());
  }

  AMGXPreconditioner :: AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                                            const ngstd::Flags & flags,
                                            const std::string & name)
    : ngcomp::Preconditioner(bfa, flags, name)
  {
    engine.Configure(flags);
    free_dofs = bfa->GetFESpace()->GetFreeDofs(bfa->UsesEliminateInternal());
  }

  void AMGXPreconditioner :: Update ()
  {
  }

  void AMGXPreconditioner :: FinalizeLevel(const ngla::BaseMatrix* mat)
  {
    this->mat = mat;
    engine.SetMatrix(mat, free_dofs);
  }

  // ----------------------------------------------------- matrix-based wrapper

  AMGXMatrix :: AMGXMatrix (std::shared_ptr<ngla::BaseMatrix> amat,
                            std::shared_ptr<ngcore::BitArray> freedofs,
                            const ngstd::Flags & flags)
    : mat(amat), free_dofs(freedofs)
  {
    if (!mat) throw ngstd::Exception("AMGXMatrix: matrix is null");
    engine.Configure(flags);
    engine.SetMatrix(mat.get(), free_dofs);
  }

  static ngcomp::RegisterPreconditioner<AMGXPreconditioner> reg_amgx("amgx");

} // namespace ngs_amgx

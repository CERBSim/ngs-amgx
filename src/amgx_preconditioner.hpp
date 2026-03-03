#pragma once

#include <basematrix.hpp>
#include <comp.hpp>
#include <amgx_c.h>
#include <memory>
#include <string>
#include <vector>


namespace ngs_amgx
{

  class AMGXPreconditioner : public ngcomp::Preconditioner
  {
  public:
    AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                        const ngstd::Flags & flags);

    AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                        const ngstd::Flags & flags,
                        const std::string & name);

    ~AMGXPreconditioner () override;

    void Update () override;
    void FinalizeLevel(const ngla::BaseMatrix* mat = nullptr) override;

    void Mult (const ngla::BaseVector & x, ngla::BaseVector & y) const override;

    const ngla::BaseMatrix & GetMatrix () const override { return *this; }
    const ngla::BaseMatrix & GetAMatrix () const override { 
        if(!mat) throw ngcore::Exception("Matrix not yet set");
        return *mat;
    }
    int VHeight() const override { return mat ? mat->Height() : 0; }
    int VWidth() const override { return mat ? mat->Width() : 0; }
    

  private:
    void EnsureInitialized () const;
    void EnsureSetup () const;
    void FreeResources ();

    // NGSolve data
    const ngla::BaseMatrix * mat = nullptr;
    std::shared_ptr<ngcore::BitArray> free_dofs;
    ngcore::Array<int> free_dof_indices;

    // AMGX handles (from amgx_c.h)

    mutable AMGX_config_handle cfg = nullptr;
    mutable AMGX_resources_handle rsrc = nullptr;
    mutable AMGX_matrix_handle A = nullptr;
    mutable AMGX_vector_handle amgx_x = nullptr;
    mutable AMGX_vector_handle amgx_b = nullptr;
    mutable AMGX_solver_handle solver = nullptr;

    // Configuration
    std::string config_string;
    AMGX_Mode amgx_mode = AMGX_mode_dDDI;

    // State
    mutable bool initialized = false;
    mutable bool setup_done = false;

    // Cached sizes for reuse
    int last_n = -1;
    int last_nnz = -1;

    // Temporary vectors for reduced solve
    std::vector<double> rhs_buf;
    std::vector<double> sol_buf;
  };
} // namespace ngs_amgx
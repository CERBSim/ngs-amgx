#pragma once

#include <basematrix.hpp>
#include <comp.hpp>
#include <amgx_c.h>
#include <memory>
#include <string>
#include <vector>


namespace ngs_amgx
{

  class AMGXEngine
  {
  public:
    AMGXEngine () = default;
    AMGXEngine (const AMGXEngine &) = delete;
    AMGXEngine & operator= (const AMGXEngine &) = delete;
    ~AMGXEngine ();

    void Configure (const ngstd::Flags & flags);

    /// Upload `mat` restricted to `freedofs`.  Cheap to repeat: handles are
    /// reused as long as the sparsity size is unchanged.
    void SetMatrix (const ngla::BaseMatrix * mat,
                    std::shared_ptr<ngcore::BitArray> freedofs);

    void Apply (const ngla::BaseVector & x, ngla::BaseVector & y) const;

  private:
    void EnsureInitialized () const;
    void EnsureSetup () const;
    void FreeResources ();

    std::shared_ptr<ngcore::BitArray> free_dofs;
    ngcore::Array<int> free_dof_indices;

    // AMGX handles (from amgx_c.h)
    mutable AMGX_config_handle cfg = nullptr;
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

    // Temporary vectors for the reduced solve
    std::vector<double> rhs_buf;
    std::vector<double> sol_buf;
    // device path (x, y device vectors): free-dof index list and the
    // compact rhs / solution on the device, handed to AMGX as device pointers
    int * d_free_idx = nullptr;
    double * d_rhs = nullptr;
    double * d_sol = nullptr;
    int d_n = 0, d_nfull = 0;
    void FreeDeviceBuffers ();
  };


  class AMGXPreconditioner : public ngcomp::Preconditioner
  {
  public:
    AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                        const ngstd::Flags & flags);

    AMGXPreconditioner (std::shared_ptr<ngcomp::BilinearForm> bfa,
                        const ngstd::Flags & flags,
                        const std::string & name);

    void Update () override;
    void FinalizeLevel(const ngla::BaseMatrix* mat = nullptr) override;

    void Mult (const ngla::BaseVector & x, ngla::BaseVector & y) const override
    { engine.Apply (x, y); }

    const ngla::BaseMatrix & GetMatrix () const override { return *this; }
    const ngla::BaseMatrix & GetAMatrix () const override {
        if(!mat) throw ngcore::Exception("Matrix not yet set");
        return *mat;
    }
    int VHeight() const override { return mat ? mat->Height() : 0; }
    int VWidth() const override { return mat ? mat->Width() : 0; }

  private:
    const ngla::BaseMatrix * mat = nullptr;
    std::shared_ptr<ngcore::BitArray> free_dofs;
    mutable AMGXEngine engine;
  };


  /** AMGX as a bare linear operator over an already-assembled matrix.
   *
   * Deriving from `BaseMatrix` rather than `ngcomp::Preconditioner` is the
   * whole point: a Preconditioner is bound to the form it was registered on
   * and is updated by that form's `Assemble()`.  An auxiliary coarse operator
   * is assembled and factored *once* and then used inside an operator product,
   * so it needs no form and no level callbacks -- just `Mult`.
   */
  class AMGXMatrix : public ngla::BaseMatrix
  {
  public:
    AMGXMatrix (std::shared_ptr<ngla::BaseMatrix> amat,
                std::shared_ptr<ngcore::BitArray> freedofs,
                const ngstd::Flags & flags);

    void Mult (const ngla::BaseVector & x, ngla::BaseVector & y) const override
    { engine.Apply (x, y); }

    // AMGX applies an (approximate) inverse of a symmetric-in-pattern
    // operator; treat it as its own transpose so it can sit inside products.
    void MultTrans (const ngla::BaseVector & x, ngla::BaseVector & y) const override
    { engine.Apply (x, y); }

    int VHeight() const override { return mat->Height(); }
    int VWidth() const override { return mat->Width(); }

    ngla::AutoVector CreateRowVector () const override
    { return mat->CreateRowVector(); }
    ngla::AutoVector CreateColVector () const override
    { return mat->CreateColVector(); }

    /// Re-upload after the underlying matrix was re-assembled in place.
    void Update () override { engine.SetMatrix (mat.get(), free_dofs); }
    ngla::VecFormat RowFormat () const override { return mat->ColFormat(); }
    ngla::VecFormat ColFormat () const override { return mat->RowFormat(); }

  private:
    std::shared_ptr<ngla::BaseMatrix> mat;
    std::shared_ptr<ngcore::BitArray> free_dofs;
    mutable AMGXEngine engine;
  };

} // namespace ngs_amgx

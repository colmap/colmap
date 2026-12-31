// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/sparse_cholesky.h"

#include "colmap/util/logging.h"

namespace colmap {

namespace {

template <typename DenseType>
bool SolveWithFallback(
    bool use_ldlt,
    const Eigen::CholmodSupernodalLLT<Eigen::SparseMatrix<double>>& supernodal,
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& ldlt,
    const DenseType& b,
    DenseType* x) {
  THROW_CHECK_NOTNULL(x);
  const Eigen::Index expected_rows = use_ldlt ? ldlt.rows() : supernodal.rows();
  THROW_CHECK_EQ(b.rows(), expected_rows);
  if (b.cols() == 0) {
    x->resize(b.rows(), 0);
    return true;
  }
  if (use_ldlt) {
    x->noalias() = ldlt.solve(b);
    return ldlt.info() == Eigen::Success;
  }
  x->noalias() = supernodal.solve(b);
  return supernodal.info() == Eigen::Success;
}

}  // namespace

void SparseCholeskyWithFallbackSolver::AnalyzePattern(
    const Eigen::SparseMatrix<double>& A) {
  supernodal_.analyzePattern(A);
  // LDLT pattern is analyzed lazily on first fallback, since the common case
  // never needs it. A new pattern retries supernodal first.
  use_ldlt_ = false;
}

bool SparseCholeskyWithFallbackSolver::Factorize(
    const Eigen::SparseMatrix<double>& A) {
  if (!use_ldlt_) {
    supernodal_.factorize(A);
    if (supernodal_.info() == Eigen::Success) {
      return true;
    }
    LOG(WARNING) << "Supernodal Cholesky factorization failed; falling back "
                    "to simplicial LDLT for ill-conditioned system.";
    ldlt_.analyzePattern(A);
    use_ldlt_ = true;
  }
  ldlt_.factorize(A);
  return ldlt_.info() == Eigen::Success;
}

bool SparseCholeskyWithFallbackSolver::Compute(
    const Eigen::SparseMatrix<double>& A) {
  AnalyzePattern(A);
  return Factorize(A);
}

bool SparseCholeskyWithFallbackSolver::Solve(const Eigen::VectorXd& b,
                                             Eigen::VectorXd* x) const {
  return SolveWithFallback(use_ldlt_, supernodal_, ldlt_, b, x);
}

bool SparseCholeskyWithFallbackSolver::Solve(const Eigen::MatrixXd& b,
                                             Eigen::MatrixXd* x) const {
  return SolveWithFallback(use_ldlt_, supernodal_, ldlt_, b, x);
}

}  // namespace colmap

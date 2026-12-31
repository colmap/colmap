// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/least_absolute_deviations.h"

#include "colmap/optim/sparse_cholesky.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/logging.h"

#include <memory>

#include <Eigen/SparseCholesky>

namespace colmap {

struct LeastAbsoluteDeviationLinearSolverImpl {
  virtual ~LeastAbsoluteDeviationLinearSolverImpl() = default;
  virtual bool Compute(const Eigen::SparseMatrix<double>& A) = 0;
  virtual bool Solve(const Eigen::VectorXd& b, Eigen::VectorXd* x) = 0;
  virtual bool Solve(const Eigen::MatrixXd& b, Eigen::MatrixXd* x) = 0;
};

namespace {

template <typename DenseType>
void ShrinkageInPlace(DenseType* a, const double kappa) {
  a->array() = (a->array() + kappa).min(0.0) + (a->array() - kappa).max(0.0);
}

Eigen::SparseMatrix<double> NormalEquations(
    const Eigen::SparseMatrix<double>& A, double ridge_regularization) {
  Eigen::SparseMatrix<double> AtA = A.transpose() * A;
  if (ridge_regularization > 0) {
    // The diagonal of A^T A is populated whenever the corresponding column of
    // A has any non-zero entry, so coeffRef is cheap (no insertion).
    for (int i = 0; i < AtA.cols(); ++i) {
      AtA.coeffRef(i, i) += ridge_regularization;
    }
  }
  return AtA;
}

struct SimplicialLLTLinearSolver
    : public LeastAbsoluteDeviationLinearSolverImpl {
  explicit SimplicialLLTLinearSolver(double ridge_regularization)
      : ridge_regularization_(ridge_regularization) {}

  bool Compute(const Eigen::SparseMatrix<double>& A) override {
    linear_solver_.compute(NormalEquations(A, ridge_regularization_));
    return linear_solver_.info() == Eigen::Success;
  }

  bool Solve(const Eigen::VectorXd& b, Eigen::VectorXd* x) override {
    x->noalias() = linear_solver_.solve(b);
    return linear_solver_.info() == Eigen::Success;
  }

  bool Solve(const Eigen::MatrixXd& b, Eigen::MatrixXd* x) override {
    x->noalias() = linear_solver_.solve(b);
    return linear_solver_.info() == Eigen::Success;
  }

 private:
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> linear_solver_;
  const double ridge_regularization_;
};

struct SupernodalCholmodLLTLinearSolver
    : public LeastAbsoluteDeviationLinearSolverImpl {
  explicit SupernodalCholmodLLTLinearSolver(double ridge_regularization)
      : ridge_regularization_(ridge_regularization) {}

  bool Compute(const Eigen::SparseMatrix<double>& A) override {
    return solver_.Compute(NormalEquations(A, ridge_regularization_));
  }

  bool Solve(const Eigen::VectorXd& b, Eigen::VectorXd* x) override {
    return solver_.Solve(b, x);
  }

  bool Solve(const Eigen::MatrixXd& b, Eigen::MatrixXd* x) override {
    return solver_.Solve(b, x);
  }

 private:
  SparseCholeskyWithFallbackSolver solver_;
  const double ridge_regularization_;
};

template <typename DenseType>
bool SolveLADImpl(const LeastAbsoluteDeviationSolver::Options& options,
                  const Eigen::SparseMatrix<double>& A,
                  const Eigen::SparseMatrix<double>& At,
                  LeastAbsoluteDeviationLinearSolverImpl& linear_solver,
                  const DenseType& b,
                  DenseType* x) {
  THROW_CHECK_NOTNULL(x);
  THROW_CHECK_NE(&b, x) << "Input b and output x must not alias.";
  THROW_CHECK_EQ(b.rows(), A.rows());
  if (b.cols() == 0) {
    x->resize(A.cols(), 0);
    return true;
  }

  DenseType z = DenseType::Zero(b.rows(), b.cols());
  DenseType z_old(b.rows(), b.cols());
  DenseType u = DenseType::Zero(b.rows(), b.cols());

  DenseType Ax(b.rows(), b.cols());
  DenseType Ax_hat(b.rows(), b.cols());
  DenseType rhs(A.cols(), b.cols());

  const double b_norm = b.norm();
  const double eps_pri_threshold =
      std::sqrt(static_cast<double>(A.rows() * b.cols())) *
      options.absolute_tolerance;
  const double eps_dual_threshold =
      std::sqrt(static_cast<double>(A.cols() * b.cols())) *
      options.absolute_tolerance;

  for (int i = 0; i < options.max_num_iterations; ++i) {
    rhs.noalias() = At * (b + z - u);
    if (!linear_solver.Solve(rhs, x)) {
      return false;
    }

    Ax.noalias() = A * *x;
    Ax_hat.noalias() = options.alpha * Ax + (1 - options.alpha) * (z + b);

    std::swap(z, z_old);
    z.noalias() = Ax_hat - b + u;
    ShrinkageInPlace(&z, 1 / options.rho);

    u.noalias() += Ax_hat - z - b;

    const double r_norm = (Ax - z - b).norm();
    const double s_norm = (-options.rho * (At * (z - z_old))).norm();
    const double eps_pri =
        eps_pri_threshold + options.relative_tolerance *
                                std::max(b_norm, std::max(Ax.norm(), z.norm()));
    const double eps_dual =
        eps_dual_threshold +
        options.relative_tolerance * (options.rho * (At * u)).norm();

    if (r_norm < eps_pri && s_norm < eps_dual) {
      break;
    }
  }

  return true;
}

std::shared_ptr<LeastAbsoluteDeviationLinearSolverImpl> CreateLinearSolver(
    const LeastAbsoluteDeviationSolver::Options& options,
    const Eigen::SparseMatrix<double>& A) {
  switch (options.solver_type) {
    case LeastAbsoluteDeviationSolver::Options::SolverType::SimplicialLLT:
      return std::make_shared<SimplicialLLTLinearSolver>(
          options.ridge_regularization);
      break;
    case LeastAbsoluteDeviationSolver::Options::SolverType::
        SupernodalCholmodLLT:
      return std::make_shared<SupernodalCholmodLLTLinearSolver>(
          options.ridge_regularization);
      break;
    default:
      throw std::runtime_error("Unknown linear solver type");
  }
}

}  // namespace

LeastAbsoluteDeviationSolver::LeastAbsoluteDeviationSolver(
    const Options& options, const Eigen::SparseMatrix<double>& A)
    : options_(options),
      A_(A),
      At_(A.transpose()),
      linear_solver_(CreateLinearSolver(options_, A)) {
  THROW_CHECK_GE(options_.ridge_regularization, 0);
  THROW_CHECK_GT(options_.rho, 0);
  THROW_CHECK_GT(options_.alpha, 0);
  THROW_CHECK_GT(options_.max_num_iterations, 0);
  THROW_CHECK_GE(options_.absolute_tolerance, 0);
  THROW_CHECK_GE(options_.relative_tolerance, 0);
  if (A.rows() < A.cols()) {
    throw std::runtime_error("Underdetermined systems not supported.");
  }

  valid_ = linear_solver_->Compute(A_);
  if (!valid_) {
    LOG(WARNING) << "LeastAbsoluteDeviationSolver: factorization of A^T A "
                    "failed; system is rank deficient or not positive "
                    "definite. Solve() will return false.";
  }
}

bool LeastAbsoluteDeviationSolver::Solve(const Eigen::VectorXd& b,
                                         Eigen::VectorXd* x) const {
  if (!valid_) {
    return false;
  }
  return SolveLADImpl(options_, A_, At_, *linear_solver_, b, x);
}

bool LeastAbsoluteDeviationSolver::Solve(const Eigen::MatrixXd& b,
                                         Eigen::MatrixXd* x) const {
  if (!valid_) {
    return false;
  }
  return SolveLADImpl(options_, A_, At_, *linear_solver_, b, x);
}

}  // namespace colmap

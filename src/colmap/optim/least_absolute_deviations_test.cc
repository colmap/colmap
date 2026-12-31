// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/least_absolute_deviations.h"

#include "colmap/util/eigen_alignment.h"
#include "colmap/util/eigen_matchers.h"

#include <Eigen/Dense>
#include <gtest/gtest.h>

namespace colmap {
namespace {

class ParameterizedLeastAbsoluteDeviationsTests
    : public ::testing::TestWithParam<
          LeastAbsoluteDeviationSolver::Options::SolverType> {
 protected:
  static LeastAbsoluteDeviationSolver::Options GetOptions() {
    LeastAbsoluteDeviationSolver::Options options;
    options.solver_type = GetParam();
    return options;
  }
};

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, OverDetermined) {
  Eigen::SparseMatrix<double> A(4, 3);
  for (int i = 0; i < A.rows(); ++i) {
    for (int j = 0; j < A.cols(); ++j) {
      A.insert(i, j) = i * A.cols() + j + 1;
    }
  }
  A.coeffRef(0, 0) = 10;

  Eigen::VectorXd b(A.rows());
  for (int i = 0; i < b.size(); ++i) {
    b(i) = i + 1;
  }

  Eigen::VectorXd x = Eigen::VectorXd::Zero(A.cols());

  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  LeastAbsoluteDeviationSolver solver(options, A);
  EXPECT_TRUE(solver.Solve(b, &x));

  // Reference solution obtained with Boyd's Matlab implementation.
  EXPECT_THAT(x, EigenMatrixNear(Eigen::Vector3d(0, 0, 1 / 3.0)));

  const Eigen::VectorXd residual = A * x - b;
  EXPECT_LE(residual.norm(), 1e-6);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, WellDetermined) {
  Eigen::SparseMatrix<double> A(3, 3);
  for (int i = 0; i < A.rows(); ++i) {
    for (int j = 0; j < A.cols(); ++j) {
      A.insert(i, j) = i * A.cols() + j + 1;
    }
  }
  A.coeffRef(0, 0) = 10;

  Eigen::VectorXd b(A.rows());
  for (int i = 0; i < b.size(); ++i) {
    b(i) = i + 1;
  }

  Eigen::VectorXd x = Eigen::VectorXd::Zero(A.cols());

  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  LeastAbsoluteDeviationSolver solver(options, A);
  EXPECT_TRUE(solver.Solve(b, &x));

  // Reference solution obtained with Boyd's Matlab implementation.
  EXPECT_THAT(x, EigenMatrixNear(Eigen::Vector3d(0, 0, 1 / 3.0)));

  const Eigen::VectorXd residual = A * x - b;
  EXPECT_LE(residual.norm(), 1e-6);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, UnderDetermined) {
  // In this case, the system is rank-deficient and not positive semi-definite.
  Eigen::SparseMatrix<double> A(2, 3);
  Eigen::VectorXd b(A.rows());
  Eigen::VectorXd x = Eigen::VectorXd::Zero(A.cols());
  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  EXPECT_THROW(LeastAbsoluteDeviationSolver(options, A), std::runtime_error);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, SimpleOverdeterminedSystem) {
  Eigen::SparseMatrix<double> A(4, 3);
  A.insert(0, 0) = 1.0;
  A.insert(0, 1) = 0.0;
  A.insert(0, 2) = 0.0;
  A.insert(1, 0) = 0.0;
  A.insert(1, 1) = 1.0;
  A.insert(1, 2) = 0.0;
  A.insert(2, 0) = 0.0;
  A.insert(2, 1) = 0.0;
  A.insert(2, 2) = 1.0;
  A.insert(3, 0) = 1.0;
  A.insert(3, 1) = 1.0;
  A.insert(3, 2) = 1.0;

  Eigen::VectorXd b(4);
  b << 1.0, 2.0, 3.0, 6.0;

  LeastAbsoluteDeviationSolver::Options options = GetOptions();

  Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
  EXPECT_GT((A * x - b).lpNorm<1>(), 1e-1);

  LeastAbsoluteDeviationSolver solver(options, A);
  solver.Solve(b, &x);
  EXPECT_LE((A * x - b).lpNorm<1>(), 1e-6);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, DiagonalSystem) {
  const int n = 5;
  Eigen::SparseMatrix<double> A(n, n);
  for (int i = 0; i < n; ++i) {
    A.insert(i, i) = i + 1.0;
  }

  Eigen::VectorXd b(n);
  for (int i = 0; i < n; ++i) {
    b(i) = (i + 1.0) * (i + 2.0);
  }

  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  options.max_num_iterations = 100;

  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  LeastAbsoluteDeviationSolver solver(options, A);
  solver.Solve(b, &x);

  // For diagonal systems, the L1 solution should be close to x_i = b_i / A_ii
  Eigen::VectorXd expected(n);
  for (int i = 0; i < n; ++i) {
    expected(i) = b(i) / A.coeff(i, i);
  }

  EXPECT_LE((x - expected).lpNorm<1>(), 1e-6);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, OverdeterminedWithOutliers) {
  Eigen::SparseMatrix<double> A(6, 2);
  for (int i = 0; i < 6; ++i) {
    A.insert(i, 0) = 1.0;
    A.insert(i, 1) = static_cast<double>(i);
  }

  // Linear relationship b = 2 + 3*x, but with outliers
  Eigen::VectorXd b(6);
  b << 2.0, 5.0, 8.0, 11.0, 1000.0, 17.0;  // b[4] is an outlier

  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  options.max_num_iterations = 1000;

  Eigen::VectorXd x = Eigen::VectorXd::Zero(2);
  LeastAbsoluteDeviationSolver solver(options, A);
  solver.Solve(b, &x);

  // The L1 solution should be more robust to the outlier than L2
  // Expected solution is approximately [2, 3]
  EXPECT_NEAR(x(0), 2.0, 1e-3);
  EXPECT_NEAR(x(1), 3.0, 1e-3);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, IdentityMatrix) {
  // Test with identity matrix - trivial case
  const int n = 4;
  Eigen::SparseMatrix<double> A(n, n);
  for (int i = 0; i < n; ++i) {
    A.insert(i, i) = 1.0;
  }

  Eigen::VectorXd b(n);
  b << 1.0, 2.0, 3.0, 4.0;

  LeastAbsoluteDeviationSolver::Options options = GetOptions();

  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  LeastAbsoluteDeviationSolver solver(options, A);
  solver.Solve(b, &x);

  // Solution should be exactly b for identity matrix
  EXPECT_THAT(x, EigenMatrixNear(b, 1e-3));
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, ScaledIdentityMatrix) {
  // Test with scaled identity matrix
  const int n = 3;
  const double scale = 5.0;
  Eigen::SparseMatrix<double> A(n, n);
  for (int i = 0; i < n; ++i) {
    A.insert(i, i) = scale;
  }

  Eigen::VectorXd b(n);
  b << 5.0, 10.0, 15.0;

  LeastAbsoluteDeviationSolver::Options options = GetOptions();

  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  LeastAbsoluteDeviationSolver solver(options, A);
  solver.Solve(b, &x);

  // Solution should be b / scale
  Eigen::VectorXd expected = b / scale;
  EXPECT_THAT(x, EigenMatrixNear(expected, 1e-3));
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, ToleranceSettings) {
  // Test that tighter tolerances produce more accurate results
  Eigen::SparseMatrix<double> A(5, 3);
  // Create a well-conditioned matrix with full column rank
  A.insert(0, 0) = 3.0;
  A.insert(0, 1) = 0.5;
  A.insert(0, 2) = 0.2;
  A.insert(1, 0) = 0.5;
  A.insert(1, 1) = 2.5;
  A.insert(1, 2) = 0.3;
  A.insert(2, 0) = 0.2;
  A.insert(2, 1) = 0.3;
  A.insert(2, 2) = 2.0;
  A.insert(3, 0) = 1.0;
  A.insert(3, 1) = 1.5;
  A.insert(3, 2) = 0.5;
  A.insert(4, 0) = 0.7;
  A.insert(4, 1) = 0.6;
  A.insert(4, 2) = 1.8;

  Eigen::VectorXd b(5);
  b << 1.0, 2.0, 3.0, 4.0, 5.0;

  // Loose tolerance
  Eigen::VectorXd x1 = Eigen::VectorXd::Zero(3);
  {
    LeastAbsoluteDeviationSolver::Options options = GetOptions();
    options.absolute_tolerance = 1e-1;
    options.relative_tolerance = 1e-1;

    LeastAbsoluteDeviationSolver solver(options, A);
    solver.Solve(b, &x1);
  }

  // Tight tolerance
  Eigen::VectorXd x2 = Eigen::VectorXd::Zero(3);
  {
    LeastAbsoluteDeviationSolver::Options options = GetOptions();
    options.absolute_tolerance = 1e-6;
    options.relative_tolerance = 1e-4;
    options.max_num_iterations = 2000;

    LeastAbsoluteDeviationSolver solver(options, A);
    solver.Solve(b, &x2);
  }

  // The tighter tolerance solution should have lower or equal residual
  const double residual1 = (A * x1 - b).lpNorm<1>();
  const double residual2 = (A * x2 - b).lpNorm<1>();
  EXPECT_LT(residual2, 0.99 * residual1);
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests, RidgeRegularization) {
  // Singular matrix (rank 1, two identical columns) makes A^T A not positive
  // definite. With ridge regularization, the solver still factorizes A^T A
  // and Solve returns a finite solution (no NaN). Without regularization, the
  // solver should detect failure and return false.
  Eigen::SparseMatrix<double> A(3, 2);
  A.insert(0, 0) = 1.0;
  A.insert(0, 1) = 1.0;
  A.insert(1, 0) = 2.0;
  A.insert(1, 1) = 2.0;
  A.insert(2, 0) = 3.0;
  A.insert(2, 1) = 3.0;

  Eigen::VectorXd b(3);
  b << 2.0, 4.0, 6.0;

  // Without regularization, the singular A^T A is not factorizable.
  {
    LeastAbsoluteDeviationSolver::Options options = GetOptions();
    LeastAbsoluteDeviationSolver solver(options, A);
    EXPECT_FALSE(solver.Valid());
    Eigen::VectorXd x = Eigen::VectorXd::Zero(2);
    EXPECT_FALSE(solver.Solve(b, &x));
  }

  // With regularization, factorization succeeds and Solve returns a finite
  // (non-NaN) solution.
  {
    LeastAbsoluteDeviationSolver::Options options = GetOptions();
    options.ridge_regularization = 1e-9;
    LeastAbsoluteDeviationSolver solver(options, A);
    EXPECT_TRUE(solver.Valid());
    Eigen::VectorXd x = Eigen::VectorXd::Zero(2);
    EXPECT_TRUE(solver.Solve(b, &x));
    EXPECT_FALSE(x.array().isNaN().any());
    // Either column achieves residual ~ 0 since b lies in span(A.col(0)).
    EXPECT_LE((A * x - b).lpNorm<1>(), 1e-3);
  }
}

TEST_P(ParameterizedLeastAbsoluteDeviationsTests,
       MultiRhsMatchesKroneckerBlockSystem) {
  // Build an overdetermined M x K incidence-like matrix A and its 3-axis
  // Kronecker expansion A_full = A ⊗ I_3, and verify that Solve(MatrixXd) on A
  // produces the exact same ADMM solution as Solve(VectorXd) on A_full.
  constexpr int kCols = 5;
  constexpr int kRows = 11;
  std::vector<Eigen::Triplet<double>> triplets;
  std::vector<Eigen::Triplet<double>> full_triplets;
  int row = 0;
  for (int i = 0; i < kCols; ++i) {
    for (int j = i + 1; j < kCols; ++j) {
      triplets.emplace_back(row, i, -1.0);
      triplets.emplace_back(row, j, 1.0);
      for (int c = 0; c < 3; ++c) {
        full_triplets.emplace_back(3 * row + c, 3 * i + c, -1.0);
        full_triplets.emplace_back(3 * row + c, 3 * j + c, 1.0);
      }
      ++row;
    }
  }
  triplets.emplace_back(row, 0, 1.0);
  for (int c = 0; c < 3; ++c) {
    full_triplets.emplace_back(3 * row + c, c, 1.0);
  }

  Eigen::SparseMatrix<double> A(kRows, kCols);
  A.setFromTriplets(triplets.begin(), triplets.end());
  Eigen::SparseMatrix<double> A_full(3 * kRows, 3 * kCols);
  A_full.setFromTriplets(full_triplets.begin(), full_triplets.end());

  Eigen::MatrixXd B(kRows, 3);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < 3; ++c) {
      B(r, c) = std::sin(3.0 * r + c + 1.0) + (r == 2 ? 5.0 : 0.0);
    }
  }
  Eigen::VectorXd b_full(3 * kRows);
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(
      b_full.data(), kRows, 3) = B;

  LeastAbsoluteDeviationSolver::Options options = GetOptions();
  options.max_num_iterations = 50;
  for (const bool strict_abs_tol : {false, true}) {
    if (strict_abs_tol) {
      // Exercises the sqrt(rows * cols) / sqrt(cols * rhs_cols) stopping-
      // threshold scaling between the M x 3 matrix and 3M vector systems.
      options.absolute_tolerance = 0.05;
      options.relative_tolerance = 0.0;
    }
    LeastAbsoluteDeviationSolver solver_scalar(options, A);
    LeastAbsoluteDeviationSolver solver_full(options, A_full);
    ASSERT_TRUE(solver_scalar.Valid());
    ASSERT_TRUE(solver_full.Valid());

    Eigen::MatrixXd X = Eigen::MatrixXd::Zero(kCols, 3);
    Eigen::VectorXd x_full = Eigen::VectorXd::Zero(3 * kCols);
    ASSERT_TRUE(solver_scalar.Solve(B, &X));
    ASSERT_TRUE(solver_full.Solve(b_full, &x_full));

    Eigen::VectorXd x_from_scalar(3 * kCols);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(
        x_from_scalar.data(), kCols, 3) = X;
    EXPECT_THAT(x_from_scalar, EigenMatrixNear(x_full, 1e-12));
  }

  // Aliased input/output must fail loudly instead of corrupting ADMM.
  LeastAbsoluteDeviationSolver solver_alias(GetOptions(), A);
  Eigen::MatrixXd aliased = B;
  EXPECT_THROW(solver_alias.Solve(aliased, &aliased), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    LeastAbsoluteDeviationsTests,
    ParameterizedLeastAbsoluteDeviationsTests,
    ::testing::Values(
        LeastAbsoluteDeviationSolver::Options::SolverType::SimplicialLLT,
        LeastAbsoluteDeviationSolver::Options::SolverType::
            SupernodalCholmodLLT));

}  // namespace
}  // namespace colmap

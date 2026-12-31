// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/sparse_cholesky.h"

#include "colmap/math/random_eigen.h"
#include "colmap/util/eigen_matchers.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

// 1D Laplacian of a chain of n nodes with the first diagonal entry increased
// by 1 to fix the gauge (otherwise the matrix is rank-deficient). This is the
// pose-graph structure that drives the rotation-averaging fix; it is PD but
// becomes ill-conditioned as n grows.
Eigen::SparseMatrix<double> ChainLaplacianGaugeFixed(int n) {
  Eigen::SparseMatrix<double> A(n, n);
  std::vector<Eigen::Triplet<double>> triplets;
  for (int i = 0; i < n; ++i) {
    double diag = 0;
    if (i > 0) {
      triplets.emplace_back(i, i - 1, -1);
      diag += 1;
    }
    if (i < n - 1) {
      triplets.emplace_back(i, i + 1, -1);
      diag += 1;
    }
    triplets.emplace_back(i, i, diag);
  }
  // Gauge fix: pin node 0.
  triplets.emplace_back(0, 0, 1);
  A.setFromTriplets(triplets.begin(), triplets.end());
  return A;
}

TEST(SparseCholeskyWithFallbackSolver, ComputeAndSolveDiagonal) {
  Eigen::SparseMatrix<double> A(3, 3);
  A.insert(0, 0) = 2;
  A.insert(1, 1) = 3;
  A.insert(2, 2) = 4;

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::VectorXd b(3);
  b << 2, 6, 12;
  Eigen::VectorXd x;
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_THAT(x, EigenMatrixNear(Eigen::Vector3d(1, 2, 3)));
}

TEST(SparseCholeskyWithFallbackSolver, ComputeAndSolveChain) {
  const Eigen::SparseMatrix<double> A = ChainLaplacianGaugeFixed(10);
  const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(A.rows(), 1, 10);

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::VectorXd x;
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_THAT(A * x, EigenMatrixNear(b, 1e-9));
}

TEST(SparseCholeskyWithFallbackSolver,
     AnalyzeAndFactorizeReusedAcrossMatrices) {
  // Same sparsity, different numeric values — mirrors IRLS reuse pattern.
  const Eigen::SparseMatrix<double> A1 = ChainLaplacianGaugeFixed(8);
  Eigen::SparseMatrix<double> A2 = A1;
  for (int i = 0; i < A2.cols(); ++i) {
    A2.coeffRef(i, i) += 0.5;
  }

  SparseCholeskyWithFallbackSolver solver;
  solver.AnalyzePattern(A1);

  const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(A1.rows(), 1, 8);
  Eigen::VectorXd x;

  ASSERT_TRUE(solver.Factorize(A1));
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_THAT(A1 * x, EigenMatrixNear(b, 1e-9));

  ASSERT_TRUE(solver.Factorize(A2));
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_THAT(A2 * x, EigenMatrixNear(b, 1e-9));
}

TEST(SparseCholeskyWithFallbackSolver, ComputeReturnsFalseOnSingularMatrix) {
  // 2x2 rank-1 matrix: [[1,1],[1,1]]. Singular, so both supernodal and LDLT
  // must detect the failure and Compute must return false rather than NaN.
  Eigen::SparseMatrix<double> A(2, 2);
  A.insert(0, 0) = 1;
  A.insert(0, 1) = 1;
  A.insert(1, 0) = 1;
  A.insert(1, 1) = 1;

  SparseCholeskyWithFallbackSolver solver;
  EXPECT_FALSE(solver.Compute(A));
}

TEST(SparseCholeskyWithFallbackSolver, RidgeMakesSingularMatrixSolvable) {
  // Same singular matrix as above with a small ridge added to the diagonal
  // is PD and must factorize successfully.
  Eigen::SparseMatrix<double> A(2, 2);
  A.insert(0, 0) = 1 + 1e-6;
  A.insert(0, 1) = 1;
  A.insert(1, 0) = 1;
  A.insert(1, 1) = 1 + 1e-6;

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::VectorXd b(2);
  b << 2, 2;
  Eigen::VectorXd x;
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_FALSE(x.array().isNaN().any());
}

TEST(SparseCholeskyWithFallbackSolver, FallsBackToLdltOnIndefiniteMatrix) {
  // diag(1, 1, -1e-20) is mathematically indefinite. Supernodal LLT
  // fundamentally requires strictly positive pivots (it takes square roots),
  // so CHOLMOD reliably rejects this across versions. SimplicialLDLT accepts
  // indefinite matrices by allowing negative entries in D. The wrapper must
  // fall back transparently and Solve must return the correct (exact for a
  // diagonal system) solution rather than NaN.
  Eigen::SparseMatrix<double> A(3, 3);
  A.insert(0, 0) = 1;
  A.insert(1, 1) = 1;
  A.insert(2, 2) = -1e-20;

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::VectorXd b(3);
  b << 2, 3, -5e-20;
  Eigen::VectorXd x;
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_THAT(x, EigenMatrixNear(Eigen::Vector3d(2, 3, 5), 1e-10));
}

TEST(SparseCholeskyWithFallbackSolver, AnalyzeNewPatternAfterFallback) {
  Eigen::SparseMatrix<double> initial(3, 3);
  initial.insert(0, 0) = 1;
  initial.insert(1, 1) = 1;
  initial.insert(2, 2) = -1;

  for (const int size : {2, 3, 5}) {
    for (const bool indefinite : {false, true}) {
      SCOPED_TRACE(testing::Message() << size << ", " << indefinite);
      SparseCholeskyWithFallbackSolver solver;
      ASSERT_TRUE(solver.Compute(initial));

      Eigen::SparseMatrix<double> A = ChainLaplacianGaugeFixed(size);
      if (indefinite) {
        A.coeffRef(0, 0) = -1;
      }
      ASSERT_TRUE(solver.Compute(A));

      const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(size, 1, 3);
      Eigen::VectorXd x;
      ASSERT_TRUE(solver.Solve(A * expected, &x));
      EXPECT_THAT(x, EigenMatrixNear(expected, 1e-12));
    }
  }
}

TEST(SparseCholeskyWithFallbackSolver, IllConditionedChain) {
  // Long chain Laplacian + gauge fix. Mathematically PD but condition number
  // grows as O(n^2). Exercises the regime that motivated the fallback.
  const Eigen::SparseMatrix<double> A = ChainLaplacianGaugeFixed(500);
  const Eigen::VectorXd b = RandomEigenVectorXd(A.rows());

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::VectorXd x;
  ASSERT_TRUE(solver.Solve(b, &x));
  EXPECT_FALSE(x.array().isNaN().any());
  EXPECT_THAT(A * x, EigenMatrixNear(b, 1e-6));
}

TEST(SparseCholeskyWithFallbackSolver, MultiRhsMatchesVectorSolve) {
  const Eigen::SparseMatrix<double> A = ChainLaplacianGaugeFixed(20);
  Eigen::MatrixXd B(20, 3);
  for (int c = 0; c < 3; ++c) {
    B.col(c) = RandomEigenVectorXd(20);
  }

  SparseCholeskyWithFallbackSolver solver;
  ASSERT_TRUE(solver.Compute(A));

  Eigen::MatrixXd X;
  ASSERT_TRUE(solver.Solve(B, &X));
  EXPECT_THAT(A * X, EigenMatrixNear(B, 1e-9));

  // Verify LDLT fallback also supports multi-RHS solves.
  Eigen::SparseMatrix<double> indefinite(2, 2);
  indefinite.insert(0, 0) = 1.0;
  indefinite.insert(1, 1) = -1.0;
  indefinite.makeCompressed();
  Eigen::MatrixXd B2(2, 3);
  B2 << 1, 2, 3, 4, 5, 6;
  ASSERT_TRUE(solver.Compute(indefinite));
  Eigen::MatrixXd X2;
  ASSERT_TRUE(solver.Solve(B2, &X2));
  EXPECT_THAT(indefinite * X2, EigenMatrixNear(B2, 1e-12));

  // Verify dimension validation on both LDLT fallback and supernodal paths.
  Eigen::MatrixXd wrong_rows(5, 2);
  wrong_rows.setZero();
  EXPECT_THROW(solver.Solve(wrong_rows, &X2), std::invalid_argument);
  ASSERT_TRUE(solver.Compute(A));
  EXPECT_THROW(solver.Solve(wrong_rows, &X), std::invalid_argument);
}

}  // namespace
}  // namespace colmap

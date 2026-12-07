#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "twsmatrix.hpp"
#include "lu.hpp"
#include "triangular_solve.hpp"

namespace {
int num_checks = 0;
int num_failures = 0;

bool check(bool ok, const std::string& what)
{
    ++num_checks;
    if (!ok) {
        ++num_failures;
        if (num_failures <= 40) std::cout << "      FAIL: " << what << '\n';
    }
    return ok;
}

void report(const std::string& name, bool ok, const std::string& info = "")
{
    std::cout << "    " << std::left << std::setw(14) << name << (ok ? "PASS" : "FAIL");
    if (!info.empty()) std::cout << "   " << info;
    std::cout << '\n';
}

std::string num(double x)
{
    std::ostringstream s;
    s << std::setprecision(2) << x;
    return s.str();
}

std::string shape(int m, int n) { return std::to_string(m) + "x" + std::to_string(n); }

constexpr double threshold = 30.0;  // pass/fail threshold, as in the LAPACK test suite
const double inf = std::numeric_limits<double>::infinity();

template <typename T>
double eps()
{
    return static_cast<double>(std::numeric_limits<T>::epsilon());
}

std::mt19937 rng(20261206u);  // fixed seed: every run tests exactly the same matrices

// ---------------------------------------------------------------------------
// Helpers. They only use the matrix/vector API that lu.hpp itself relies on,
// and always go through views (tws::matrixview / tws::vectorview).
// ---------------------------------------------------------------------------
template <typename T>
int rows_of(const tws::matrixview<T>& A)
{
    return static_cast<int>(A.num_rows());
}

template <typename T>
int cols_of(const tws::matrixview<T>& A)
{
    return static_cast<int>(A.num_columns());
}

// Entries uniformly distributed in [-scale, scale].
template <typename T>
void set_random(tws::matrixview<T> A, double scale = 1.0)
{
    std::uniform_real_distribution<double> dist(-scale, scale);
    for (int j = 0; j < cols_of(A); ++j)
        for (int i = 0; i < rows_of(A); ++i) A(i, j) = static_cast<T>(dist(rng));
}

template <typename T>
void set_constant(tws::matrixview<T> A, T value)
{
    for (int j = 0; j < cols_of(A); ++j)
        for (int i = 0; i < rows_of(A); ++i) A(i, j) = value;
}

template <typename T>
void copy_entries(const tws::matrixview<T> src, tws::matrixview<T> dst)
{
    for (int j = 0; j < cols_of(src); ++j)
        for (int i = 0; i < rows_of(src); ++i) dst(i, j) = src(i, j);
}

template <typename T>
bool entries_finite(const tws::matrixview<T>& A)
{
    for (int j = 0; j < cols_of(A); ++j)
        for (int i = 0; i < rows_of(A); ++i)
            if (!std::isfinite(A(i, j))) return false;
    return true;
}

// Small column-major matrix in double precision for reference computations.
struct dmatrix {
    int m, n;
    std::vector<double> a;
    dmatrix(int rows, int columns)
        : m(rows), n(columns), a(static_cast<std::size_t>(rows) * columns, 0.0)
    {
    }
    double& operator()(int i, int j) { return a[static_cast<std::size_t>(j) * m + i]; }
    double operator()(int i, int j) const { return a[static_cast<std::size_t>(j) * m + i]; }
};

// 1-norm (largest absolute column sum) of anything indexable as M(i, j).
template <typename M>
double norm_1(const M& A, int m, int n)
{
    double result = 0.0;
    for (int j = 0; j < n; ++j) {
        double column_sum = 0.0;
        for (int i = 0; i < m; ++i) column_sum += std::abs(static_cast<double>(A(i, j)));
        result = std::max(result, column_sum);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Checks the output (F, ipiv) of an LU factorization of A, where F holds the
// unit lower triangular L below the diagonal and U on and above it.
// Returns the scaled residual ||P*A - L*U||_1 / (k ||A||_1 eps), or infinity
// when the output is too broken to compute it.
// ---------------------------------------------------------------------------
template <typename T>
double check_lu(const std::string& label, const tws::matrixview<T>& A,
                const tws::matrixview<T>& F, tws::vectorview<int> ipiv)
{
    const int m = rows_of(A), n = cols_of(A), k = std::min(m, n);

    // (1) Step i may only swap row i with a row below it: i <= ipiv[i] < m.
    bool pivots_ok = static_cast<int>(ipiv.size()) == k;
    for (int i = 0; pivots_ok && i < k; ++i) pivots_ok = (i <= ipiv[i] && ipiv[i] < m);
    if (!check(pivots_ok, label + ": pivot index out of range")) return inf;

    // (2) No inf or NaN in the factors.
    if (!check(entries_finite(F), label + ": factors contain inf or NaN")) return inf;

    // (3) Partial pivoting takes the largest element of the column as pivot,
    //     so every multiplier satisfies |L(i,j)| <= 1.
    double max_l = 0.0;
    for (int j = 0; j < k; ++j)
        for (int i = j + 1; i < m; ++i)
            max_l = std::max(max_l, std::abs(static_cast<double>(F(i, j))));
    check(max_l <= 1.0 + 4 * eps<T>(),
          label + ": max |L(i,j)| = " + num(max_l) + " > 1, the pivot was not the largest element");

    // (4) Backward error. R = P*A - L*U is computed in double precision.
    dmatrix R(m, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) R(i, j) = A(i, j);
    for (int i = 0; i < k; ++i)  // apply P in the order documented in lu.hpp
        for (int j = 0; j < n; ++j) std::swap(R(i, j), R(ipiv[i], j));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double lu = 0.0;  // (L*U)(i,j); L(i,i) = 1 is not stored
            const int last = std::min({i, j, k - 1});
            for (int p = 0; p <= last; ++p)
                lu += (p == i ? 1.0 : static_cast<double>(F(i, p))) * static_cast<double>(F(p, j));
            R(i, j) -= lu;
        }
    }
    const double residual = norm_1(R, m, n) / (std::max(k, 1) * norm_1(A, m, n) * eps<T>());
    check(residual <= threshold, label + ": scaled residual ||PA - LU|| = " + num(residual));
    return residual;
}

template <typename T>
using lu_function = void (*)(tws::matrixview<T>, tws::vectorview<int>);

template <typename T>
struct lu_variant {
    std::string name;
    lu_function<T> run;
};

template <typename T>
std::vector<lu_variant<T>> lu_variants()
{
    return {{"lu_v1", tws::lu_v1<T>},
            {"lu_v2", tws::lu_v2<T>},
            {"lu_v3", tws::lu_v3<T>},
            {"lu_v4", tws::lu_v4<T>},
            {"lu_lapack", tws::lu_lapack<T>}};
}

// ---------------------------------------------------------------------------
// Test 1: matrices whose factorization is known exactly.
// ---------------------------------------------------------------------------
template <typename T>
void test_known_factorizations()
{
    std::cout << "  [1] known factorizations: 2x2 example, identity, reversed identity,\n"
                 "      column diagonally dominant matrix\n";
    for (const auto& v : lu_variants<T>()) {
        const int before = num_failures;

        // (a) A = [1 2; 3 4]: rows 0 and 1 are swapped, L = [1 0; 1/3 1], U = [3 4; 0 2/3].
        {
            tws::matrix<T> Fs(2, 2);
            tws::vector<int> ps(2);
            tws::matrixview<T> F = Fs;
            tws::vectorview<int> p = ps;
            F(0, 0) = T(1); F(0, 1) = T(2);
            F(1, 0) = T(3); F(1, 1) = T(4);
            v.run(F, p);
            const double tol = 4 * eps<T>();
            check(p[0] == 1 && p[1] == 1, v.name + " 2x2: expected ipiv = {1, 1}");
            check(std::abs(F(0, 0) - T(3)) <= 3 * tol && std::abs(F(0, 1) - T(4)) <= 4 * tol &&
                      std::abs(F(1, 0) - T(1) / T(3)) <= tol && std::abs(F(1, 1) - T(2) / T(3)) <= tol,
                  v.name + " 2x2: wrong L or U");
        }

        // (b) Identity: no row interchanges, L = U = I.
        // (c) Reversed identity: zero diagonal, so it cannot be factored without
        //     pivoting; expected ipiv[i] = max(i, n-1-i) and again L = U = I.
        // n = 70 is above the recursion threshold. Only zeros and ones occur,
        // so all arithmetic is exact and we can compare with ==.
        for (const bool reversed : {false, true}) {
            const int n = 70;
            tws::matrix<T> Fs(n, n);
            tws::vector<int> ps(n);
            tws::matrixview<T> F = Fs;
            tws::vectorview<int> p = ps;
            set_constant(F, T(0));
            for (int i = 0; i < n; ++i) F(i, reversed ? n - 1 - i : i) = T(1);
            v.run(F, p);

            bool ipiv_ok = true, factors_ok = true;
            for (int i = 0; i < n; ++i)
                ipiv_ok = ipiv_ok && p[i] == (reversed ? std::max(i, n - 1 - i) : i);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) factors_ok = factors_ok && F(i, j) == T(i == j ? 1 : 0);
            const std::string what = v.name + (reversed ? " reversed identity" : " identity");
            check(ipiv_ok, what + ": wrong pivots");
            check(factors_ok, what + ": L and U should both be the identity");
        }

        // (d) Strictly column diagonally dominant matrix: partial pivoting provably
        //     never swaps rows (the diagonal element is always the largest one).
        {
            const int n = 90;
            tws::matrix<T> As(n, n), Fs(n, n);
            tws::vector<int> ps(n);
            tws::matrixview<T> A = As;
            tws::matrixview<T> F = Fs;
            tws::vectorview<int> p = ps;
            set_random(A);
            for (int j = 0; j < n; ++j) {
                double off_diagonal = 0.0;
                for (int i = 0; i < n; ++i)
                    if (i != j) off_diagonal += std::abs(static_cast<double>(A(i, j)));
                A(j, j) = static_cast<T>((j % 2 == 0 ? 1.0 : -1.0) * (off_diagonal + 1.0));
            }
            copy_entries(A, F);
            v.run(F, p);
            bool no_swaps = true;
            for (int i = 0; i < n; ++i) no_swaps = no_swaps && p[i] == i;
            check(no_swaps, v.name + " diagonally dominant: unexpected row interchange");
            check_lu(v.name + " diagonally dominant", A, F, p);
        }

        report(v.name, num_failures == before);
    }
}

// ---------------------------------------------------------------------------
// Test 2: random matrices of many shapes.
// ---------------------------------------------------------------------------
template <typename T>
void test_random_matrices()
{
    // Square sizes around the recursion threshold (32) and its multiples, odd
    // sizes (uneven splits), tall (m > n, L trapezoidal) and wide (m < n, U
    // trapezoidal) matrices, including ones where only one dimension exceeds 32.
    const std::vector<std::pair<int, int>> shapes = {
        {1, 1},     {2, 2},     {3, 3},     {7, 7},     {16, 16},   {31, 31},
        {32, 32},   {33, 33},   {34, 34},   {47, 47},   {64, 64},   {65, 65},
        {100, 100}, {127, 127}, {128, 128}, {129, 129}, {200, 200}, {257, 257},
        {5, 1},     {1, 5},     {40, 10},   {10, 40},   {100, 33},  {33, 100},
        {150, 70},  {70, 150},  {300, 40},  {40, 300},  {257, 129}, {129, 257}};
    std::cout << "  [2] random matrices: " << shapes.size()
              << " shapes (square, tall, wide; sizes around the threshold 32)\n";

    const auto variants = lu_variants<T>();
    std::vector<double> worst(variants.size(), 0.0);
    std::vector<int> failures(variants.size(), 0), same_pivots(variants.size(), 0);

    for (const auto& [m, n] : shapes) {
        const int k = std::min(m, n);
        tws::matrix<T> As(m, n);
        tws::matrixview<T> A = As;
        set_random(A);

        // Reference pivots from LAPACK.
        tws::matrix<T> Rs(m, n);
        tws::vector<int> rps(k);
        tws::matrixview<T> Rf = Rs;
        tws::vectorview<int> ref_ipiv = rps;
        copy_entries(A, Rf);
        tws::lu_lapack<T>(Rf, ref_ipiv);

        for (std::size_t v = 0; v < variants.size(); ++v) {
            const int before = num_failures;
            const std::string label = variants[v].name + " " + shape(m, n);
            tws::matrix<T> Fs(m, n);
            tws::vector<int> ps(k);
            tws::matrixview<T> F = Fs;
            tws::vectorview<int> p = ps;
            copy_entries(A, F);
            variants[v].run(F, p);
            worst[v] = std::max(worst[v], check_lu(label, A, F, p));

            // In double precision every variant must choose exactly the same pivots
            // as LAPACK. In single precision a near-tie between two candidate pivots
            // may legitimately be broken differently (the variants round differently),
            // so for float we only report it and rely on the checks in check_lu.
            bool same = true;
            for (int i = 0; i < k; ++i) same = same && p[i] == ref_ipiv[i];
            same_pivots[v] += same ? 1 : 0;
            if constexpr (std::is_same_v<T, double>) check(same, label + ": pivots differ from LAPACK");
            failures[v] += num_failures - before;
        }
    }
    for (std::size_t v = 0; v < variants.size(); ++v)
        report(variants[v].name, failures[v] == 0,
               "worst scaled residual " + num(worst[v]) + ", same pivots as LAPACK: " +
                   std::to_string(same_pivots[v]) + "/" + std::to_string(shapes.size()));
}

// ---------------------------------------------------------------------------
// Test 3: the matrix is a submatrix view (leading dimension > number of rows),
// as inside the recursion. Entries outside the view and outside ipiv must not
// be touched.
// ---------------------------------------------------------------------------
template <typename T>
void test_views()
{
    const std::vector<std::pair<int, int>> shapes = {{40, 40}, {70, 45}, {45, 70}, {100, 100}};
    std::cout << "  [3] submatrix views (ldim > rows): factorization and untouched surroundings\n";
    const T sentinel = T(-77);
    const int sentinel_int = -999;

    for (const auto& v : lu_variants<T>()) {
        const int before = num_failures;
        double worst = 0.0;
        for (const auto& [m, n] : shapes) {
            const int k = std::min(m, n);
            const std::string label = v.name + " view " + shape(m, n);

            tws::matrix<T> Ps(m + 7, n + 5);  // parent matrix with a border around the view
            tws::matrixview<T> P = Ps;
            set_constant(P, sentinel);
            auto F = P.submatrix(3, 3 + m, 2, 2 + n);
            set_random(F);
            check(static_cast<int>(F.ldim()) > m, label + ": test setup, ldim should exceed m");

            tws::matrix<T> As(m, n);  // copy of the input, for the residual
            tws::matrixview<T> A = As;
            copy_entries(F, A);

            tws::vector<int> qs(k + 4);  // pivot vector with a border
            tws::vectorview<int> q = qs;
            for (int i = 0; i < k + 4; ++i) q[i] = sentinel_int;
            auto ipiv = q.subvector(2, 2 + k);

            v.run(F, ipiv);
            worst = std::max(worst, check_lu(label, A, F, ipiv));

            bool border_ok = q[0] == sentinel_int && q[1] == sentinel_int &&
                             q[k + 2] == sentinel_int && q[k + 3] == sentinel_int;
            for (int j = 0; j < n + 5; ++j)
                for (int i = 0; i < m + 7; ++i) {
                    const bool inside = 3 <= i && i < 3 + m && 2 <= j && j < 2 + n;
                    if (!inside && P(i, j) != sentinel) border_ok = false;
                }
            check(border_ok, label + ": wrote outside the view or outside ipiv");
        }
        report(v.name, num_failures == before, "worst scaled residual " + num(worst));
    }
}

// ---------------------------------------------------------------------------
// Test 4: triangular solves L*X = B with L unit lower triangular. The diagonal
// and the upper triangle of L are filled with garbage: inside the LU
// factorization they hold U, so the solvers may only read the strictly lower part.
// ---------------------------------------------------------------------------
template <typename T>
using trsm_function = void (*)(tws::matrixview<T>, tws::matrixview<T>);

template <typename T>
void test_triangular_solves()
{
    const std::vector<std::pair<int, int>> shapes = {  // {order of L, number of right-hand sides}
        {1, 1},  {2, 3},  {7, 2},   {31, 4},   {32, 5},   {33, 6},
        {64, 8}, {65, 1}, {100, 10}, {129, 7}, {257, 20}, {300, 33}};
    std::cout << "  [4] triangular solves L*X = B: " << shapes.size()
              << " shapes, plain and as views; only the strictly lower part of L may be used\n";
    const std::vector<std::pair<std::string, trsm_function<T>>> solvers = {
        {"trsm_ll_v1", tws::trsm_ll_v1<T>}, {"trsm_ll_v2", tws::trsm_ll_v2<T>}};
    const T sentinel = T(-77);

    for (const auto& [name, solve] : solvers) {
        const int before = num_failures;
        double worst = 0.0;
        for (const auto& [m, nrhs] : shapes) {
            for (const bool as_view : {false, true}) {
                const std::string label = name + " " + shape(m, nrhs) + (as_view ? " (view)" : "");
                const int b = as_view ? 2 : 0;  // width of the border around L and B
                tws::matrix<T> Ls(m + 2 * b, m + 2 * b), Bs(m + 2 * b, nrhs + 2 * b);
                tws::matrixview<T> Lp = Ls;
                tws::matrixview<T> Bp = Bs;
                set_constant(Lp, sentinel);
                set_constant(Bp, sentinel);
                auto L = Lp.submatrix(b, b + m, b, b + m);
                auto B = Bp.submatrix(b, b + m, b, b + nrhs);

                // Strictly lower part in [-1/m, 1/m] (keeps L well conditioned),
                // garbage (not 1) on and above the diagonal.
                set_random(L, 1.0 / m);
                for (int j = 0; j < m; ++j)
                    for (int i = 0; i <= j; ++i) L(i, j) = T(1000 + i + j);
                dmatrix L_saved(m + 2 * b, m + 2 * b);
                for (int j = 0; j < m + 2 * b; ++j)
                    for (int i = 0; i < m + 2 * b; ++i) L_saved(i, j) = Lp(i, j);

                // B = L*X for a random X (computed in double, then rounded to T).
                std::uniform_real_distribution<double> dist(-1.0, 1.0);
                for (int j = 0; j < nrhs; ++j) {
                    std::vector<double> x(m);
                    for (double& xi : x) xi = dist(rng);
                    for (int i = 0; i < m; ++i) {
                        double s = x[i];
                        for (int p = 0; p < i; ++p) s += static_cast<double>(L(i, p)) * x[p];
                        B(i, j) = static_cast<T>(s);
                    }
                }
                dmatrix B0(m, nrhs);
                for (int j = 0; j < nrhs; ++j)
                    for (int i = 0; i < m; ++i) B0(i, j) = B(i, j);

                solve(L, B);  // B now holds the computed solution X

                if (!check(entries_finite(B), label + ": solution contains inf or NaN")) {
                    worst = inf;
                    continue;
                }
                // Scaled residual ||B0 - L*X||_1 / (m * ||L||_1 * ||X||_1 * eps).
                dmatrix R(m, nrhs);
                for (int j = 0; j < nrhs; ++j)
                    for (int i = 0; i < m; ++i) {
                        double s = static_cast<double>(B(i, j));
                        for (int p = 0; p < i; ++p)
                            s += static_cast<double>(L(i, p)) * static_cast<double>(B(p, j));
                        R(i, j) = B0(i, j) - s;
                    }
                double norm_L = 0.0;  // 1-norm of the unit lower triangular matrix
                for (int j = 0; j < m; ++j) {
                    double column_sum = 1.0;
                    for (int i = j + 1; i < m; ++i) column_sum += std::abs(static_cast<double>(L(i, j)));
                    norm_L = std::max(norm_L, column_sum);
                }
                const double residual =
                    norm_1(R, m, nrhs) / (m * norm_L * norm_1(B, m, nrhs) * eps<T>());
                check(residual <= threshold, label + ": scaled residual ||B - LX|| = " + num(residual));
                worst = std::max(worst, residual);

                // L is input only, and nothing outside B may change.
                bool untouched = true;
                for (int j = 0; j < m + 2 * b; ++j)
                    for (int i = 0; i < m + 2 * b; ++i)
                        untouched = untouched && static_cast<double>(Lp(i, j)) == L_saved(i, j);
                for (int j = 0; j < nrhs + 2 * b; ++j)
                    for (int i = 0; i < m + 2 * b; ++i) {
                        const bool inside = b <= i && i < b + m && b <= j && j < b + nrhs;
                        untouched = untouched && (inside || Bp(i, j) == sentinel);
                    }
                check(untouched, label + ": modified L or entries outside B");
            }
        }
        report(name, num_failures == before, "worst scaled residual " + num(worst));
    }
}

// ---------------------------------------------------------------------------
// Test 5: matmul_blocks, C = alpha*A*B + beta*C (used by lu_v3 and trsm_ll_v2).
// Sizes that are not multiples of the block size 128 exercise the edge blocks.
// ---------------------------------------------------------------------------
template <typename T>
void test_matmul()
{
    struct mm_case {
        int m, k, n;
        double alpha, beta;
    };
    const std::vector<mm_case> cases = {{1, 1, 1, 1.0, 0.0},         {5, 3, 7, -1.0, 1.0},
                                        {128, 128, 128, 1.0, 0.0},   {129, 130, 131, -1.0, 1.0},
                                        {200, 64, 257, 0.5, -2.0},   {33, 257, 40, -1.0, 1.0}};
    std::cout << "  [5] matmul_blocks: " << cases.size()
              << " cases, incl. sizes that are not multiples of 128 and beta = 0\n";
    const int before = num_failures;
    double worst = 0.0;
    for (const auto& c : cases) {
        const std::string label = "matmul_blocks " + shape(c.m, c.k) + " * " + shape(c.k, c.n);
        tws::matrix<T> As(c.m, c.k), Bs(c.k, c.n), Cs(c.m, c.n);
        tws::matrixview<T> A = As;
        tws::matrixview<T> B = Bs;
        tws::matrixview<T> C = Cs;
        set_random(A);
        set_random(B);
        if (c.beta == 0.0)
            set_constant(C, std::numeric_limits<T>::quiet_NaN());  // with beta = 0, C must be ignored
        else
            set_random(C);
        dmatrix C0(c.m, c.n);
        for (int j = 0; j < c.n; ++j)
            for (int i = 0; i < c.m; ++i) C0(i, j) = C(i, j);

        tws::matmul_blocks(A, B, C, static_cast<T>(c.alpha), static_cast<T>(c.beta));

        // Componentwise bound |C - C_exact| <= (k+2) eps (|alpha| |A||B| + |beta| |C0|).
        double ratio = entries_finite(C) ? 0.0 : inf;
        for (int j = 0; j < c.n && ratio < inf; ++j)
            for (int i = 0; i < c.m; ++i) {
                double exact = 0.0, bound = 0.0;
                for (int p = 0; p < c.k; ++p) {
                    const double t = static_cast<double>(A(i, p)) * static_cast<double>(B(p, j));
                    exact += t;
                    bound += std::abs(t);
                }
                exact *= c.alpha;
                bound *= std::abs(c.alpha);
                if (c.beta != 0.0) {
                    exact += c.beta * C0(i, j);
                    bound += std::abs(c.beta * C0(i, j));
                }
                ratio = std::max(ratio, std::abs(static_cast<double>(C(i, j)) - exact) /
                                            ((c.k + 2) * eps<T>() * bound));
            }
        check(ratio <= threshold, label + ": error ratio " + num(ratio));
        worst = std::max(worst, ratio);
    }
    report("matmul_blocks", num_failures == before, "worst error ratio " + num(worst));
}

template <typename T>
void run_all_tests(const std::string& type_name)
{
    std::cout << "\n=== " << type_name << " (eps = " << num(eps<T>()) << ") ===\n";
    test_known_factorizations<T>();
    test_random_matrices<T>();
    test_views<T>();
    test_triangular_solves<T>();
    test_matmul<T>();
}

}  // namespace

int main()
{
    std::cout << "Tests for lu_v1..lu_v4, lu_lapack, trsm_ll_v1/v2 and matmul_blocks\n"
              << "(a scaled residual passes if it is <= " << threshold << ")\n";
    run_all_tests<double>("double");
    run_all_tests<float>("float");

    std::cout << '\n' << (num_checks - num_failures) << " of " << num_checks << " checks passed: "
              << (num_failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << '\n';
    return num_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
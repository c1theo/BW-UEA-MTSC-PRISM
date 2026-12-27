/*
 * BW-UEA-MTSC-PRISM Native C++20/OpenMP Multivariate Time-Series Kernel
 *
 * Clean-room native C++20/OpenMP implementation of:
 *   1. uea_mv_multirocket_fit_biases_cpp / uea_mv_multirocket_transform_cpp:
 *      Exact 84 length-9 {-1, +2} cross-channel dilated kernels with deterministic
 *      channel-subset combinations (MiniRocketMultivariate / MultiRocket 4-Pooling:
 *      PPV, MPV, MIPV, LSPV), applied to Raw, First-Difference, and Log-FFT views.
 *   2. uea_dtw_d_matrix_cpp / uea_dtw_i_matrix_cpp:
 *      Exact Sakoe-Chiba Dependent (DTW_D) and Independent (DTW_I) multivariate DTW
 *      distance matrices for strictly fold-inside nested elastic prototypes.
 *   3. uea_class_min_dtw_d_cpp / uea_class_min_dtw_i_cpp / uea_class_min_ed_cpp:
 *      Exact UCR-Suite Euclidean upper-bound + early-abandoning class-min DTW_D,
 *      DTW_I, and Euclidean distances for canonical 1-NN baselines & nested features.
 *
 * Determinism Contract:
 *   Compiled with:
 *     g++ -O2 -msse2 -mfpmath=sse -fno-tree-vectorize -ffp-contract=off
 *         -fopenmp -shared -std=c++20 -Wall -Wextra -Werror
 *   All OpenMP loops use schedule(static) num_threads(8) with strictly independent
 *   output rows -> exact 0.00e+00 repeat-call determinism!
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define UEA_API extern "C" __declspec(dllexport)
#else
#define UEA_API extern "C"
#endif

namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

inline void build_84_kernels(int idx_pos[84][3]) {
    int k = 0;
    for (int a = 0; a < 9; ++a) {
        for (int b = a + 1; b < 9; ++b) {
            for (int c = b + 1; c < 9; ++c) {
                idx_pos[k][0] = a;
                idx_pos[k][1] = b;
                idx_pos[k][2] = c;
                ++k;
            }
        }
    }
}

/* Cross-channel multivariate dilated convolution over channel subset ch_list[0..n_ch-1] */
inline int convolve_mv_kernel(
    const double* sample_DL,
    int D,
    int L,
    const int* ch_list,
    int n_ch,
    int d,
    int pad,
    int i0,
    int i1,
    int i2,
    std::vector<double>& out_buf
) {
    const int span = 8 * d;
    const int n_out = L + 2 * pad - span;
    if (n_out <= 0 || n_ch <= 0) return 0;
    if (static_cast<int>(out_buf.size()) < n_out) out_buf.resize(n_out);
    for (int t = 0; t < n_out; ++t) out_buf[t] = 0.0;

    const double inv_sqrt_ch = 1.0 / std::sqrt(static_cast<double>(n_ch));
    for (int ci = 0; ci < n_ch; ++ci) {
        int ch = ch_list[ci];
        if (ch < 0 || ch >= D) continue;
        const double* x = sample_DL + static_cast<size_t>(ch) * L;
        for (int t = 0; t < n_out; ++t) {
            const int base = t - pad;
            double sum9 = 0.0;
            for (int m = 0; m < 9; ++m) {
                int idx = base + m * d;
                if (idx >= 0 && idx < L) sum9 += x[idx];
            }
            double pos3 = 0.0;
            int p0 = base + i0 * d;
            int p1 = base + i1 * d;
            int p2 = base + i2 * d;
            if (p0 >= 0 && p0 < L) pos3 += x[p0];
            if (p1 >= 0 && p1 < L) pos3 += x[p1];
            if (p2 >= 0 && p2 < L) pos3 += x[p2];
            out_buf[t] += (3.0 * pos3 - sum9) * inv_sqrt_ch;
        }
    }
    return n_out;
}

/* Dependent Multivariate Sakoe-Chiba DTW_D (shared warping path across all D channels) */
inline double dtw_dependent_sq(
    const double* a_DL,
    const double* b_DL,
    int D,
    int L,
    int band,
    double upper_bound,
    std::vector<double>& prev_row,
    std::vector<double>& curr_row
) {
    constexpr double kInf = 1e300;
    if (static_cast<int>(prev_row.size()) < L) {
        prev_row.assign(L, kInf);
        curr_row.assign(L, kInf);
    }
    for (int j = 0; j < L; ++j) prev_row[j] = kInf;

    auto pt_sq = [&](int t1, int t2) -> double {
        double s = 0.0;
        for (int d = 0; d < D; ++d) {
            double df = a_DL[static_cast<size_t>(d) * L + t1] - b_DL[static_cast<size_t>(d) * L + t2];
            s += df * df;
        }
        return s;
    };

    const int j_hi0 = std::min(L - 1, band);
    double acc = 0.0;
    for (int j = 0; j <= j_hi0; ++j) {
        acc += pt_sq(0, j);
        prev_row[j] = acc;
    }

    for (int i = 1; i < L; ++i) {
        int j_lo = std::max(0, i - band);
        int j_hi = std::min(L - 1, i + band);
        double row_min = kInf;
        if (j_lo > 0) curr_row[j_lo - 1] = kInf;

        for (int j = j_lo; j <= j_hi; ++j) {
            double cost = pt_sq(i, j);
            double m = prev_row[j];
            if (j > j_lo && curr_row[j - 1] < m) m = curr_row[j - 1];
            if (j > 0 && prev_row[j - 1] < m) m = prev_row[j - 1];
            double val = cost + m;
            curr_row[j] = val;
            if (val < row_min) row_min = val;
        }
        if (j_hi + 1 < L) curr_row[j_hi + 1] = kInf;
        if (row_min >= upper_bound) return kInf;
        prev_row.swap(curr_row);
    }
    return prev_row[L - 1];
}

/* Univariate Sakoe-Chiba DTW^2 for one channel (used inside DTW_I) */
inline double dtw_1d_sq(
    const double* a,
    const double* b,
    int L,
    int band,
    double upper_bound,
    std::vector<double>& prev_row,
    std::vector<double>& curr_row
) {
    constexpr double kInf = 1e300;
    if (static_cast<int>(prev_row.size()) < L) {
        prev_row.assign(L, kInf);
        curr_row.assign(L, kInf);
    }
    for (int j = 0; j < L; ++j) prev_row[j] = kInf;
    const int j_hi0 = std::min(L - 1, band);
    double acc = 0.0;
    for (int j = 0; j <= j_hi0; ++j) {
        double df = a[0] - b[j];
        acc += df * df;
        prev_row[j] = acc;
    }
    for (int i = 1; i < L; ++i) {
        int j_lo = std::max(0, i - band);
        int j_hi = std::min(L - 1, i + band);
        double row_min = kInf;
        if (j_lo > 0) curr_row[j_lo - 1] = kInf;
        for (int j = j_lo; j <= j_hi; ++j) {
            double df = a[i] - b[j];
            double m = prev_row[j];
            if (j > j_lo && curr_row[j - 1] < m) m = curr_row[j - 1];
            if (j > 0 && prev_row[j - 1] < m) m = prev_row[j - 1];
            double val = df * df + m;
            curr_row[j] = val;
            if (val < row_min) row_min = val;
        }
        if (j_hi + 1 < L) curr_row[j_hi + 1] = kInf;
        if (row_min >= upper_bound) return kInf;
        prev_row.swap(curr_row);
    }
    return prev_row[L - 1];
}

/* Independent Multivariate Sakoe-Chiba DTW_I: sum_d DTW_1d_sq(a_d, b_d) with early abandon */
inline double dtw_independent_sq(
    const double* a_DL,
    const double* b_DL,
    int D,
    int L,
    int band,
    double upper_bound,
    std::vector<double>& prev_row,
    std::vector<double>& curr_row
) {
    double total = 0.0;
    for (int d = 0; d < D; ++d) {
        double rem = upper_bound - total;
        if (rem <= 0.0) return 1e300;
        double c_sq = dtw_1d_sq(
            a_DL + static_cast<size_t>(d) * L,
            b_DL + static_cast<size_t>(d) * L,
            L, band, rem, prev_row, curr_row
        );
        if (c_sq >= rem) return 1e300;
        total += c_sq;
    }
    return total;
}

inline double ed_mv_sq(const double* a_DL, const double* b_DL, int DL, double upper_bound) {
    double s = 0.0;
    for (int k = 0; k < DL; ++k) {
        double df = a_DL[k] - b_DL[k];
        s += df * df;
        if (s >= upper_bound) return s;
    }
    return s;
}

}  // namespace

/* ============================================================================
 * 1a. Fit Multivariate Cross-Channel MultiRocket Channel Subsets & Biases
 *     Strictly on X_train [N, D, L]
 *     ch_offsets: [n_dil * 84 + 1], ch_indices: flat array of selected channels
 * ========================================================================== */
UEA_API void uea_mv_multirocket_fit_cpp(
    const double* X_train,
    int N,
    int D,
    int L,
    const int* dilations,
    int n_dil,
    int n_biases_per_kd,
    uint64_t seed,
    int* out_ch_counts,
    int* out_ch_flat,
    int max_ch_per_k,
    double* out_biases
) {
    if (N <= 0 || D <= 0 || L < 9 || n_dil <= 0 || n_biases_per_kd <= 0) return;
    int k_idx[84][3];
    build_84_kernels(k_idx);
    SplitMix64 rng(seed ? seed : 20261227ULL);

    std::vector<double> q_grid(n_biases_per_kd, 0.5);
    for (int b = 0; b < n_biases_per_kd; ++b) {
        q_grid[b] = 0.12 + 0.76 * (static_cast<double>(b) + 0.5) / static_cast<double>(n_biases_per_kd);
    }

    const int cap_ch = std::min(D, max_ch_per_k);
    std::vector<int> perm(D);
    for (int d = 0; d < D; ++d) perm[d] = d;
    std::vector<double> conv_buf;
    std::vector<double> sorted_buf;

    for (int di = 0; di < n_dil; ++di) {
        int d_dil = dilations[di];
        int pad = 4 * d_dil;
        for (int k = 0; k < 84; ++k) {
            int kd = di * 84 + k;
            /* Deterministic channel subset size in [1..cap_ch] */
            int n_ch = 1 + static_cast<int>(rng.next_u64() % static_cast<uint64_t>(cap_ch));
            /* Partial Fisher-Yates shuffle to pick n_ch distinct channels */
            for (int c = 0; c < n_ch; ++c) {
                int j = c + static_cast<int>(rng.next_u64() % static_cast<uint64_t>(D - c));
                std::swap(perm[c], perm[j]);
                out_ch_flat[kd * max_ch_per_k + c] = perm[c];
            }
            out_ch_counts[kd] = n_ch;

            int s_idx = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(N));
            const double* samp = X_train + static_cast<size_t>(s_idx) * D * L;
            int n_out = convolve_mv_kernel(
                samp, D, L, &out_ch_flat[kd * max_ch_per_k], n_ch,
                d_dil, pad, k_idx[k][0], k_idx[k][1], k_idx[k][2], conv_buf
            );
            if (n_out <= 0) {
                for (int b = 0; b < n_biases_per_kd; ++b) out_biases[kd * n_biases_per_kd + b] = 0.0;
                continue;
            }
            sorted_buf.assign(conv_buf.begin(), conv_buf.begin() + n_out);
            std::sort(sorted_buf.begin(), sorted_buf.end());
            for (int b = 0; b < n_biases_per_kd; ++b) {
                double pos = q_grid[b] * static_cast<double>(n_out - 1);
                int lo = static_cast<int>(std::floor(pos));
                int hi = static_cast<int>(std::ceil(pos));
                double frac = pos - static_cast<double>(lo);
                out_biases[kd * n_biases_per_kd + b] =
                    sorted_buf[lo] * (1.0 - frac) + sorted_buf[hi] * frac;
            }
        }
    }
}

/* ============================================================================
 * 1b. Transform Multivariate Series [N, D, L] -> [N, n_dil * 84 * n_biases * 4]
 * ========================================================================== */
UEA_API void uea_mv_multirocket_transform_cpp(
    const double* X,
    int N,
    int D,
    int L,
    const int* dilations,
    int n_dil,
    int n_biases_per_kd,
    const int* ch_counts,
    const int* ch_flat,
    int max_ch_per_k,
    const double* biases,
    double* out_feats
) {
    if (N <= 0 || D <= 0 || L < 9 || n_dil <= 0 || n_biases_per_kd <= 0) return;
    int k_idx[84][3];
    build_84_kernels(k_idx);
    const size_t n_feats = static_cast<size_t>(n_dil) * 84ULL * static_cast<size_t>(n_biases_per_kd) * 4ULL;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < N; ++i) {
        const double* samp = X + static_cast<size_t>(i) * D * L;
        double* row_out = out_feats + static_cast<size_t>(i) * n_feats;
        std::vector<double> conv_buf;
        size_t f_ptr = 0;

        for (int di = 0; di < n_dil; ++di) {
            int d_dil = dilations[di];
            int pad = 4 * d_dil;
            for (int k = 0; k < 84; ++k) {
                int kd = di * 84 + k;
                int n_ch = ch_counts[kd];
                int n_out = convolve_mv_kernel(
                    samp, D, L, &ch_flat[kd * max_ch_per_k], n_ch,
                    d_dil, pad, k_idx[k][0], k_idx[k][1], k_idx[k][2], conv_buf
                );
                const double inv_n = (n_out > 0) ? (1.0 / static_cast<double>(n_out)) : 0.0;
                const int b_off = kd * n_biases_per_kd;

                for (int bi = 0; bi < n_biases_per_kd; ++bi) {
                    double bias = biases[b_off + bi];
                    int pos_cnt = 0;
                    double pos_val_sum = 0.0;
                    double pos_idx_sum = 0.0;
                    int cur_run = 0;
                    int max_run = 0;
                    for (int t = 0; t < n_out; ++t) {
                        double v = conv_buf[t] - bias;
                        if (v > 0.0) {
                            ++pos_cnt;
                            pos_val_sum += v;
                            pos_idx_sum += static_cast<double>(t);
                            ++cur_run;
                            if (cur_run > max_run) max_run = cur_run;
                        } else {
                            cur_run = 0;
                        }
                    }
                    row_out[f_ptr++] = static_cast<double>(pos_cnt) * inv_n;
                    row_out[f_ptr++] = (pos_cnt > 0) ? (pos_val_sum / static_cast<double>(pos_cnt)) : 0.0;
                    row_out[f_ptr++] = (pos_cnt > 0) ? ((pos_idx_sum / static_cast<double>(pos_cnt)) * inv_n) : -0.5;
                    row_out[f_ptr++] = static_cast<double>(max_run) * inv_n;
                }
            }
        }
    }
}

/* ============================================================================
 * 2. Multivariate Prototype Distance Matrices: mode=0 -> DTW_D, mode=1 -> DTW_I
 * ========================================================================== */
UEA_API void uea_dtw_matrix_cpp(
    const double* X_q,
    int Nq,
    const double* X_ref,
    int Nr,
    int D,
    int L,
    int band,
    int mode,
    double* out_mat
) {
    if (Nq <= 0 || Nr <= 0 || D <= 0 || L <= 0) return;
    int eff_band = std::max(0, std::min(band, L - 1));
    const size_t DL = static_cast<size_t>(D) * L;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < Nq; ++i) {
        const double* a = X_q + static_cast<size_t>(i) * DL;
        std::vector<double> prev_row(L, 0.0);
        std::vector<double> curr_row(L, 0.0);
        for (int j = 0; j < Nr; ++j) {
            const double* b = X_ref + static_cast<size_t>(j) * DL;
            double d2 = (mode == 0)
                ? dtw_dependent_sq(a, b, D, L, eff_band, 1e299, prev_row, curr_row)
                : dtw_independent_sq(a, b, D, L, eff_band, 1e299, prev_row, curr_row);
            out_mat[static_cast<size_t>(i) * Nr + j] = std::sqrt(d2 > 0.0 ? d2 : 0.0);
        }
    }
}

/* ============================================================================
 * 3. Exact Class-Min Multivariate Distances [Nq, n_classes]
 *    mode=0: DTW_D (with ED upper-bound + early abandon)
 *    mode=1: DTW_I (with ED upper-bound + early abandon)
 *    mode=2: Euclidean ED
 * ========================================================================== */
UEA_API void uea_class_min_dist_cpp(
    const double* X_q,
    int Nq,
    const double* X_ref,
    const int* y_ref,
    int Nr,
    int D,
    int L,
    int n_classes,
    int band,
    int mode,
    int exclude_self,
    double* out_cls_dist
) {
    if (Nq <= 0 || Nr <= 0 || D <= 0 || L <= 0 || n_classes <= 0) return;
    int eff_band = std::max(0, std::min(band, L - 1));
    const size_t DL = static_cast<size_t>(D) * L;
    const int DL_int = D * L;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < Nq; ++i) {
        const double* q = X_q + static_cast<size_t>(i) * DL;
        double* row = out_cls_dist + static_cast<size_t>(i) * n_classes;
        for (int c = 0; c < n_classes; ++c) row[c] = 1e299;

        /* Pass 1: Exact Euclidean distance (exact upper bound for BOTH DTW_D & DTW_I!) */
        for (int j = 0; j < Nr; ++j) {
            if (exclude_self && j == i) continue;
            int cls = y_ref[j];
            if (cls < 0 || cls >= n_classes) continue;
            double best_c = row[cls];
            const double* r = X_ref + static_cast<size_t>(j) * DL;
            double d2 = ed_mv_sq(q, r, DL_int, best_c);
            if (d2 < best_c) row[cls] = d2;
        }

        if (mode == 0 || mode == 1) {
            std::vector<double> prev_row(L, 0.0);
            std::vector<double> curr_row(L, 0.0);
            for (int j = 0; j < Nr; ++j) {
                if (exclude_self && j == i) continue;
                int cls = y_ref[j];
                if (cls < 0 || cls >= n_classes) continue;
                double best_c = row[cls];
                const double* r = X_ref + static_cast<size_t>(j) * DL;

                /* Fast endpoint lower bound (LB_Kim multivariate) */
                double lb_end = 0.0;
                for (int d = 0; d < D; ++d) {
                    double df0 = q[static_cast<size_t>(d) * L] - r[static_cast<size_t>(d) * L];
                    double dfL = q[static_cast<size_t>(d) * L + (L - 1)] - r[static_cast<size_t>(d) * L + (L - 1)];
                    lb_end += df0 * df0 + dfL * dfL;
                }
                if (lb_end >= best_c) continue;

                double d2 = (mode == 0)
                    ? dtw_dependent_sq(q, r, D, L, eff_band, best_c, prev_row, curr_row)
                    : dtw_independent_sq(q, r, D, L, eff_band, best_c, prev_row, curr_row);
                if (d2 < best_c) row[cls] = d2;
            }
        }

        for (int c = 0; c < n_classes; ++c) {
            double v = row[c];
            row[c] = (v < 1e290) ? std::sqrt(v > 0.0 ? v : 0.0) : 1e6;
        }
    }
}

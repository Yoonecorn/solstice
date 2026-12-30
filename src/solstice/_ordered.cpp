// Ordered matrix and partition kernels. Each worker owns its output rows
// or columns. Do not enable fast math, reassociation, or fused multiply-add.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace {
namespace py = pybind11;

// Partition the output, not the sums. The calling thread participates,
// and no worker runs while Python is doing other work. Repeated products
// reuse the workers with a barrier between complete passes over the graph.
template <class Work> void parallel(int count, int threads, int passes, const Work& apply) {
    int size = std::min(count, threads);
    if (size <= 1) {
        for (int k = 0; k < passes; ++k)
            apply(0, count, k);
        return;
    }
    std::mutex lock;
    std::condition_variable changed;
    int generation = -1, done = 0;
    auto work = [&](int j) {
        // Start together. The width is final after thread creation returns.
        std::unique_lock<std::mutex> here(lock);
        changed.wait(here, [&]() { return generation >= 0; });
        int lo = (int)((size_t)j * count / size), hi = (int)((size_t)(j + 1) * count / size);
        for (int k = 0; k < passes; k++) {
            here.unlock();
            apply(lo, hi, k);
            if (k + 1 == passes)
                return;
            here.lock();
            if (++done == size) {
                done = 0;
                ++generation;
                changed.notify_all();
            } else
                changed.wait(here, [&]() { return generation > k; });
        }
    };
    std::vector<std::thread> crew;
    // Kernels called by the workers are non-throwing and allocate no scratch.
    crew.reserve(size - 1);
    {
        std::lock_guard<std::mutex> guard(lock);
        for (int j = 1; j < size; ++j) {
            try {
                crew.emplace_back(work, j);
            } catch (const std::system_error&) {
                size = j;
                break;
            }
        }
        generation = 0;
        changed.notify_all();
    }
    work(0);
    for (auto& worker : crew)
        worker.join();
}

// A row pointer for each gene band, including the right endpoint.
template <class Ptr, class Idx>
static void offsets(int n, int nb, const int* edge, const Ptr* ptr, const Idx* j, Ptr* cut, int threads) {
    parallel(n, threads, 1, [&](int lo, int hi, int) {
        for (int i = lo; i < hi; ++i) {
            Ptr a = ptr[i], b = ptr[i + 1];
            for (int p = 0; p < nb; ++p) {
                cut[(size_t)p * n + i] = a;
                if (p + 1 < nb)
                    a = static_cast<Ptr>(std::lower_bound(j + a, j + b, static_cast<Idx>(edge[p + 1])) - j);
            }
            cut[(size_t)nb * n + i] = b;
        }
    });
}

static inline void plus(double* y, const double* x, double a, int d) {
#pragma omp simd
    for (int k = 0; k < d; ++k)
        y[k] += a * x[k];
}

// Every row is summed across bands in the sorted order of the original row.
template <int D, class Ptr, class Idx>
static inline void action(const Idx* col, const double* v, Ptr a, Ptr b, const double* X, double* out) {
    double sum[D];
    for (int k = 0; k < D; ++k)
        sum[k] = out[k];
    for (Ptr p = a; p < b; ++p)
        plus(sum, X + (size_t)D * col[p], v[p], D);
    for (int k = 0; k < D; ++k)
        out[k] = sum[k];
}

template <class Ptr, class Idx>
static void forward(int n, int nb, int m, int d, const Ptr* cut, const Idx* col, const double* v, const int* rows,
                    const double* B, double* Y, int threads) {
    parallel(m, threads, 1, [&](int lo, int hi, int) {
        for (int t = 0; t < nb; ++t) {
            const Ptr* at = cut + (size_t)t * n;
            for (int i = lo; i < hi; ++i) {
                int row = rows[i];
                Ptr a = at[row], b = at[(size_t)row + n];
                if (a == b)
                    continue;
                double* out = Y + (size_t)i * d;
                switch (d) {
                case 32:
                    action<32>(col, v, a, b, B, out);
                    break;
                case 24:
                    action<24>(col, v, a, b, B, out);
                    break;
                case 8:
                    action<8>(col, v, a, b, B, out);
                    break;
                case 1:
                    action<1>(col, v, a, b, B, out);
                    break;
                default:
                    for (Ptr p = a; p < b; ++p)
                        plus(out, B + (size_t)d * col[p], v[p], d);
                }
            }
        }
    });
}

// Each band owns its output rows; each target visits all input rows in order.
template <class Ptr, class Idx>
static void adjoint(int n, int nb, int m, int d, const Ptr* cut, const Idx* col, const double* v, const int* rows,
                    const double* B, double* Y, int threads) {
    parallel(nb, threads, 1, [&](int lo, int hi, int) {
        for (int t = lo; t < hi; ++t) {
            const Ptr* at = cut + (size_t)t * n;
            for (int i = 0; i < m; ++i) {
                int row = rows[i];
                Ptr a = at[row], b = at[(size_t)row + n];
                const double* x = B + (size_t)i * d;
                for (Ptr p = a; p < b; ++p)
                    plus(Y + (size_t)d * col[p], x, v[p], d);
            }
        }
    });
}

template <class Ptr, class Idx>
static void columns(int n, const std::vector<int>& edge, int m, int lo, int hi, const Ptr* cut, const Idx* col,
                    const double* v, const int* rows, double* Y) {
    const auto first = std::upper_bound(edge.begin(), edge.end(), lo) - edge.begin() - 1;
    const auto last = std::lower_bound(edge.begin(), edge.end(), hi) - edge.begin();
    const Ptr* at = cut + (size_t)first * n;
    const Ptr* end = cut + (size_t)last * n;
    for (int i = 0; i < m; ++i) {
        Ptr a = at[rows[i]], b = end[rows[i]];
        const auto stop = std::lower_bound(col + a, col + b, static_cast<Idx>(hi));
        const auto start = std::lower_bound(col + a, stop, static_cast<Idx>(lo));
        double* y = Y + (size_t)i * (hi - lo);
        for (auto p = start; p < stop; ++p)
            y[*p - lo] = v[p - col];
    }
}

// The graph is immutable. Each pass consumes one whole buffer and writes the other.
template <class Real, int D, class Ptr, class Idx>
static inline void rowwalk(Ptr lo, Ptr hi, const Idx* col, const Real* v, const Real* X, Real* out) {
    Real reg[D] = {};
    for (Ptr p = lo; p < hi; ++p) {
        const Real* src = X + (size_t)D * col[p];
#pragma omp simd
        for (int k = 0; k < D; ++k)
            reg[k] += v[p] * src[k];
    }
    for (int k = 0; k < D; ++k)
        out[k] = reg[k];
}

template <class Real, class Ptr, class Idx>
void walk(int n, int d, int times, const Ptr* ptr, const Idx* j, const Real* v, const Real* A, Real* B, Real* C,
          int team) {
    parallel(n, team, times, [&](int begin, int end, int round) {
        Real* dst = ((times - round) & 1) ? B : C;
        const Real* src = round == 0 ? A : (dst == B ? C : B);
        for (int i = begin; i < end; ++i) {
            Real* y = dst + (size_t)i * d;
            Ptr lo = ptr[i], hi = ptr[i + 1];
            switch (d) {
            case 1:
                rowwalk<Real, 1>(lo, hi, j, v, src, y);
                break;
            case 2:
                rowwalk<Real, 2>(lo, hi, j, v, src, y);
                break;
            case 3:
                rowwalk<Real, 3>(lo, hi, j, v, src, y);
                break;
            case 4:
                rowwalk<Real, 4>(lo, hi, j, v, src, y);
                break;
            case 8:
                rowwalk<Real, 8>(lo, hi, j, v, src, y);
                break;
            case 16:
                rowwalk<Real, 16>(lo, hi, j, v, src, y);
                break;
            case 24:
                rowwalk<Real, 24>(lo, hi, j, v, src, y);
                break;
            case 25:
                rowwalk<Real, 25>(lo, hi, j, v, src, y);
                break;
            case 32:
                rowwalk<Real, 32>(lo, hi, j, v, src, y);
                break;
            default:
                std::fill(y, y + d, (Real)0);
                for (Ptr p = lo; p < hi; ++p) {
                    const Real* x = src + (size_t)d * j[p];
#pragma omp simd
                    for (int k = 0; k < d; ++k)
                        y[k] += v[p] * x[k];
                }
            }
        }
    });
}

// The Lance--Williams recurrence for Ward's minimum-variance criterion.
// When leaf indices tie, prefer the previous chain member, then lower index.
// Trees are sorted by height only after all reciprocal pairs have merged.
static int graph_ward(int n, int d, const double* X, double* W, double* tree) {
    if (n < 2)
        return 0;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> P((size_t)n * d);
    std::vector<int> stack(n + 1), order(n - 1), root(2 * n - 1), a(n - 1), b(n - 1), count(2 * n - 1, 1);
    std::vector<double> size(n, 1.), height(n - 1);
    for (int i = 0; i < n; i++)
        for (int l = 0; l < d; l++)
            P[(size_t)l * n + i] = X[(size_t)i * d + l];
    std::vector<double*> reg(n);
    constexpr int width = 128;
    for (int i = 0; i < n; i++) {
        // Store each pair once, including the (infinite) diagonal.
        // Element (i,j) with i<=j is at i (2n-i-1) / 2 + j.
        double* w = reg[i] = W + ((size_t)i * (2 * n - i - 1) / 2);
        w[i] = inf;
        for (int lo = i + 1; lo < n; lo += width) {
            int k = std::min(width, n - lo);
            alignas(64) double z[width] = {};
            for (int l = 0; l < d; l++) {
                const double x = X[(size_t)i * d + l];
                const double* p = P.data() + (size_t)l * n + lo;
#pragma omp simd
                for (int j = 0; j < k; j++) {
                    double y = p[j] - x;
                    z[j] += y * y;
                }
            }
#pragma omp simd
            for (int j = 0; j < k; j++)
                w[lo + j] = std::sqrt(z[j]);
        }
    }
    std::vector<int> live(n);
    std::iota(live.begin(), live.end(), 0);
    auto at = [&](int x, int y) -> double& { return reg[std::min(x, y)][std::max(x, y)]; };
    int used = 0;
    for (int iter = 0; iter < n - 1; iter++) {
        if (!used)
            stack[used++] = live.front();
        int x, y;
        double h;
        for (;;) {
            x = stack[used - 1];
            y = used > 1 ? stack[used - 2] : x;
            h = at(x, y);
            for (int i : live) {
                double v = at(x, i);
                if (v < h) {
                    y = i;
                    h = v;
                }
            }
            if (!std::isfinite(h) || used > n)
                return 1;
            if (used > 1 && y == stack[used - 2]) {
                used -= 2;
                break;
            }
            stack[used++] = y;
        }
        if (x > y)
            std::swap(x, y);
        if (x == y)
            return 2;
        a[iter] = x;
        b[iter] = y;
        height[iter] = h;
        const double nx = size[x], ny = size[y], both = nx + ny;
        size[y] = both;
        live.erase(std::lower_bound(live.begin(), live.end(), x));
        for (int i : live)
            if (i != y) {
                const double m = size[i], q = 1. / (both + m), dx = at(x, i), dy = at(y, i);
                at(y, i) = std::sqrt((m + nx) * q * dx * dx + (m + ny) * q * dy * dy - m * q * h * h);
            }
    }
    // Roundoff can reverse almost equal parent and child heights. Replay
    // the unions in the *reported* order: their observed sizes need not
    // be those of the earlier nearest-neighbour chain.
    std::iota(order.begin(), order.end(), 0);
    std::iota(root.begin(), root.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int j, int k) { return height[j] < height[k]; });
    auto find = [&](int x) {
        while (root[x] != x) {
            root[x] = root[root[x]];
            x = root[x];
        }
        return x;
    };
    for (int i = 0; i < n - 1; i++) {
        const int v = order[i], x = find(a[v]), y = find(b[v]);
        tree[4 * i] = std::min(x, y);
        tree[4 * i + 1] = std::max(x, y);
        tree[4 * i + 2] = height[v];
        tree[4 * i + 3] = count[n + i] = count[x] + count[y];
        root[x] = root[y] = n + i;
    }
    return 0;
}

// Lloyd iterations. On a comparison too close to certify, the caller replays
// the same iterations using the reference matrix operations. Centres keep the
// numerical order of the points in both computations.
static int lloyd(int n, int d, int k, const double* X, double* C, int64_t* previous, int limit, int drop,
                 double fraction) {
    int width = k;
    const double eps = std::numeric_limits<double>::epsilon();
    const double bound = (2. * d + 6) * eps / (1. - (2. * d + 6) * eps);
    const double inf = std::numeric_limits<double>::infinity();
    double window = 0;
    std::vector<double> norms(n), hi(n, inf), lo(n), steps(k), c2(k), S((size_t)d * k), extent(n);
    std::vector<int64_t> next(n);
    std::vector<int> size(k), which(k), pending(n);
    for (int i = 0; i < n; i++) {
        double s = 0.e0, e = 0.e0;
        for (int l = 0; l < d; l++) {
            double v = X[(size_t)i * d + l];
            if (!std::isfinite(v))
                return -1;
            s += v * v;
            e = std::max(e, std::fabs(v));
        }
        if (!std::isfinite(s))
            return -1;
        norms[i] = s;
        extent[i] = e;
        previous[i] = -1;
    }
    constexpr int block = 64;
    std::vector<double> values((size_t)block * d);
    for (int it = 0; it < limit; it++) {
        double mag = 0.;
        for (int j = 0; j < width; j++) {
            double sq = 0.;
            for (int h = 0; h < d; h++) {
                double v = C[(size_t)j * d + h];
                if (!std::isfinite(v))
                    return -1;
                sq += v * v;
                mag = std::max(mag, std::abs(v));
            }
            if (!std::isfinite(sq))
                return -1;
            c2[j] = sq;
        }
        int nactive = 0;
        for (int i = 0; i < n; i++) {
            double e = bound * d * (extent[i] + mag) * (extent[i] + mag) + std::numeric_limits<double>::min();
            if (!std::isfinite(e))
                return -1;
            if (it > 0) {
                hi[i] = (hi[i] + steps[previous[i]]) * (1. + eps);
                lo[i] = std::max(0., (lo[i] - window) * (1. - eps));
                if (lo[i] * lo[i] - hi[i] * hi[i] > 4 * e) {
                    next[i] = previous[i];
                    continue;
                }
            }
            pending[nactive++] = i;
        }
        for (int64_t b = 0; b < nactive; b += block) {
            int m = std::min(block, nactive - (int)b);
            alignas(64) double best[block], second[block], score[block];
            alignas(64) int label[block];
            for (int p = 0; p < m; p++) {
                int i = pending[b + p];
                const double* f = X + (size_t)i * d;
                for (int h = 0; h < d; h++)
                    values[(size_t)h * block + p] = f[h];
                best[p] = second[p] = inf;
                label[p] = -1;
            }
            for (int j = 0; j < width; j++) {
                const double* center = C + (size_t)d * j;
                std::fill(score, score + m, 0.);
                for (int h = 0; h < d; h++) {
                    auto y = values.data() + (size_t)block * h;
#pragma omp simd
                    for (int p = 0; p < m; p++)
                        score[p] += y[p] * center[h];
                }
                const double vv = c2[j];
#pragma omp simd
                for (int p = 0; p < m; p++) {
                    double z = vv - 2. * score[p];
                    label[p] = z < best[p] ? j : label[p];
                    second[p] = std::min(second[p], std::max(best[p], z));
                    best[p] = std::min(best[p], z);
                }
            }
            for (int p = 0; p < m; p++) {
                int i = pending[b + p];
                double e = bound * d * (extent[i] + mag) * (extent[i] + mag) + std::numeric_limits<double>::min();
                if (!(second[p] - best[p] > 4 * e) || label[p] < 0 || !std::isfinite(best[p]))
                    return -2;
                hi[i] = std::sqrt(std::max(0., norms[i] + best[p] + 2 * e)) * (1. + eps);
                lo[i] = std::sqrt(std::max(0., norms[i] + second[p] - 2 * e)) * (1. - eps);
                next[i] = label[p];
            }
        }
        std::fill(size.begin(), size.begin() + width, 0);
        for (auto j : next)
            size[j]++;
        int newwidth = 0;
        for (int j = 0; j < width; j++) {
            which[j] = newwidth;
            if (size[j] || !drop)
                newwidth++;
        }
        int changed = 0;
        for (int i = 0; i < n; i++) {
            int v = which[next[i]];
            changed += v != previous[i];
            previous[i] = v;
        }
        if (it > 0 && changed <= fraction * n)
            return width;
        if (drop && it + 1 == limit)
            return newwidth;
        std::fill(S.begin(), S.begin() + (size_t)width * d, 0.);
        for (int i = 0; i < n; i++) {
            double* to = S.data() + (size_t)next[i] * d;
            const double* from = X + (size_t)i * d;
#pragma omp simd
            for (int h = 0; h < d; h++)
                to[h] += from[h];
        }
        window = 0.;
        for (int j = 0; j < width; j++) {
            int v = which[j], m = size[j];
            if (!m && drop)
                continue;
            double sq = 0.;
            for (int h = 0; h < d; h++) {
                double was = C[(size_t)j * d + h], now = m ? S[(size_t)j * d + h] / m : was;
                C[(size_t)v * d + h] = now;
                sq += (was - now) * (was - now);
            }
            steps[v] = std::sqrt(sq) * (1. + bound) + std::numeric_limits<double>::min();
            window = std::max(window, steps[v]);
        }
        width = newwidth;
    }
    return width;
}

static inline double squared_delta(const double* x, const double* y, int d) {
    if (d > 128) {
        const int h = (d / 16) * 8;
        return squared_delta(x, y, h) + squared_delta(x + h, y + h, d - h);
    }
    // Pairwise scalar reduction in blocks of eight.
    double tmp[8] = {};
    int h = 0;
    double out = 0.;
    for (; h + 8 <= d; h += 8)
        for (int a = 0; a < 8; a++) {
            double z = x[h + a] - y[h + a];
            tmp[a] += z * z;
        }
    out = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; h < d; h++) {
        double z = x[h] - y[h];
        out += z * z;
    }
    return out;
}

static void price_merges(int n, int d, double* X, double* w, double* out) {
    std::vector<double> C((size_t)n * n);
    auto update = [&](int i, int j) {
        double p = w[i] * w[j] / (w[i] + w[j]);
        C[(size_t)std::min(i, j) * n + std::max(i, j)] = p * squared_delta(X + (size_t)i * d, X + (size_t)j * d, d);
    };
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            update(i, j);
    for (int level = n - 2; level >= 0; level--) {
        int a = 0, b = 0;
        double chosen = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; i++)
            if (w[i] > 0.)
                for (int j = i + 1; j < n; j++)
                    if (w[j] > 0. && C[(size_t)i * n + j] < chosen) {
                        a = i;
                        b = j;
                        chosen = C[(size_t)i * n + j];
                    }
        out[level] = chosen;
        for (int h = 0; h < d; h++)
            X[(size_t)a * d + h] = (w[a] * X[(size_t)a * d + h] + w[b] * X[(size_t)b * d + h]) / (w[a] + w[b]);
        w[a] += w[b];
        w[b] = 0.;
        for (int i = 0; i < n; i++)
            if (i != a && w[i] > 0.)
                update(a, i);
    }
}

// Sum contiguous rows in the same binary tree as NumPy. The base case sums
// lanes eight apart and then the suffix. Internal nodes split on an 8-boundary.
template <class Acc, class T> static inline Acc row_sum(const T* x, int n) {
    if (n > 128) {
        int h = (n / 16) * 8;
        return row_sum<Acc>(x, h) + row_sum<Acc>(x + h, n - h);
    }
    Acc a[8] = {}, v = 0;
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (int h = 0; h < 8; h++)
            a[h] += x[j + h];
    v = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (; j < n; j++)
        v += x[j];
    return v;
}

// Two local moments visit the same ordered edges. Compute both in one pass,
// without writing the permuted observations or either moment to main memory.
static void patch(int n, int d, int reps, const int* indptr, const float* val, const int* orders, const float* x,
                  const float* noise, const float* w, float cut, double* out) {
    constexpr int width = 64;
    std::vector<float> scores(d);
    for (int pass = 0; pass < reps; pass++) {
        const int* from = orders + (size_t)pass * (size_t)indptr[n];
        for (int i = 0; i < n; i++) {
            float weight = w[i];
            for (int64_t lo = 0; lo < d; lo += width) {
                const int k = std::min(width, d - (int)lo);
                alignas(64) float u[width] = {}, v[width] = {};
                for (int p = indptr[i]; p < indptr[i + 1]; p++) {
                    const float* y = x + (size_t)d * from[p] + lo;
                    float a = val[p];
#pragma omp simd
                    for (int h = 0; h < k; h++) {
                        float z = y[h];
                        u[h] += a * z;
                        v[h] += a * (z * z);
                    }
                }
#pragma omp simd
                for (int h = 0; h < k; h++) {
                    float s = u[h] * u[h];
                    float var = std::max((v[h] - s), noise[h + lo]) * weight;
                    scores[h + lo] = std::max(s / std::max(var, 1.e-30f) - cut, 0.f);
                }
            }
            out[(size_t)pass * n + i] += row_sum<double>(scores.data(), d);
        }
    }
}

template <class T> static inline T arrange(int n, int w, T* a, const T* previous, T beta) {
    for (int i = 0; i < n; i++) {
        T m = -std::numeric_limits<T>::infinity();
        T* x = a + (size_t)i * w;
        if (previous) {
            const T* z = previous + (size_t)i * w;
#pragma omp simd reduction(max : m)
            for (int j = 0; j < w; j++) {
                x[j] += beta * z[j];
                m = std::max(m, x[j]);
            }
        } else
            for (int j = 0; j < w; j++)
                m = std::max(m, x[j]);
        for (int j = 0; j < w; j++)
            x[j] -= m;
    }
    return 0.;
}

template <class T> static inline T normalize(int n, int w, T* a, const T* previous) {
    T change = 0.;
    for (int i = 0; i < n; i++) {
        T* x = a + (size_t)i * w;
        const T z = row_sum<T>(x, w);
        if (previous) {
            const T* old = previous + (size_t)i * w;
#pragma omp simd reduction(max : change)
            for (int j = 0; j < w; j++) {
                x[j] /= z;
                change = std::max(change, std::abs(x[j] - old[j]));
            }
        } else
            for (int j = 0; j < w; j++)
                x[j] /= z;
    }
    return change;
}

// Sorted cumulative cuts are updated on a line until tied or out of steps.
static int split_line(int n, int k, const double* x, int64_t* cut, int turns) {
    std::vector<double> F(n + 1), m(k);
    std::vector<int64_t> next(k + 1);
    next[0] = 0;
    for (int i = 0; i < n; i++)
        F[i + 1] = F[i] + x[i];
    for (int turn = 0; turn < turns; turn++) {
        for (int j = 0; j < k; j++)
            m[j] = (F[cut[j + 1]] - F[cut[j]]) / (cut[j + 1] - cut[j]);
        int b = 0;
        for (int j = 1; j < k; j++) {
            int cell = (int)(std::lower_bound(x, x + n, .5 * (m[j] + m[j - 1])) - x);
            if (cell != next[b])
                next[++b] = cell;
        }
        if (next[b] != n)
            next[++b] = n;
        if (!std::is_sorted(next.begin(), next.begin() + b + 1)) {
            std::sort(next.begin(), next.begin() + b + 1);
            b = (int)(std::unique(next.begin(), next.begin() + b + 1) - next.begin()) - 1;
        }
        if (b == k && std::equal(next.begin(), next.begin() + b + 1, cut))
            break;
        std::copy(next.begin(), next.begin() + b + 1, cut);
        k = b;
    }
    return k + 1;
}

static void descend(int n, int k, const double* tree, int64_t* lab) {
    std::vector<int> parent(2 * n - 1), id(2 * n - 1, -1);
    std::iota(parent.begin(), parent.end(), 0);
    for (int i = 0; i < n - k; i++)
        parent[(int)tree[4 * i]] = parent[(int)tree[4 * i + 1]] = n + i;
    for (int i = 2 * n - 2; i >= 0; i--)
        parent[i] = parent[parent[i]];
    for (int i = 0; i < n; i++)
        id[parent[i]] = 0;
    int width = 0;
    for (int i = 0; i < 2 * n - 1; i++)
        if (id[i] >= 0)
            id[i] = width++;
    for (int i = 0; i < n; i++)
        lab[i] = id[parent[i]];
}

// For one row at a time, Y=G S and Z=(G G) S. Every output gene sees
// the same products in row order as it would see with explicit sparse matrices.
template <class T, class PtrX, class IdxX, class PtrG, class IdxG, class PtrP, class IdxP>
static inline void rowsums(int lo, int hi, int g, const PtrX* ptr, const IdxX* col, const T* x, const PtrG* p,
                           const IdxG* a, const double* u, const PtrP* q, const IdxP* b, const double* v, double* result) {
    std::vector<double> y(g), z(g);
    std::vector<int> used(g), active(g, -1);
    double *s0 = result, *s1 = result + g, *s2 = result + 2 * (size_t)g, *s3 = result + 3 * (size_t)g;
    for (int i = lo; i < hi; i++) {
        int count = 0;
        for (PtrG h = p[i]; h < p[i + 1]; h++) {
            int row = static_cast<int>(a[h]);
            double weight = u[h];
            for (PtrX j = ptr[row]; j < ptr[row + 1]; j++) {
                int k = static_cast<int>(col[j]);
                if (active[k] != i) {
                    active[k] = i;
                    used[count++] = k;
                    y[k] = 0.;
                    z[k] = 0.;
                }
                y[k] += weight * x[j];
            }
        }
        for (PtrP h = q[i - lo]; h < q[i + 1 - lo]; h++) {
            int row = static_cast<int>(b[h]);
            double weight = v[h];
            for (PtrX j = ptr[row]; j < ptr[row + 1]; j++) {
                int k = static_cast<int>(col[j]);
                if (active[k] == i)
                    z[k] += weight * x[j];
            }
        }
        for (PtrX j = ptr[i]; j < ptr[i + 1]; j++) {
            int k = static_cast<int>(col[j]);
            double e = x[j];
            s0[k] += e * e;
            if (active[k] == i)
                s1[k] += e * y[k];
        }
        for (int j = 0; j < count; j++) {
            int k = used[j];
            s2[k] += y[k] * y[k];
            s3[k] += y[k] * z[k];
        }
    }
}

// Buffer checks and ownership stay on the Python side of the GIL release.
// The kernels receive only dense, native-endian, aligned arrays. They never
// mutate an argument owned by a caller. CSR inputs must remain immutable for
// the lifetime of an operator, including any concurrent reads by worker threads.
template <class T> using Array = py::array_t<T, py::array::c_style>;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}

template <class T> int length(const Array<T>& x, int rank, int axis = 0) {
    require(x.ndim() == rank, "unexpected number of array dimensions");
    require(x.shape(axis) < std::numeric_limits<int>::max(), "axis overflows a local index");
    require(reinterpret_cast<uintptr_t>(x.data()) % alignof(T) == 0, "unaligned array");
    return static_cast<int>(x.shape(axis));
}

template <class T> int64_t length64(const Array<T>& x, int rank, int axis = 0) {
    require(x.ndim() == rank, "unexpected number of array dimensions");
    require(reinterpret_cast<uintptr_t>(x.data()) % alignof(T) == 0, "unaligned array");
    return static_cast<int64_t>(x.shape(axis));
}

template <class Idx> void in_range(const Array<Idx>& rows, int n) {
    for (py::ssize_t i = 0; i < rows.size(); i++)
        require(0 <= rows.data()[i] && rows.data()[i] < n, "index outside its matrix");
}

template <class T, class Ptr = int32_t, class Idx = int32_t> struct Rows {
    Array<Ptr> ptr;
    Array<Idx> col;
    Array<T> value;
    int n, g;
    int64_t nnz;

    explicit Rows(const py::object& A, bool canonical = false)
        : ptr(A.attr("indptr").cast<Array<Ptr>>()), col(A.attr("indices").cast<Array<Idx>>()),
          value(A.attr("data").cast<Array<T>>()) {
        require(A.attr("format").cast<std::string>() == "csr", "expected a CSR");
        auto shape = A.attr("shape").cast<py::tuple>();
        n = shape[0].cast<int>();
        g = shape[1].cast<int>();
        require(n > 0 && g > 0 && length(ptr, 1) - 1 == n, "invalid row count");
        nnz = length64(value, 1);
        const auto* p = ptr.data();
        const auto* c = col.data();
        require(length64(col, 1) == nnz && p[0] == 0 && static_cast<int64_t>(p[n]) == nnz, "invalid CSR storage");
        for (int i = 0; i < n; i++)
            require(p[i] <= p[i + 1], "non-monotone CSR pointers");
        in_range(col, g);
        if (canonical)
            for (int i = 0; i < n; i++)
                for (Ptr k = p[i]; k + 1 < p[i + 1]; k++)
                    require(c[k] < c[k + 1], "ordered products need strictly increasing column indices");
    }
};

template <class Ptr = int32_t, class Idx = int32_t> struct BandsT : Rows<double, Ptr, Idx> {
    using Base = Rows<double, Ptr, Idx>;
    using Base::ptr;
    using Base::col;
    using Base::value;
    using Base::n;
    using Base::g;
    using Base::nnz;
    int nb;
    std::vector<int> edge;
    std::vector<Ptr> cut;

    BandsT(const py::object& A, int w, int team) : Base(A, true) {
        require(w > 0 && team > 0, "expected positive band width and team size");
        nb = 1 + (g - 1) / w;
        require(nb < std::numeric_limits<int>::max(), "too many bands");
        // An immutable bytes object can back both the Python CSR and these
        // slices. Store a private copy when an external caller owns the index.
        if (!py::isinstance<py::bytes>(col.base()))
            col = Array<Idx>(col.size(), col.data());
        py::gil_scoped_release unlocked;
        // The canonical order sorts genes by expression. Split cumulative
        // nonzeros, not gene ids, so the densest bands do not serialize the
        // transpose. Never split one column between two threads.
        edge.resize(nb + 1);
        edge.front() = 0;
        edge.back() = g;
        if (nb > 1) {
            std::vector<int64_t> prefix((size_t)g + 1, 0);
            for (int64_t i = 0; i < nnz; i++)
                ++prefix[col.data()[i] + 1];
            std::partial_sum(prefix.begin(), prefix.end(), prefix.begin());
            for (int t = 1; t < nb; t++) {
                int64_t stop = (int64_t)(((double)t * (double)nnz) / nb);
                if (nnz <= (std::numeric_limits<int64_t>::max() / std::max(nb, 1)))
                    stop = ((int64_t)t * nnz) / nb;
                auto at = std::lower_bound(prefix.begin(), prefix.end(), stop);
                edge[t] = std::min(g - nb + t, std::max(edge[t - 1] + 1, (int)(at - prefix.begin())));
            }
        }
        cut.resize((size_t)n * (nb + 1));
        offsets(n, nb, edge.data(), ptr.data(), col.data(), cut.data(), team);
    }

    template <class QPtr, class QIdx>
    Array<double> variation_impl(const Rows<double, QPtr, QIdx>& Q, const Array<double>& inv,
                                 const Array<double>& degree, int team) const {
        require(Q.n == n && Q.g == n && length(inv, 1) == n && length(degree, 1) == n && team > 0,
                "invalid local-rate dimensions");
        Array<double> result({2, g});
        {
            py::gil_scoped_release unlocked;
            double* row = result.mutable_data();
            std::fill_n(row, result.size(), 0.);
            double* cross = row + g;
            std::vector<double> value_here(g);
            std::vector<int> active(g, -1);
            auto* j = col.data();
            auto* x = value.data();
            auto* rate = inv.data();
            auto* p = Q.ptr.data();
            auto* neighbour = Q.col.data();
            auto* w = Q.value.data();
            auto* d = degree.data();
            parallel(nb, team, 1, [&](int lo, int hi, int) {
                for (int t = lo; t < hi; t++) {
                    const Ptr* at = cut.data() + (size_t)t * n;
                    for (int i = 0; i < n; i++) {
                        Ptr a = at[i], b = at[(size_t)n + i];
                        if (a == b)
                            continue;
                        for (Ptr v = a; v < b; v++) {
                            int k = static_cast<int>(j[v]);
                            double r = x[v] * rate[i];
                            row[k] += d[i] * (r * r);
                            active[k] = i;
                            value_here[k] = 0.;
                        }
                        for (QPtr q = p[i]; q < p[i + 1]; q++) {
                            int other = static_cast<int>(neighbour[q]);
                            for (Ptr r = at[other]; r < at[(size_t)n + other]; r++) {
                                int k = static_cast<int>(j[r]);
                                if (active[k] == i)
                                    value_here[k] += w[q] * (x[r] * rate[other]);
                            }
                        }
                        for (Ptr v = a; v < b; v++)
                            cross[j[v]] += (x[v] * rate[i]) * value_here[j[v]];
                    }
                }
            });
        }
        return result;
    }

    Array<double> variation(const py::object& A, const Array<double>& inv, const Array<double>& degree,
                            int team) const {
        auto pt_dt = A.attr("indptr").attr("dtype").attr("itemsize").cast<int>();
        auto ix_dt = A.attr("indices").attr("dtype").attr("itemsize").cast<int>();
        if (pt_dt == 4 && ix_dt == 4)
            return variation_impl(Rows<double, int32_t, int32_t>(A), inv, degree, team);
        if (pt_dt == 8 && ix_dt == 4)
            return variation_impl(Rows<double, int64_t, int32_t>(A), inv, degree, team);
        return variation_impl(Rows<double, int64_t, int64_t>(A), inv, degree, team);
    }

    Array<double> product(const Array<int>& rows, const Array<double>& B, bool transposed, int team) const {
        int m = length(rows, 1), d = length(B, 2, 1);
        in_range(rows, n);
        require(team > 0 && B.shape(0) == (transposed ? m : g), "product dimensions do not agree");
        Array<double> out({transposed ? g : m, d});
        {
            py::gil_scoped_release unlocked;
            auto* y = out.mutable_data();
            std::fill_n(y, out.size(), 0.);
            if (m && d) {
                if (transposed)
                    adjoint(n, nb, m, d, cut.data(), col.data(), value.data(), rows.data(), B.data(), y, team);
                else
                    forward(n, nb, m, d, cut.data(), col.data(), value.data(), rows.data(), B.data(), y, team);
            }
        }
        return out;
    }

    Array<double> tile(const Array<int>& rows, int a, int b) const {
        int m = length(rows, 1);
        in_range(rows, n);
        require(0 <= a && a <= b && b <= g, "invalid column range");
        Array<double> out({m, b - a});
        {
            py::gil_scoped_release unlocked;
            auto* y = out.mutable_data();
            std::fill_n(y, out.size(), 0.);
            if (m && b > a)
                columns(n, edge, m, a, b, cut.data(), col.data(), value.data(), rows.data(), y);
        }
        return out;
    }
};

using Bands = BandsT<int32_t, int32_t>;
using Bands64_32 = BandsT<int64_t, int32_t>;
using Bands64 = BandsT<int64_t, int64_t>;

template <class T, class PtrX = int32_t, class IdxX = int32_t, class PtrG = int32_t, class IdxG = int32_t>
struct FormsT {
    Rows<T, PtrX, IdxX> X;
    Rows<double, PtrG, IdxG> G;
    FormsT(const py::object& A, const py::object& B) : X(A, true), G(B) {
        require(G.n == G.g && G.n == X.n, "graph and data differ in size");
        X.ptr = Array<PtrX>(X.ptr.size(), X.ptr.data());
        X.col = Array<IdxX>(X.col.size(), X.col.data());
        G.ptr = Array<PtrG>(G.ptr.size(), G.ptr.data());
        G.col = Array<IdxG>(G.col.size(), G.col.data());
    }
    template <class PtrP, class IdxP>
    Array<double> sum_impl(int start, const Rows<double, PtrP, IdxP>& P) const {
        require(start >= 0 && start <= X.n - P.n && P.g == X.n, "invalid row span in second-hop graph");
        Array<double> out({4, X.g});
        {
            py::gil_scoped_release unlocked;
            auto* y = out.mutable_data();
            std::fill_n(y, out.size(), 0.);
            rowsums(start, start + P.n, X.g, X.ptr.data(), X.col.data(), X.value.data(), G.ptr.data(), G.col.data(),
                    G.value.data(), P.ptr.data(), P.col.data(), P.value.data(), y);
        }
        return out;
    }
    Array<double> sum(int start, const py::object& A) const {
        auto pt_dt = A.attr("indptr").attr("dtype").attr("itemsize").cast<int>();
        auto ix_dt = A.attr("indices").attr("dtype").attr("itemsize").cast<int>();
        if (pt_dt == 4 && ix_dt == 4)
            return sum_impl(start, Rows<double, int32_t, int32_t>(A));
        if (pt_dt == 8 && ix_dt == 4)
            return sum_impl(start, Rows<double, int64_t, int32_t>(A));
        return sum_impl(start, Rows<double, int64_t, int64_t>(A));
    }
};

template <class T> using Forms = FormsT<T, int32_t, int32_t, int32_t, int32_t>;

template <class T, class Ptr = int32_t, class Idx = int32_t>
Array<T> propagate(const py::object& matrix, const Array<T>& X, int turns, int team) {
    Rows<T, Ptr, Idx> G(matrix);
    int n = length(X, 2), d = length(X, 2, 1);
    require(turns > 0 && team > 0 && G.n == n && G.g == n, "invalid walk dimensions");
    Array<T> out({n, d});
    Array<T> scratch({turns > 1 ? n : 0, d});
    if (d) {
        py::gil_scoped_release unlocked;
        walk(n, d, turns, G.ptr.data(), G.col.data(), G.value.data(), X.data(), out.mutable_data(),
             scratch.mutable_data(), team);
    }
    return out;
}

static Array<double> linkage(const Array<double>& X) {
    int n = length(X, 2), d = length(X, 2, 1);
    require(n > 1 && n <= std::numeric_limits<int>::max() / 4 && d > 0, "invalid Ward dimensions");
    Array<double> tree({n - 1, 4});
    {
        py::gil_scoped_release unlocked;
        std::unique_ptr<double[]> work(new double[(size_t)n * (n + 1) / 2]);
        if (graph_ward(n, d, X.data(), work.get(), tree.mutable_data()))
            throw std::overflow_error("non-finite Ward distance");
    }
    return tree;
}

static py::object assign(const Array<double>& X, const Array<double>& C, int turns, bool drop, double fraction) {
    int n = length(X, 2), d = length(X, 2, 1), k = length(C, 2);
    require(n > 0 && k > 0 && d > 0 && d == C.shape(1) && turns > 0, "invalid centroid dimensions");
    Array<int64_t> labels(n);
    Array<double> centres({k, d});
    int ok;
    {
        py::gil_scoped_release unlocked;
        std::copy_n(C.data(), C.size(), centres.mutable_data());
        ok = lloyd(n, d, k, X.data(), centres.mutable_data(), labels.mutable_data(), turns, drop, fraction);
    }
    if (ok < 0)
        return py::none();
    // The dropping form asks only for labels. Others keep every centre.
    return py::make_tuple(labels, centres);
}

static Array<double> gains(const Array<double>& X, const Array<double>& mass) {
    int n = length(X, 2), d = length(X, 2, 1);
    require(n > 0 && d > 0 && length(mass, 1) == n, "incompatible Ward inputs");
    for (int i = 0; i < n; i++)
        require(mass.data()[i] > 0, "expected positive masses");
    Array<double> y(n - 1);
    {
        py::gil_scoped_release unlocked;
        std::vector<double> a(X.data(), X.data() + X.size());
        std::vector<double> m(mass.data(), mass.data() + n);
        price_merges(n, d, a.data(), m.data(), y.mutable_data());
    }
    return y;
}

static Array<int64_t> branches(const Array<double>& tree, int k) {
    const int n = length(tree, 2) + 1;
    require(k > 0 && tree.shape(1) == 4 && n <= std::numeric_limits<int>::max() / 4, "malformed tree");
    Array<int64_t> labels(n);
    {
        py::gil_scoped_release unlocked;
        for (int i = 0; i < n - 1; i++)
            for (int j = 0; j < 2; j++) {
                const double child = tree.data()[4 * i + j];
                require(child >= 0 && child < n + i && std::floor(child) == child, "invalid tree child");
            }
        descend(n, std::min(k, n), tree.data(), labels.mutable_data());
    }
    return labels;
}

static Array<int64_t> line(const Array<double>& X, const Array<int64_t>& cuts, int turns) {
    int n = length(X, 1), m = length(cuts, 1);
    const auto* c = cuts.data();
    require(n > 0 && m >= 2 && c[0] == 0 && c[m - 1] == n, "invalid endpoints");
    for (int i = 1; i < m; i++)
        require(c[i] > c[i - 1], "cuts must be increasing");
    std::vector<int64_t> index(c, c + m);
    {
        py::gil_scoped_release unlocked;
        m = split_line(n, m - 1, X.data(), index.data(), turns);
    }
    return Array<int64_t>(m, index.data());
}

// Evaluate the local moment of every permutation for one feature panel.
static Array<double> patches(const Array<int>& ptr, const Array<float>& weights, const Array<int>& order,
                             const Array<float>& X, const Array<float>& noise, const Array<float>& scale, float cut) {
    int n = length(scale, 1), edges = length(weights, 1), reps = length(order, 2), d = length(X, 2, 1);
    require(n > 0 && length(ptr, 1) == n + 1 && ptr.data()[0] == 0 && ptr.data()[n] == edges, "invalid scan rows");
    require(order.shape(1) == edges && length(noise, 1) == d, "invalid scan shape");
    const int rows = length(X, 2);
    for (int i = 0; i < n; i++)
        require(ptr.data()[i] <= ptr.data()[i + 1], "non-monotone scan rows");
    Array<double> out({reps, n});
    {
        py::gil_scoped_release unlocked;
        in_range(order, rows);
        std::fill_n(out.mutable_data(), out.size(), 0.);
        patch(n, d, reps, ptr.data(), weights.data(), order.data(), X.data(), noise.data(), scale.data(), cut,
              out.mutable_data());
    }
    return out;
}

// NumPy still evaluates exp, including its ordinary vector rounding.
template <class T> static T centre(Array<T> logits, const py::object& previous, T beta, bool finish) {
    int n = length(logits, 2), w = length(logits, 2, 1);
    Array<T> old;
    auto* p = logits.mutable_data();
    const T* q = nullptr;
    if (!previous.is_none()) {
        old = previous.cast<Array<T>>();
        require(length(old, 2) == n && old.shape(1) == w, "incompatible posterior dimensions");
        q = old.data();
    }
    py::gil_scoped_release unlocked;
    return finish ? normalize(n, w, p, q) : arrange(n, w, p, q, beta);
}


// Single-sweep Potts mean-field logits: out[i, k] = L[i, k] + beta * sum_{p} w[p] * R[col[p], k] - max_k.
// Preserves exact left-to-right CSR summation order per row in float32; NumPy evaluates exp(out, out=out).
static void potts_logits32(const py::object& V_csr, const Array<float>& L, const Array<float>& R,
                           Array<float> out, float beta, int team) {
    Rows<float> V(V_csr);
    int n = length(L, 2), w = length(L, 2, 1);
    require(V.n == n && V.g == n && length(R, 2) == n && R.shape(1) == w
            && length(out, 2) == n && out.shape(1) == w && w > 0 && team > 0,
            "invalid potts_logits32 dimensions");
    const int* ptr = V.ptr.data();
    const int* col = V.col.data();
    const float* val = V.value.data();
    const float* l_ptr = L.data();
    const float* r_ptr = R.data();
    float* o_ptr = out.mutable_data();
    {
        py::gil_scoped_release unlocked;
        parallel(n, team, 1, [&](int lo, int hi, int) {
            std::vector<float> acc(w);
            for (int i = lo; i < hi; ++i) {
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int p = ptr[i]; p < ptr[i + 1]; ++p) {
                    const float wp = val[p];
                    const float* r_row = r_ptr + (size_t)col[p] * w;
#pragma omp simd
                    for (int k = 0; k < w; ++k)
                        acc[k] += wp * r_row[k];
                }
                const float* l_row = l_ptr + (size_t)i * w;
                float* o_row = o_ptr + (size_t)i * w;
                float mx = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < w; ++k) {
                    float v_k = l_row[k] + beta * acc[k];
                    o_row[k] = v_k;
                    mx = std::max(mx, v_k);
                }
                for (int k = 0; k < w; ++k)
                    o_row[k] -= mx;
            }
        });
    }
}

} // namespace

PYBIND11_MODULE(_ordered, m) {
    py::class_<Bands>(m, "Bands")
        .def(py::init<const py::object&, int, int>())
        .def("product", &Bands::product)
        .def("tile", &Bands::tile)
        .def("variation", &Bands::variation);
    py::class_<Bands64_32>(m, "Bands64_32")
        .def(py::init<const py::object&, int, int>())
        .def("product", &Bands64_32::product)
        .def("tile", &Bands64_32::tile)
        .def("variation", &Bands64_32::variation);
    py::class_<Bands64>(m, "Bands64")
        .def(py::init<const py::object&, int, int>())
        .def("product", &Bands64::product)
        .def("tile", &Bands64::tile)
        .def("variation", &Bands64::variation);
    py::class_<Forms<float>>(m, "Forms32")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &Forms<float>::sum);
    py::class_<Forms<double>>(m, "Forms64")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &Forms<double>::sum);
    py::class_<FormsT<float, int64_t, int32_t, int32_t, int32_t>>(m, "Forms32_64_32")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<float, int64_t, int32_t, int32_t, int32_t>::sum);
    py::class_<FormsT<double, int64_t, int32_t, int32_t, int32_t>>(m, "Forms64_64_32")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<double, int64_t, int32_t, int32_t, int32_t>::sum);
    py::class_<FormsT<float, int64_t, int64_t, int64_t, int64_t>>(m, "Forms32_64")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<float, int64_t, int64_t, int64_t, int64_t>::sum);
    py::class_<FormsT<double, int64_t, int64_t, int64_t, int64_t>>(m, "Forms64_64")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<double, int64_t, int64_t, int64_t, int64_t>::sum);
    py::class_<FormsT<float, int64_t, int64_t, int32_t, int32_t>>(m, "Forms32_64_g32")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<float, int64_t, int64_t, int32_t, int32_t>::sum);
    py::class_<FormsT<double, int64_t, int64_t, int32_t, int32_t>>(m, "Forms64_64_g32")
        .def(py::init<const py::object&, const py::object&>())
        .def("sum", &FormsT<double, int64_t, int64_t, int32_t, int32_t>::sum);
    m.def("walk32", &propagate<float, int32_t, int32_t>);
    m.def("walk64", &propagate<double, int32_t, int32_t>);
    m.def("walk32_64_32", &propagate<float, int64_t, int32_t>);
    m.def("walk64_64_32", &propagate<double, int64_t, int32_t>);
    m.def("walk32_64", &propagate<float, int64_t, int64_t>);
    m.def("walk64_64", &propagate<double, int64_t, int64_t>);
    m.def("ward", &linkage);
    m.def("assign", &assign);
    m.def("gains", &gains);
    m.def("branches", &branches);
    m.def("line", &line);
    m.def("patches", &patches);
    m.def("centre32", &centre<float>, py::arg("x").noconvert(), py::arg("old"), py::arg("beta"), py::arg("finish"));
    m.def("centre64", &centre<double>, py::arg("x").noconvert(), py::arg("old"), py::arg("beta"), py::arg("finish"));
    m.def("potts_logits32", &potts_logits32, py::arg("v"), py::arg("l"), py::arg("r"), py::arg("out").noconvert(), py::arg("beta"), py::arg("team"));
}

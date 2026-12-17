#include "fft.h"

#include "simd/simd-kernels.h"

#include <cmath>
#include <cstring>

struct fft_context
{
    fft_context(int nfft);
    ~fft_context() = default;

    int factors[63];
    int max_factor_value;
    int nfft;
    std::unique_ptr<float[]> twiddles_r;
    float* twiddles_i;
};

// Runs the whole recursive Cooley-Tukey tree with ONE dispatch: the butterfly
// kernels are instantiated inside the tier object (see fft_work_kernel), so
// per-node dispatch and cross-TU calls are gone.
inline
static void kf_work(
    float* Foutr,
    float* Fouti,
    const float* f,
    int fstride,
    int in_stride,
    int* factors,
    float* buffer_scratchr,
    float* buffer_scratchi,
    fft_context& ctx
)
{
    simd_dispatch<fft_work_kernel>(Foutr, Fouti, f, fstride, in_stride, factors,
        buffer_scratchr, buffer_scratchi, ctx.twiddles_r.get(), ctx.twiddles_i, ctx.nfft);
}

fft_context::fft_context(int nfft) : nfft(nfft), twiddles_r(std::make_unique<float[]>(nfft * 2))
{
    twiddles_i = twiddles_r.get() + nfft;

    constexpr float pi = 3.1415926535897932f;
    const float factor = -2 * pi / nfft;
    simd_dispatch<init_twiddles_kernel>(twiddles_r.get(), twiddles_i, nfft, factor);
    int p = 4;
    auto n = nfft;
    double floor_sqrt = floor(sqrt(n));
    auto facbuf = factors;
    max_factor_value = 0;

    /*factor out powers of 4, powers of 2, then any remaining primes */
    do {
        while (n % p) {
            switch (p) {
            case 4: p = 2; break;
            case 2: p = 3; break;
            default: p += 2; break;
            }
            if (p > floor_sqrt)
                p = n;          /* no more factors, skip to end */
        }
        n /= p;
        *facbuf++ = p;
        *facbuf++ = n;
        if (p > max_factor_value)
            max_factor_value = p;
        if (n > max_factor_value)
            max_factor_value = n;
    } while (n > 1);
}

void delete_fft_context(fft_context* ctx)
{
    delete ctx;
}

fft_context_ptr create_fft_context(int nfft)
{
    return fft_context_ptr(new fft_context(nfft));
}

void fft(const float* signal, float* buffer, fft_context& ctx)
{
    auto nfft = ctx.nfft;
    auto foutr = reinterpret_cast<float*>(alloca(sizeof(float) * nfft * 2 + sizeof(float) * ctx.max_factor_value * 2));
    auto fouti = foutr + nfft;
    auto buffer_scratchr = fouti + nfft;
    auto buffer_scratchi = buffer_scratchr + ctx.max_factor_value;
    memset(fouti, 0, sizeof(float) * nfft);

    kf_work(foutr, fouti, signal, 1, 1, ctx.factors, buffer_scratchr, buffer_scratchi, ctx);
    simd_dispatch<fft_abs_kernel>(foutr, fouti, buffer, nfft);
}

#include "ce/simd.hpp"

#include <atomic>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CE_SIMD_X86 1
#else
#define CE_SIMD_X86 0
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define CE_SIMD_NEON 1
#else
#define CE_SIMD_NEON 0
#endif

namespace ce::simd {

namespace {

std::atomic<int> g_forced{-1};

bool cpu_has(Isa isa) {
    switch (isa) {
    case Isa::Scalar: return true;
    case Isa::Avx2:
#if CE_SIMD_X86
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2");
#else
        return false;
#endif
    case Isa::Avx512:
#if CE_SIMD_X86
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("bmi2");
#else
        return false;
#endif
    case Isa::Neon: return CE_SIMD_NEON != 0;
    }
    return false;
}

Isa best() {
    static const Isa b = cpu_has(Isa::Avx512) ? Isa::Avx512 : cpu_has(Isa::Avx2) ? Isa::Avx2 : cpu_has(Isa::Neon) ? Isa::Neon : Isa::Scalar;
    return b;
}

// ---- tables ----------------------------------------------------------------------------------------------------------
// For a bit mask m over 8 input bytes (bit i = byte i is >= 0x80): the shuffle that packs the 8 two-byte lanes
// [lead|byte, cont] into the UTF-8 bytes (the cont byte only for lanes with the bit set), and its output length.
struct Lut {
    alignas(16) std::uint8_t shuf[256][16];
    std::uint8_t len[256];
    Lut() {
        for (int m = 0; m < 256; ++m) {
            int k = 0;
            for (int i = 0; i < 8; ++i) {
                shuf[m][k++] = static_cast<std::uint8_t>(2 * i);
                if (m >> i & 1) shuf[m][k++] = static_cast<std::uint8_t>(2 * i + 1);
            }
            len[m] = static_cast<std::uint8_t>(k);
            for (int j = k; j < 16; ++j) shuf[m][j] = 0x80; // pshufb / tbl give 0
        }
    }
};
const Lut &lut() {
    static const Lut t;
    return t;
}

constexpr std::uint32_t kHigh1252[32] = {
    0x20ac, 0xfffd, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021, 0x02c6, 0x2030, 0x0160, 0x2039, 0x0152, 0xfffd, 0x017d, 0xfffd,
    0xfffd, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014, 0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0xfffd, 0x017e, 0x0178,
};

inline char *put_utf8(char *o, std::uint32_t cp) {
    if (cp <= 0x7f) {
        *o++ = static_cast<char>(cp);
    } else if (cp <= 0x7ff) {
        *o++ = static_cast<char>(0xc0 | (cp >> 6));
        *o++ = static_cast<char>(0x80 | (cp & 0x3f));
    } else {
        *o++ = static_cast<char>(0xe0 | (cp >> 12));
        *o++ = static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        *o++ = static_cast<char>(0x80 | (cp & 0x3f));
    }
    return o;
}

// ---- scalar (the reference result; same bytes as the original decode_latin1 / decode_windows_1252) --------------------------
// Branch-free: a 256-entry table gives the UTF-8 bytes of every input byte and their count, so mixed text (where a branch on
// "is it ASCII" is unpredictable) runs at the same speed as ASCII. Each step stores two (Latin-1) or four (Windows-1252) bytes
// and advances by the real length; the last byte is stored with its exact length, so nothing is written past the output the
// caller sized (Latin-1: exact; Windows-1252: 3 bytes per input byte).
struct ByteTab {
    std::uint32_t v[256];
    std::uint8_t len[256];
    explicit ByteTab(bool cp1252) {
        for (int b = 0; b < 256; ++b) {
            char buf[4] = {0, 0, 0, 0};
            const std::uint32_t cp = (cp1252 && b >= 0x80 && b <= 0x9f) ? kHigh1252[b - 0x80] : static_cast<std::uint32_t>(b);
            const char *e = put_utf8(buf, cp);
            len[b] = static_cast<std::uint8_t>(e - buf);
            std::memcpy(&v[b], buf, 4); // little-endian store order = byte order in memory
        }
    }
};
const ByteTab &tab_latin1() { static const ByteTab t(false); return t; }
const ByteTab &tab_cp1252() { static const ByteTab t(true); return t; }

std::size_t latin1_scalar(const std::uint8_t *in, std::size_t n, char *out) {
    if (n == 0) return 0;
    const ByteTab &t = tab_latin1();
    char *w = out;
    std::size_t i = 0;
    while (i + 9 <= n) { // eight bytes at a time; all-ASCII groups are copied whole
        std::uint64_t x;
        std::memcpy(&x, in + i, 8);
        if (!(x & 0x8080808080808080ULL)) { std::memcpy(w, in + i, 8); w += 8; i += 8; continue; }
        for (int k = 0; k < 8; ++k, ++i) { // a byte follows the group, so >= 2 outputs remain: a 2-byte store stays inside
            const std::uint16_t v = static_cast<std::uint16_t>(t.v[in[i]]);
            std::memcpy(w, &v, 2);
            w += t.len[in[i]];
        }
    }
    for (; i + 1 < n; ++i) {
        const std::uint16_t v = static_cast<std::uint16_t>(t.v[in[i]]);
        std::memcpy(w, &v, 2);
        w += t.len[in[i]];
    }
    std::memcpy(w, &t.v[in[i]], t.len[in[i]]);
    w += t.len[in[i]];
    return static_cast<std::size_t>(w - out);
}

std::size_t cp1252_scalar(const std::uint8_t *in, std::size_t n, char *out) {
    if (n == 0) return 0;
    const ByteTab &t = tab_cp1252();
    char *w = out;
    std::size_t i = 0;
    while (i + 9 <= n) {
        std::uint64_t x;
        std::memcpy(&x, in + i, 8);
        if (!(x & 0x8080808080808080ULL)) { std::memcpy(w, in + i, 8); w += 8; i += 8; continue; }
        for (int k = 0; k < 8; ++k, ++i) { // 3 bytes of room per remaining input byte: a 4-byte store stays inside
            std::memcpy(w, &t.v[in[i]], 4);
            w += t.len[in[i]];
        }
    }
    for (; i + 1 < n; ++i) {
        std::memcpy(w, &t.v[in[i]], 4);
        w += t.len[in[i]];
    }
    std::memcpy(w, &t.v[in[i]], t.len[in[i]]);
    w += t.len[in[i]];
    return static_cast<std::size_t>(w - out);
}

std::size_t count_high_scalar(const std::uint8_t *in, std::size_t n) {
    std::size_t high = 0;
    for (std::size_t i = 0; i < n; ++i) high += in[i] >= 0x80 ? 1 : 0;
    return high;
}

#if CE_SIMD_X86
// ---- AVX2 -------------------------------------------------------------------------------------------------------------
#define CE_AVX2 __attribute__((target("avx2,bmi2,sse4.1,ssse3,popcnt")))

CE_AVX2 inline std::size_t count_high_avx2(const std::uint8_t *in, std::size_t n) {
    std::size_t high = 0, i = 0;
    for (; i + 32 <= n; i += 32)
        high += static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i))))));
    return high + count_high_scalar(in + i, n - i);
}

// Eight input bytes (already in the low half of `v`) with their non-ASCII mask m -> UTF-8 into w; returns bytes written.
CE_AVX2 inline std::size_t expand8_avx2(__m128i v8, unsigned m, char *w, const Lut &t) {
    const __m128i x = _mm_cvtepu8_epi16(v8);
    const __m128i lead = _mm_or_si128(_mm_set1_epi16(0xC0), _mm_srli_epi16(x, 6));
    const __m128i cont = _mm_slli_epi16(_mm_or_si128(_mm_set1_epi16(0x80), _mm_and_si128(x, _mm_set1_epi16(0x3F))), 8);
    const __m128i utf = _mm_or_si128(lead, cont);
    const __m128i hi = _mm_cmpgt_epi16(x, _mm_set1_epi16(0x7F));
    const __m128i word = _mm_blendv_epi8(x, utf, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(w), _mm_shuffle_epi8(word, _mm_load_si128(reinterpret_cast<const __m128i *>(t.shuf[m]))));
    return t.len[m];
}

// `cp1252`: a 16-byte block holding any byte of 0x80..0x9F is left to the scalar table path.
template <bool Cp1252>
CE_AVX2 std::size_t convert_avx2(const std::uint8_t *in, std::size_t n, char *out, std::size_t out_cap) {
    const Lut &t = lut();
    char *w = out;
    std::size_t i = 0;
    // Each 16-byte block may write up to 16 + 16 bytes before the length is known: keep that much room.
    while (n - i >= 16 && static_cast<std::size_t>(out + out_cap - w) >= 32 + 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + i));
        const unsigned mask = static_cast<unsigned>(_mm_movemask_epi8(v));
        if (Cp1252) {
            const __m128i c1 = _mm_cmpeq_epi8(_mm_and_si128(v, _mm_set1_epi8(static_cast<char>(0xE0))), _mm_set1_epi8(static_cast<char>(0x80)));
            if (_mm_movemask_epi8(c1)) {
                // C1 bytes come in clusters: hand a whole window to the branch-free table loop, not one block at a time (64 bytes
                // for a stray C1 byte, 256 when this block already holds two or more, i.e. the text is dense in them)
                const std::size_t win = __builtin_popcount(static_cast<unsigned>(_mm_movemask_epi8(c1))) >= 2 ? 256 : 64;
                const std::size_t m = (n - i >= win && static_cast<std::size_t>(out + out_cap - w) >= 3 * win) ? win : 16;
                w += cp1252_scalar(in + i, m, w);
                i += m;
                continue;
            }
        }
        if (mask == 0) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(w), v);
            w += 16;
        } else {
            w += expand8_avx2(v, mask & 0xFF, w, t);
            w += expand8_avx2(_mm_srli_si128(v, 8), mask >> 8, w, t);
        }
        i += 16;
    }
    return static_cast<std::size_t>(w - out) + (Cp1252 ? cp1252_scalar(in + i, n - i, w) : latin1_scalar(in + i, n - i, w)) ;
}

// ---- AVX-512 (VBMI2: vpcompressb) -----------------------------------------------------------------------------------------
#define CE_AVX512 __attribute__((target("avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")))

CE_AVX512 inline std::size_t count_high_avx512(const std::uint8_t *in, std::size_t n) {
    std::size_t high = 0, i = 0;
    for (; i + 64 <= n; i += 64) high += static_cast<std::size_t>(__builtin_popcountll(_mm512_movepi8_mask(_mm512_loadu_si512(in + i))));
    return high + count_high_scalar(in + i, n - i);
}

template <bool Cp1252>
CE_AVX512 std::size_t convert_avx512(const std::uint8_t *in, std::size_t n, char *out, std::size_t out_cap) {
    char *w = out;
    std::size_t i = 0;
    (void)out_cap; // the masked store below writes exactly the bytes produced
    while (n - i >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i));
        const std::uint32_t m = static_cast<std::uint32_t>(_mm256_movemask_epi8(v));
        if (Cp1252) {
            const __m256i c1 = _mm256_cmpeq_epi8(_mm256_and_si256(v, _mm256_set1_epi8(static_cast<char>(0xE0))), _mm256_set1_epi8(static_cast<char>(0x80)));
            if (_mm256_movemask_epi8(c1)) {
                w += cp1252_scalar(in + i, 32, w);
                i += 32;
                continue;
            }
        }
        if (m == 0) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(w), v);
            w += 32;
        } else {
            const __m512i x = _mm512_cvtepu8_epi16(v);
            const __m512i lead = _mm512_or_si512(_mm512_set1_epi16(0xC0), _mm512_srli_epi16(x, 6));
            const __m512i cont = _mm512_slli_epi16(_mm512_or_si512(_mm512_set1_epi16(0x80), _mm512_and_si512(x, _mm512_set1_epi16(0x3F))), 8);
            const __m512i word = _mm512_mask_blend_epi16(m, x, _mm512_or_si512(lead, cont));
            // keep the low byte of every lane, and the high byte of the non-ASCII lanes
            const std::uint64_t keep = 0x5555555555555555ULL | _pdep_u64(m, 0xAAAAAAAAAAAAAAAAULL);
            const __m512i packed = _mm512_maskz_compress_epi8(keep, word);
            const unsigned count = 32 + static_cast<unsigned>(__builtin_popcount(m));
            _mm512_mask_storeu_epi8(w, _bzhi_u64(~0ULL, count), packed);
            w += count;
        }
        i += 32;
    }
    return static_cast<std::size_t>(w - out) + (Cp1252 ? cp1252_scalar(in + i, n - i, w) : latin1_scalar(in + i, n - i, w));
}

// Windows-1252 entirely in vector registers: 16 input bytes -> 16 code points (the 0x80..0x9F table is one 512-bit register
// of 32 x 16-bit entries, a single vpermw), each turned into its 1, 2 or 3 UTF-8 bytes, then packed with vpcompressb.
CE_AVX512 std::size_t cp1252_avx512(const std::uint8_t *in, std::size_t n, char *out) {
    alignas(64) std::uint16_t tab[32];
    for (int k = 0; k < 32; ++k) tab[k] = static_cast<std::uint16_t>(kHigh1252[k]);
    const __m512i table = _mm512_load_si512(tab);
    const __m512i c80 = _mm512_set1_epi32(0x80), c1f = _mm512_set1_epi32(0x1f), c3f = _mm512_set1_epi32(0x3f);
    char *w = out;
    std::size_t i = 0;
    while (n - i >= 16) {
        const __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(in + i)));
        const __m512i idx = _mm512_sub_epi32(x, c80);
        const __mmask16 special = _mm512_cmple_epu32_mask(idx, c1f);                 // 0x80..0x9F
        const __m512i from_table = _mm512_and_si512(_mm512_permutexvar_epi16(idx, table), _mm512_set1_epi32(0xFFFF));
        const __m512i cp = _mm512_mask_blend_epi32(special, x, from_table);
        const __mmask16 two = _mm512_cmpge_epu32_mask(cp, c80);                      // needs >= 2 bytes
        const __mmask16 three = _mm512_cmpge_epu32_mask(cp, _mm512_set1_epi32(0x800)); // needs 3 bytes
        const __m512i w2 = _mm512_or_si512(_mm512_or_si512(_mm512_set1_epi32(0xC0), _mm512_srli_epi32(cp, 6)),
                                           _mm512_slli_epi32(_mm512_or_si512(c80, _mm512_and_si512(cp, c3f)), 8));
        const __m512i w3 = _mm512_or_si512(
            _mm512_or_si512(_mm512_set1_epi32(0xE0), _mm512_srli_epi32(cp, 12)),
            _mm512_or_si512(_mm512_slli_epi32(_mm512_or_si512(c80, _mm512_and_si512(_mm512_srli_epi32(cp, 6), c3f)), 8),
                            _mm512_slli_epi32(_mm512_or_si512(c80, _mm512_and_si512(cp, c3f)), 16)));
        __m512i val = _mm512_mask_blend_epi32(two, cp, w2);
        val = _mm512_mask_blend_epi32(three, val, w3);
        const std::uint64_t keep = 0x1111111111111111ULL | _pdep_u64(two, 0x2222222222222222ULL) | _pdep_u64(three, 0x4444444444444444ULL);
        const __m512i packed = _mm512_maskz_compress_epi8(keep, val);
        const unsigned count = 16 + static_cast<unsigned>(__builtin_popcount(two)) + static_cast<unsigned>(__builtin_popcount(three));
        _mm512_mask_storeu_epi8(w, _bzhi_u64(~0ULL, count), packed);
        w += count;
        i += 16;
    }
    return static_cast<std::size_t>(w - out) + cp1252_scalar(in + i, n - i, w);
}
#endif // CE_SIMD_X86

#if CE_SIMD_NEON
// ---- NEON -------------------------------------------------------------------------------------------------------------------
std::size_t count_high_neon(const std::uint8_t *in, std::size_t n) {
    std::size_t high = 0, i = 0;
    for (; i + 16 <= n; i += 16) high += vaddvq_u8(vshrq_n_u8(vld1q_u8(in + i), 7));
    return high + count_high_scalar(in + i, n - i);
}

inline unsigned mask8_neon(uint8x8_t v) { // bit i = byte i has its top bit set
    static const uint8_t wts[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    return vaddv_u8(vand_u8(vcltz_s8(vreinterpret_s8_u8(v)), vld1_u8(wts)));
}

inline std::size_t expand8_neon(uint8x8_t v8, char *w, const Lut &t) {
    const unsigned m = mask8_neon(v8);
    const uint16x8_t x = vmovl_u8(v8);
    const uint16x8_t lead = vorrq_u16(vdupq_n_u16(0xC0), vshrq_n_u16(x, 6));
    const uint16x8_t cont = vshlq_n_u16(vorrq_u16(vdupq_n_u16(0x80), vandq_u16(x, vdupq_n_u16(0x3F))), 8);
    const uint16x8_t word = vbslq_u16(vcgtq_u16(x, vdupq_n_u16(0x7F)), vorrq_u16(lead, cont), x);
    vst1q_u8(reinterpret_cast<std::uint8_t *>(w), vqtbl1q_u8(vreinterpretq_u8_u16(word), vld1q_u8(t.shuf[m])));
    return t.len[m];
}

template <bool Cp1252>
std::size_t convert_neon(const std::uint8_t *in, std::size_t n, char *out, std::size_t out_cap) {
    const Lut &t = lut();
    char *w = out;
    std::size_t i = 0;
    while (n - i >= 16 && static_cast<std::size_t>(out + out_cap - w) >= 32 + 16) {
        const uint8x16_t v = vld1q_u8(in + i);
        if (Cp1252) {
            const uint8x16_t c1 = vceqq_u8(vandq_u8(v, vdupq_n_u8(0xE0)), vdupq_n_u8(0x80));
            if (vmaxvq_u8(c1)) {
                const std::size_t win = vaddvq_u8(vshrq_n_u8(c1, 7)) >= 2 ? 256 : 64;
                const std::size_t m = (n - i >= win && static_cast<std::size_t>(out + out_cap - w) >= 3 * win) ? win : 16;
                w += cp1252_scalar(in + i, m, w);
                i += m;
                continue;
            }
        }
        if (vmaxvq_u8(v) < 0x80) {
            vst1q_u8(reinterpret_cast<std::uint8_t *>(w), v);
            w += 16;
        } else {
            w += expand8_neon(vget_low_u8(v), w, t);
            w += expand8_neon(vget_high_u8(v), w, t);
        }
        i += 16;
    }
    return static_cast<std::size_t>(w - out) + (Cp1252 ? cp1252_scalar(in + i, n - i, w) : latin1_scalar(in + i, n - i, w));
}
#endif // CE_SIMD_NEON

} // namespace

const char *isa_name(Isa isa) {
    switch (isa) {
    case Isa::Scalar: return "scalar";
    case Isa::Avx2: return "avx2";
    case Isa::Avx512: return "avx512";
    case Isa::Neon: return "neon";
    }
    return "?";
}
bool isa_available(Isa isa) { return cpu_has(isa); }
Isa isa_active() {
    const int f = g_forced.load(std::memory_order_relaxed);
    return f >= 0 ? static_cast<Isa>(f) : best();
}
bool isa_force(Isa isa) {
    if (!cpu_has(isa)) return false;
    g_forced.store(static_cast<int>(isa), std::memory_order_relaxed);
    return true;
}
void isa_reset() { g_forced.store(-1, std::memory_order_relaxed); }

std::size_t latin1_utf8_length(const std::uint8_t *in, std::size_t n) {
    switch (isa_active()) {
#if CE_SIMD_X86
    case Isa::Avx512: return n + count_high_avx512(in, n);
    case Isa::Avx2: return n + count_high_avx2(in, n);
#endif
#if CE_SIMD_NEON
    case Isa::Neon: return n + count_high_neon(in, n);
#endif
    default: return n + count_high_scalar(in, n);
    }
}

std::size_t latin1_to_utf8(const std::uint8_t *in, std::size_t n, char *out) {
    const std::size_t cap = latin1_utf8_length(in, n); // exact: the kernels use it to keep stores inside the buffer
    switch (isa_active()) {
#if CE_SIMD_X86
    case Isa::Avx512: return convert_avx512<false>(in, n, out, cap);
    case Isa::Avx2: return convert_avx2<false>(in, n, out, cap);
#endif
#if CE_SIMD_NEON
    case Isa::Neon: return convert_neon<false>(in, n, out, cap);
#endif
    default: return latin1_scalar(in, n, out);
    }
}

std::size_t cp1252_to_utf8(const std::uint8_t *in, std::size_t n, char *out) {
    const std::size_t cap = 3 * n;
    (void)cap;
    switch (isa_active()) {
#if CE_SIMD_X86
    case Isa::Avx512: return cp1252_avx512(in, n, out);
    case Isa::Avx2: return convert_avx2<true>(in, n, out, cap);
#endif
#if CE_SIMD_NEON
    case Isa::Neon: return convert_neon<true>(in, n, out, cap);
#endif
    default: return cp1252_scalar(in, n, out);
    }
}

} // namespace ce::simd

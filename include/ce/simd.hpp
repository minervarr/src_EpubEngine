#pragma once
// Run-time dispatched SIMD for the byte-level text conversions of the engine (Latin-1 / Windows-1252 to UTF-8).
// Every accelerated path gives exactly the bytes of the scalar one (tests/unit/test_simd_encoding.cpp).
#include <cstddef>
#include <cstdint>

namespace ce::simd {

enum class Isa : int { Scalar = 0, Avx2 = 1, Avx512 = 2, Neon = 3 };

const char *isa_name(Isa isa);
bool isa_available(Isa isa);     // this build contains it AND this CPU can run it (Scalar: always)
Isa isa_active();                // best available unless isa_force() was called
bool isa_force(Isa isa);         // pin one (tests, benchmarks); false and no change if unavailable
void isa_reset();

// Exact number of UTF-8 bytes ISO-8859-1 input of n bytes becomes: n plus the count of bytes >= 0x80.
std::size_t latin1_utf8_length(const std::uint8_t *in, std::size_t n);
// ISO-8859-1 -> UTF-8. `out` must hold latin1_utf8_length(in, n) bytes. Returns the bytes written (the same number).
std::size_t latin1_to_utf8(const std::uint8_t *in, std::size_t n, char *out);
// Windows-1252 -> UTF-8 (bytes 0x80..0x9F through the Windows table, undefined ones to U+FFFD). `out` must hold 3*n
// bytes. Returns the bytes written.
std::size_t cp1252_to_utf8(const std::uint8_t *in, std::size_t n, char *out);

} // namespace ce::simd

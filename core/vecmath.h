#pragma once
// Small vector helpers: fp16 storage (F16C) and AVX2 dot products.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace clap {

using half = uint16_t;

void to_half(const float* in, half* out, size_t n);
void from_half(const half* in, float* out, size_t n);
float dot_f16(const half* a, const float* b, size_t n);  // n multiple of 8
float dot(const float* a, const float* b, size_t n);
void normalize(float* v, size_t n);
std::vector<float> normalized(std::vector<float> v);

}  // namespace clap

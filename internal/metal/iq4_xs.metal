#include <metal_stdlib>
using namespace metal;

// GGUF blocks store their binary16 scales little-endian. Expert planes and
// quantized blocks need not start at an aligned half address.
static inline float read_scale(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

constant char iq4_nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float4 iq4_nl_lookup(uchar4 code) {
    return float4(iq4_nl_values[code.x], iq4_nl_values[code.y], iq4_nl_values[code.z], iq4_nl_values[code.w]);
}

static inline float iq4_xs_tile_dot(const device uchar* row, uint group, uint quarter, float4 x0, float4 x1) {
    const uint subgroup = group & 7u;
    const device uchar* block = row + (group / 8) * 136;
    const uint high = uint(block[2]) | (uint(block[3]) << 8);
    const uint low = uint(block[4 + subgroup / 2]) >> (4 * (subgroup & 1u));
    const int scale = int((((high >> (2 * subgroup)) & 3u) << 4) | (low & 15u)) - 32;
    uchar4 bytes = *reinterpret_cast<const device packed_uchar4*>(block + 8 + 16 * subgroup + 4 * quarter);
    float4 lo = iq4_nl_lookup(bytes & uchar4(15));
    float4 hi = iq4_nl_lookup(bytes >> uchar4(4));
    return (read_scale(block) * float(scale)) * (dot(lo, x0) + dot(hi, x1));
}

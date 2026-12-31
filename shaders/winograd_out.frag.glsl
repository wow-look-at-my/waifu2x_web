// Winograd F(2x2, 3x3) output transform: Y = A^T * M * A + bias -> LeakyReLU(0.1).
// Writes 8 output groups (MRT8) or 4 output groups (MRT4) directly into outTex.
precision highp float;
precision highp int;

uniform highp sampler2DArray u_M;
uniform sampler2D u_biases;
uniform int u_bW4;
uniform int u_bH;
uniform int u_ogBase;

layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
layout(location = 3) out vec4 out3;
#ifdef MRT8
layout(location = 4) out vec4 out4;
layout(location = 5) out vec4 out5;
layout(location = 6) out vec4 out6;
layout(location = 7) out vec4 out7;
#endif

vec4 transformGroup(int slot, int layer, int og, int x0, int x1, int x2, int by, int oy, float sx, float sy) {
    int yStep = u_bH << 2;
    int y0 = ((oy * u_bH + by) << 2) + slot;
    int y1 = y0 + yStep;
    int y2 = y1 + yStep;

    vec4 r0 = texelFetch(u_M, ivec3(x0, y0, layer), 0)
            + sx * (texelFetch(u_M, ivec3(x1, y0, layer), 0) + texelFetch(u_M, ivec3(x2, y0, layer), 0));
    vec4 r1 = texelFetch(u_M, ivec3(x0, y1, layer), 0)
            + sx * (texelFetch(u_M, ivec3(x1, y1, layer), 0) + texelFetch(u_M, ivec3(x2, y1, layer), 0));
    vec4 r2 = texelFetch(u_M, ivec3(x0, y2, layer), 0)
            + sx * (texelFetch(u_M, ivec3(x1, y2, layer), 0) + texelFetch(u_M, ivec3(x2, y2, layer), 0));

    vec4 val = r0 + sy * (r1 + r2) + texelFetch(u_biases, ivec2(og, 0), 0);
    return max(val, val * 0.1);
}

void main() {
    ivec2 pos = ivec2(gl_FragCoord.xy);
    int bx = pos.x >> 1;
    int ox = pos.x & 1;
    int by = pos.y >> 1;
    int oy = pos.y & 1;

    int bx4 = bx >> 2;
    int bk = bx & 3;
    int x0 = bx4 + ox * u_bW4;
    int x1 = x0 + u_bW4;
    int x2 = x1 + u_bW4;
    float sx = (ox == 0) ? 1.0 : -1.0;
    float sy = (oy == 0) ? 1.0 : -1.0;

#ifdef MRT8
    int bkHi = bk + 4;
    out0 = transformGroup(0, bk,   u_ogBase,     x0, x1, x2, by, oy, sx, sy);
    out1 = transformGroup(0, bkHi, u_ogBase + 1, x0, x1, x2, by, oy, sx, sy);
    out2 = transformGroup(1, bk,   u_ogBase + 2, x0, x1, x2, by, oy, sx, sy);
    out3 = transformGroup(1, bkHi, u_ogBase + 3, x0, x1, x2, by, oy, sx, sy);
    out4 = transformGroup(2, bk,   u_ogBase + 4, x0, x1, x2, by, oy, sx, sy);
    out5 = transformGroup(2, bkHi, u_ogBase + 5, x0, x1, x2, by, oy, sx, sy);
    out6 = transformGroup(3, bk,   u_ogBase + 6, x0, x1, x2, by, oy, sx, sy);
    out7 = transformGroup(3, bkHi, u_ogBase + 7, x0, x1, x2, by, oy, sx, sy);
#else
    out0 = transformGroup(0, bk, u_ogBase,     x0, x1, x2, by, oy, sx, sy);
    out1 = transformGroup(1, bk, u_ogBase + 1, x0, x1, x2, by, oy, sx, sy);
    out2 = transformGroup(2, bk, u_ogBase + 2, x0, x1, x2, by, oy, sx, sy);
    out3 = transformGroup(3, bk, u_ogBase + 3, x0, x1, x2, by, oy, sx, sy);
#endif
}

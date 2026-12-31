// Winograd F(2x2, 3x3) batched GEMM with MRT register blocking.
// MRT8: 4 horizontal blocks x 2 output groups = 8 vec4 outputs per fragment.
// MRT4: 4 horizontal blocks x 1 output group  = 4 vec4 outputs per fragment.
precision highp float;
precision highp int;

uniform highp sampler2DArray u_V;
uniform sampler2D u_U;
uniform int u_numInputGroups;
uniform int u_paddedOG;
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

void main() {
    ivec2 frag = ivec2(gl_FragCoord.xy);
    int uvX = frag.x / u_bW4;
    int bx4 = frag.x - uvX * u_bW4;
    int groupSlot = frag.y & 3;
    int byRow = frag.y >> 2;
    int uvY = byRow / u_bH;
    int by = byRow - uvY * u_bH;

    int uv = (uvY << 2) | uvX;
    int bx0 = bx4 * 4;

#ifdef MRT8
    int uy0 = uv * u_paddedOG + u_ogBase + groupSlot * 2;
    int uy1 = uy0 + 1;
    vec4 m00 = vec4(0.0), m01 = vec4(0.0), m02 = vec4(0.0), m03 = vec4(0.0);
    vec4 m10 = vec4(0.0), m11 = vec4(0.0), m12 = vec4(0.0), m13 = vec4(0.0);

    int vy = by * u_numInputGroups;
    int wx = 0;
    for (int ig = 0; ig < u_numInputGroups; ig++) {
        vec4 v0 = texelFetch(u_V, ivec3(bx0,     vy, uv), 0);
        vec4 v1 = texelFetch(u_V, ivec3(bx0 + 1, vy, uv), 0);
        vec4 v2 = texelFetch(u_V, ivec3(bx0 + 2, vy, uv), 0);
        vec4 v3 = texelFetch(u_V, ivec3(bx0 + 3, vy, uv), 0);
        vy++;

        vec4 w = texelFetch(u_U, ivec2(wx, uy0), 0);
        m00 += w * v0.x; m01 += w * v1.x; m02 += w * v2.x; m03 += w * v3.x;
        w = texelFetch(u_U, ivec2(wx + 1, uy0), 0);
        m00 += w * v0.y; m01 += w * v1.y; m02 += w * v2.y; m03 += w * v3.y;
        w = texelFetch(u_U, ivec2(wx + 2, uy0), 0);
        m00 += w * v0.z; m01 += w * v1.z; m02 += w * v2.z; m03 += w * v3.z;
        w = texelFetch(u_U, ivec2(wx + 3, uy0), 0);
        m00 += w * v0.w; m01 += w * v1.w; m02 += w * v2.w; m03 += w * v3.w;

        w = texelFetch(u_U, ivec2(wx, uy1), 0);
        m10 += w * v0.x; m11 += w * v1.x; m12 += w * v2.x; m13 += w * v3.x;
        w = texelFetch(u_U, ivec2(wx + 1, uy1), 0);
        m10 += w * v0.y; m11 += w * v1.y; m12 += w * v2.y; m13 += w * v3.y;
        w = texelFetch(u_U, ivec2(wx + 2, uy1), 0);
        m10 += w * v0.z; m11 += w * v1.z; m12 += w * v2.z; m13 += w * v3.z;
        w = texelFetch(u_U, ivec2(wx + 3, uy1), 0);
        m10 += w * v0.w; m11 += w * v1.w; m12 += w * v2.w; m13 += w * v3.w;

        wx += 4;
    }

    out0 = m00; out1 = m01; out2 = m02; out3 = m03;
    out4 = m10; out5 = m11; out6 = m12; out7 = m13;
#else
    int uy0 = uv * u_paddedOG + u_ogBase + groupSlot;
    vec4 m00 = vec4(0.0), m01 = vec4(0.0), m02 = vec4(0.0), m03 = vec4(0.0);

    int vy = by * u_numInputGroups;
    int wx = 0;
    for (int ig = 0; ig < u_numInputGroups; ig++) {
        vec4 v0 = texelFetch(u_V, ivec3(bx0,     vy, uv), 0);
        vec4 v1 = texelFetch(u_V, ivec3(bx0 + 1, vy, uv), 0);
        vec4 v2 = texelFetch(u_V, ivec3(bx0 + 2, vy, uv), 0);
        vec4 v3 = texelFetch(u_V, ivec3(bx0 + 3, vy, uv), 0);
        vy++;

        vec4 w = texelFetch(u_U, ivec2(wx, uy0), 0);
        m00 += w * v0.x; m01 += w * v1.x; m02 += w * v2.x; m03 += w * v3.x;
        w = texelFetch(u_U, ivec2(wx + 1, uy0), 0);
        m00 += w * v0.y; m01 += w * v1.y; m02 += w * v2.y; m03 += w * v3.y;
        w = texelFetch(u_U, ivec2(wx + 2, uy0), 0);
        m00 += w * v0.z; m01 += w * v1.z; m02 += w * v2.z; m03 += w * v3.z;
        w = texelFetch(u_U, ivec2(wx + 3, uy0), 0);
        m00 += w * v0.w; m01 += w * v1.w; m02 += w * v2.w; m03 += w * v3.w;

        wx += 4;
    }

    out0 = m00; out1 = m01; out2 = m02; out3 = m03;
#endif
}

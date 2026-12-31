// Winograd F(2x2, 3x3) input transform: V = B^T * d * B.
// Compiled with #version 300 es and optional #define MRT8 prepended.
precision highp float;
precision highp int;

uniform highp sampler2DArray u_input;
uniform int u_numInputGroups;
uniform int u_pass;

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
    int bx = frag.x;
    int by = frag.y / u_numInputGroups;
    int ig = frag.y - by * u_numInputGroups;
    int ix = bx * 2;
    int iy = by * 2;

#ifdef MRT8
    if (u_pass == 0) {
        vec4 d00 = texelFetch(u_input, ivec3(ix,     iy,     ig), 0);
        vec4 d01 = texelFetch(u_input, ivec3(ix + 1, iy,     ig), 0);
        vec4 d02 = texelFetch(u_input, ivec3(ix + 2, iy,     ig), 0);
        vec4 d03 = texelFetch(u_input, ivec3(ix + 3, iy,     ig), 0);
        vec4 d10 = texelFetch(u_input, ivec3(ix,     iy + 1, ig), 0);
        vec4 d11 = texelFetch(u_input, ivec3(ix + 1, iy + 1, ig), 0);
        vec4 d12 = texelFetch(u_input, ivec3(ix + 2, iy + 1, ig), 0);
        vec4 d13 = texelFetch(u_input, ivec3(ix + 3, iy + 1, ig), 0);
        vec4 d20 = texelFetch(u_input, ivec3(ix,     iy + 2, ig), 0);
        vec4 d21 = texelFetch(u_input, ivec3(ix + 1, iy + 2, ig), 0);
        vec4 d22 = texelFetch(u_input, ivec3(ix + 2, iy + 2, ig), 0);
        vec4 d23 = texelFetch(u_input, ivec3(ix + 3, iy + 2, ig), 0);

        vec4 t00 = d00 - d20, t01 = d01 - d21, t02 = d02 - d22, t03 = d03 - d23;
        out0 = t00 - t02;
        out1 = t01 + t02;
        out2 = t02 - t01;
        out3 = t01 - t03;

        vec4 t10 = d10 + d20, t11 = d11 + d21, t12 = d12 + d22, t13 = d13 + d23;
        out4 = t10 - t12;
        out5 = t11 + t12;
        out6 = t12 - t11;
        out7 = t11 - t13;
    } else {
        vec4 d10 = texelFetch(u_input, ivec3(ix,     iy + 1, ig), 0);
        vec4 d11 = texelFetch(u_input, ivec3(ix + 1, iy + 1, ig), 0);
        vec4 d12 = texelFetch(u_input, ivec3(ix + 2, iy + 1, ig), 0);
        vec4 d13 = texelFetch(u_input, ivec3(ix + 3, iy + 1, ig), 0);
        vec4 d20 = texelFetch(u_input, ivec3(ix,     iy + 2, ig), 0);
        vec4 d21 = texelFetch(u_input, ivec3(ix + 1, iy + 2, ig), 0);
        vec4 d22 = texelFetch(u_input, ivec3(ix + 2, iy + 2, ig), 0);
        vec4 d23 = texelFetch(u_input, ivec3(ix + 3, iy + 2, ig), 0);
        vec4 d30 = texelFetch(u_input, ivec3(ix,     iy + 3, ig), 0);
        vec4 d31 = texelFetch(u_input, ivec3(ix + 1, iy + 3, ig), 0);
        vec4 d32 = texelFetch(u_input, ivec3(ix + 2, iy + 3, ig), 0);
        vec4 d33 = texelFetch(u_input, ivec3(ix + 3, iy + 3, ig), 0);

        vec4 t20 = d20 - d10, t21 = d21 - d11, t22 = d22 - d12, t23 = d23 - d13;
        out0 = t20 - t22;
        out1 = t21 + t22;
        out2 = t22 - t21;
        out3 = t21 - t23;

        vec4 t30 = d10 - d30, t31 = d11 - d31, t32 = d12 - d32, t33 = d13 - d33;
        out4 = t30 - t32;
        out5 = t31 + t32;
        out6 = t32 - t31;
        out7 = t31 - t33;
    }
#else
    vec4 t0, t1, t2, t3;
    if (u_pass == 0) {
        t0 = texelFetch(u_input, ivec3(ix,     iy, ig), 0) - texelFetch(u_input, ivec3(ix,     iy + 2, ig), 0);
        t1 = texelFetch(u_input, ivec3(ix + 1, iy, ig), 0) - texelFetch(u_input, ivec3(ix + 1, iy + 2, ig), 0);
        t2 = texelFetch(u_input, ivec3(ix + 2, iy, ig), 0) - texelFetch(u_input, ivec3(ix + 2, iy + 2, ig), 0);
        t3 = texelFetch(u_input, ivec3(ix + 3, iy, ig), 0) - texelFetch(u_input, ivec3(ix + 3, iy + 2, ig), 0);
    } else if (u_pass == 1) {
        t0 = texelFetch(u_input, ivec3(ix,     iy + 1, ig), 0) + texelFetch(u_input, ivec3(ix,     iy + 2, ig), 0);
        t1 = texelFetch(u_input, ivec3(ix + 1, iy + 1, ig), 0) + texelFetch(u_input, ivec3(ix + 1, iy + 2, ig), 0);
        t2 = texelFetch(u_input, ivec3(ix + 2, iy + 1, ig), 0) + texelFetch(u_input, ivec3(ix + 2, iy + 2, ig), 0);
        t3 = texelFetch(u_input, ivec3(ix + 3, iy + 1, ig), 0) + texelFetch(u_input, ivec3(ix + 3, iy + 2, ig), 0);
    } else if (u_pass == 2) {
        t0 = texelFetch(u_input, ivec3(ix,     iy + 2, ig), 0) - texelFetch(u_input, ivec3(ix,     iy + 1, ig), 0);
        t1 = texelFetch(u_input, ivec3(ix + 1, iy + 2, ig), 0) - texelFetch(u_input, ivec3(ix + 1, iy + 1, ig), 0);
        t2 = texelFetch(u_input, ivec3(ix + 2, iy + 2, ig), 0) - texelFetch(u_input, ivec3(ix + 2, iy + 1, ig), 0);
        t3 = texelFetch(u_input, ivec3(ix + 3, iy + 2, ig), 0) - texelFetch(u_input, ivec3(ix + 3, iy + 1, ig), 0);
    } else {
        t0 = texelFetch(u_input, ivec3(ix,     iy + 1, ig), 0) - texelFetch(u_input, ivec3(ix,     iy + 3, ig), 0);
        t1 = texelFetch(u_input, ivec3(ix + 1, iy + 1, ig), 0) - texelFetch(u_input, ivec3(ix + 1, iy + 3, ig), 0);
        t2 = texelFetch(u_input, ivec3(ix + 2, iy + 1, ig), 0) - texelFetch(u_input, ivec3(ix + 2, iy + 3, ig), 0);
        t3 = texelFetch(u_input, ivec3(ix + 3, iy + 1, ig), 0) - texelFetch(u_input, ivec3(ix + 3, iy + 3, ig), 0);
    }
    out0 = t0 - t2;
    out1 = t1 + t2;
    out2 = t2 - t1;
    out3 = t1 - t3;
#endif
}

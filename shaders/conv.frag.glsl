#version 300 es
precision highp float;
precision highp int;

// General direct valid convolution fallback (sampler2DArray -> 4 output groups via MRT).
uniform highp sampler2DArray u_input;
uniform sampler2D u_weights;
uniform sampler2D u_biases;
uniform int u_numInputGroups;
uniform int u_ogBase;
uniform ivec2 u_kernelSize;

layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
layout(location = 3) out vec4 out3;

void main() {
    ivec2 pos = ivec2(gl_FragCoord.xy);
    int og0 = u_ogBase;
    int og1 = og0 + 1;
    int og2 = og0 + 2;
    int og3 = og0 + 3;

    vec4 s0 = texelFetch(u_biases, ivec2(og0, 0), 0);
    vec4 s1 = texelFetch(u_biases, ivec2(og1, 0), 0);
    vec4 s2 = texelFetch(u_biases, ivec2(og2, 0), 0);
    vec4 s3 = texelFetch(u_biases, ivec2(og3, 0), 0);

    int kStride = u_kernelSize.x * u_kernelSize.y * 4;
    for (int ig = 0; ig < u_numInputGroups; ig++) {
        int wx = ig * kStride;
        for (int ky = 0; ky < u_kernelSize.y; ky++) {
            for (int kx = 0; kx < u_kernelSize.x; kx++) {
                vec4 v = texelFetch(u_input, ivec3(pos.x + kx, pos.y + ky, ig), 0);

                s0 += mat4(
                    texelFetch(u_weights, ivec2(wx,     og0), 0),
                    texelFetch(u_weights, ivec2(wx + 1, og0), 0),
                    texelFetch(u_weights, ivec2(wx + 2, og0), 0),
                    texelFetch(u_weights, ivec2(wx + 3, og0), 0)
                ) * v;

                s1 += mat4(
                    texelFetch(u_weights, ivec2(wx,     og1), 0),
                    texelFetch(u_weights, ivec2(wx + 1, og1), 0),
                    texelFetch(u_weights, ivec2(wx + 2, og1), 0),
                    texelFetch(u_weights, ivec2(wx + 3, og1), 0)
                ) * v;

                s2 += mat4(
                    texelFetch(u_weights, ivec2(wx,     og2), 0),
                    texelFetch(u_weights, ivec2(wx + 1, og2), 0),
                    texelFetch(u_weights, ivec2(wx + 2, og2), 0),
                    texelFetch(u_weights, ivec2(wx + 3, og2), 0)
                ) * v;

                s3 += mat4(
                    texelFetch(u_weights, ivec2(wx,     og3), 0),
                    texelFetch(u_weights, ivec2(wx + 1, og3), 0),
                    texelFetch(u_weights, ivec2(wx + 2, og3), 0),
                    texelFetch(u_weights, ivec2(wx + 3, og3), 0)
                ) * v;

                wx += 4;
            }
        }
    }

    out0 = max(s0, s0 * 0.1);
    out1 = max(s1, s1 * 0.1);
    out2 = max(s2, s2 * 0.1);
    out3 = max(s3, s3 * 0.1);
}

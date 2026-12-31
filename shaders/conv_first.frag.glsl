#version 300 es
precision highp float;
precision highp int;

// First layer (3-channel RGB or AAA input -> 4 output groups via MRT).
uniform sampler2D u_input;
uniform sampler2D u_weights;
uniform sampler2D u_biases;
uniform int u_ogBase;
uniform int u_alphaMode;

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

    int wx = 0;
    for (int ky = 0; ky < 3; ky++) {
        for (int kx = 0; kx < 3; kx++) {
            vec4 px = texelFetch(u_input, pos + ivec2(kx, ky), 0);
            vec3 inp = (u_alphaMode != 0) ? px.aaa : px.rgb;

            s0 += inp.r * texelFetch(u_weights, ivec2(wx,     og0), 0)
                + inp.g * texelFetch(u_weights, ivec2(wx + 1, og0), 0)
                + inp.b * texelFetch(u_weights, ivec2(wx + 2, og0), 0);

            s1 += inp.r * texelFetch(u_weights, ivec2(wx,     og1), 0)
                + inp.g * texelFetch(u_weights, ivec2(wx + 1, og1), 0)
                + inp.b * texelFetch(u_weights, ivec2(wx + 2, og1), 0);

            s2 += inp.r * texelFetch(u_weights, ivec2(wx,     og2), 0)
                + inp.g * texelFetch(u_weights, ivec2(wx + 1, og2), 0)
                + inp.b * texelFetch(u_weights, ivec2(wx + 2, og2), 0);

            s3 += inp.r * texelFetch(u_weights, ivec2(wx,     og3), 0)
                + inp.g * texelFetch(u_weights, ivec2(wx + 1, og3), 0)
                + inp.b * texelFetch(u_weights, ivec2(wx + 2, og3), 0);

            wx += 3;
        }
    }

    out0 = max(s0, s0 * 0.1);
    out1 = max(s1, s1 * 0.1);
    out2 = max(s2, s2 * 0.1);
    out3 = max(s3, s3 * 0.1);
}

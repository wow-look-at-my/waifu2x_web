#version 300 es
precision highp float;
precision highp int;

// 4x4 stride-2 transposed convolution rendered straight to the cropped tile output.
uniform highp sampler2DArray u_input;
uniform sampler2D u_weights;
uniform vec3 u_bias;
uniform int u_numInputGroups;
uniform ivec2 u_cropOffset;
uniform int u_alphaOut;

out vec4 fragColor;

void main() {
    ivec2 outPos = ivec2(gl_FragCoord.xy) + u_cropOffset;
    int px = outPos.x & 1;
    int py = outPos.y & 1;
    ivec2 baseInput = outPos >> 1;
    int phase = (py << 1) | px;

    if (u_alphaOut != 0) {
        float sumG = u_bias.g;
        int y1 = 4 + phase;
        int wx = 0;
        for (int ig = 0; ig < u_numInputGroups; ig++) {
            vec4 i00 = texelFetch(u_input, ivec3(baseInput.x,     baseInput.y,     ig), 0);
            vec4 i10 = texelFetch(u_input, ivec3(baseInput.x - 1, baseInput.y,     ig), 0);
            vec4 i01 = texelFetch(u_input, ivec3(baseInput.x,     baseInput.y - 1, ig), 0);
            vec4 i11 = texelFetch(u_input, ivec3(baseInput.x - 1, baseInput.y - 1, ig), 0);

            sumG += dot(i00, texelFetch(u_weights, ivec2(wx,     y1), 0))
                  + dot(i10, texelFetch(u_weights, ivec2(wx + 1, y1), 0))
                  + dot(i01, texelFetch(u_weights, ivec2(wx + 2, y1), 0))
                  + dot(i11, texelFetch(u_weights, ivec2(wx + 3, y1), 0));
            wx += 4;
        }
        fragColor = vec4(0.0, 0.0, 0.0, clamp(sumG, 0.0, 1.0));
        return;
    }

    vec3 sum = u_bias;
    int y0 = phase;
    int y1 = 4 + phase;
    int y2 = 8 + phase;
    int wx = 0;

    for (int ig = 0; ig < u_numInputGroups; ig++) {
        vec4 i00 = texelFetch(u_input, ivec3(baseInput.x,     baseInput.y,     ig), 0);
        vec4 i10 = texelFetch(u_input, ivec3(baseInput.x - 1, baseInput.y,     ig), 0);
        vec4 i01 = texelFetch(u_input, ivec3(baseInput.x,     baseInput.y - 1, ig), 0);
        vec4 i11 = texelFetch(u_input, ivec3(baseInput.x - 1, baseInput.y - 1, ig), 0);

        sum.r += dot(i00, texelFetch(u_weights, ivec2(wx,     y0), 0))
               + dot(i10, texelFetch(u_weights, ivec2(wx + 1, y0), 0))
               + dot(i01, texelFetch(u_weights, ivec2(wx + 2, y0), 0))
               + dot(i11, texelFetch(u_weights, ivec2(wx + 3, y0), 0));

        sum.g += dot(i00, texelFetch(u_weights, ivec2(wx,     y1), 0))
               + dot(i10, texelFetch(u_weights, ivec2(wx + 1, y1), 0))
               + dot(i01, texelFetch(u_weights, ivec2(wx + 2, y1), 0))
               + dot(i11, texelFetch(u_weights, ivec2(wx + 3, y1), 0));

        sum.b += dot(i00, texelFetch(u_weights, ivec2(wx,     y2), 0))
               + dot(i10, texelFetch(u_weights, ivec2(wx + 1, y2), 0))
               + dot(i01, texelFetch(u_weights, ivec2(wx + 2, y2), 0))
               + dot(i11, texelFetch(u_weights, ivec2(wx + 3, y2), 0));

        wx += 4;
    }

    fragColor = vec4(clamp(sum, 0.0, 1.0), 1.0);
}

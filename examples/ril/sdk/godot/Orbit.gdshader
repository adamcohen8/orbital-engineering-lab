shader_type canvas_item;
render_mode unshaded;

// Procedural limb and cloud bands. This is scenery, never a sensor input.
uniform float elapsed;
float noise_at(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031,0.1030,0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float field(vec2 p) {
    vec2 f = fract(p);
    vec2 i = floor(p);
    f = f*f*(3.0-2.0*f);
    return mix(mix(noise_at(i),noise_at(i+vec2(1,0)),f.x),
        mix(noise_at(i+vec2(0,1)),noise_at(i+vec2(1,1)),f.x),f.y);
}
float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for(int i = 0; i < 6; i++) {
        v += field(p)*a;
        p = mat2(vec2(1.74,1.03),vec2(-1.03,1.74))*p;
        a *= 0.51;
    }
    return v;
}
void fragment() {
    vec2 p = UV * vec2(938.0,724.0);
    vec2 q = p - vec2(1180.0, 2936.0);
    float d = length(q) - 2500.0;
    float sun = 0.28 + 0.72*UV.x;
    vec3 c = vec3(0.012,0.026,0.06) + vec3(0.024,0.061,0.12)*UV.x;
    float dust = field(p*0.005);
    c += vec3(0.026,0.046,0.086)*dust*dust;
    float star = noise_at(floor(p*0.75));
    c += step(0.9975,star)*vec3(0.55,0.76,1.0)*(0.32+0.68*dust);
    if (d < 0.0) {
        vec2 st = vec2(p.x*0.008 + elapsed*0.018, sqrt(-d)*0.85);
        vec2 warp = vec2(field(st*0.8),field(st*0.75+3.7));
        float clouds = fbm((st+warp*1.65)*vec2(2.3,1.6));
        vec3 ocean = mix(vec3(0.022,0.090,0.205),vec3(0.065,0.36,0.64),exp(d/98.0));
        c = mix(ocean,vec3(0.72,0.87,0.99),smoothstep(0.43,0.82,clouds)*0.9)*sun;
        c *= 1.0 - smoothstep(0.78,1.04,UV.y)*0.82;
    }
    c += vec3(0.045,0.36,0.96)*sun*exp(-abs(d)/30.0);
    c += vec3(0.65,0.86,1.0)*sun*exp(-abs(d)/4.5);
    COLOR = vec4(c,1.0);
}

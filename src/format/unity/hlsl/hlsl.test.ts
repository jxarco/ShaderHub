import { describe, expect, test } from 'vitest';
import type { Language } from '@/format/project';
import { HlslProgram } from '.';
import { LIBRARY, MACROS } from '../library';

/** The body of a function called mainFragment, in one language. */
function translate(code: string, language: Language): string {
    const program = new HlslProgram(language);
    program.define(...MACROS);
    program.translator.addExternalStruct('SceneData', { model: 'float4x4', view: 'float4x4', projection: 'float4x4', viewProjection: 'float4x4', cameraPos: 'float3' });
    program.add(LIBRARY, { section: 'library' });
    program.translator.addExternal('image', { text: 'image', type: { kind: 'texture', dimension: '2d', paired: true }, sampler: 'bilinearSampler' });
    const broken = program.add(code, { section: 'graph' });
    expect([...broken]).toEqual([]);
    program.translator.entry('mainFragment', 'fragment');
    return program.translator.output.graph.join('\n\n');
}
const body = (code: string, language: Language) => translate(`float4 mainFragment(float2 uv, float3 n) {\n${code}\n}`, language).split('\n').slice(1, -1).map((line) => line.trim()).join('\n');

describe('conversions that HLSL makes on its own', () => {
    test('numbers, truncated vectors and swizzles of a number', () => {
        const code = 'float x = 1; float2 a = n; float3 b = x.xxx * 2; return float4(b, a.x) * x;';
        expect(body(code, 'glsl')).toBe('float x = 1.0;\nvec2 a = n.xy;\nvec3 b = vec3(x) * 2.0;\nreturn vec4(b, a.x) * x;');
        expect(body(code, 'wgsl')).toBe('let x = 1.0;\nlet a = n.xy;\nlet b = vec3f(x) * 2.0;\nreturn vec4f(b, a.x) * x;');
    });

    test('conditions', () => {
        const code = 'bool lit = uv.x; float3 c = n > 0.5 ? n : 0; return float4(lit ? c : 1, uv.x > 0.5 && !lit);';
        expect(body(code, 'glsl')).toBe('bool lit = bool(uv.x);\nvec3 c = mix(vec3(0.0), n, greaterThan(n, vec3(0.5)));\nreturn vec4(lit ? c : vec3(1.0), float(uv.x > 0.5 && !lit));');
        expect(body(code, 'wgsl')).toBe('let lit = bool(uv.x);\nlet c = select(vec3f(0.0), n, n > vec3f(0.5));\nreturn vec4f(select(vec3f(1.0), c, lit), f32(uv.x > 0.5 && !lit));');
    });

    test('products of matrices change sides', () => {
        const code = 'float3x3 m = float3x3(n, n.yzx, float3(0, 0, 1)); return float4(mul(m, n) + mul(n, m), m._m01);';
        expect(body(code, 'glsl')).toBe('mat3 m = mat3(n, n.yzx, vec3(0.0, 0.0, 1.0));\nreturn vec4(n * m + m * n, m[0][1]);');
        expect(body(code, 'wgsl')).toContain('return vec4f(n * m + m * n, m[0][1]);');
    });
});

test('functions that give their result in a parameter return it', () => {
    const code = `void Double_float(float A, out float Out) { Out = A * 2; }
void Both(float A, out float B, inout float C) { A += 1; B = A; C += B; }
float4 mainFragment(float2 uv) { float x; Double_float(uv.x, x); float b; float c = 0; Both(x, b, c); return float4(x, b, c, 1); }`;
    expect(translate(code, 'glsl')).toBe(`float double2(float A) {
    return A * 2.0;
}

void both(float A, out float B, inout float C) {
    A += 1.0;
    B = A;
    C += B;
}

vec4 mainFragment(vec2 uv) {
    float x = double2(uv.x);
    float b;
    float c = 0.0;
    both(x, b, c);
    return vec4(x, b, c, 1.0);
}`);
    const wgsl = translate(code, 'wgsl');
    expect(wgsl).toContain('fn both(AIn : f32, B : ptr<function, f32>, C : ptr<function, f32>) {\n    var A = AIn;');
    expect(wgsl).toContain('both(x, &b, &c);');
});

test('WGSL sets several components at once, and repeats them in a new vector', () => {
    expect(body('float3 v = n; v.xy *= uv; v.zx = uv; return float4(v, 1);', 'wgsl')).toBe('var v = n;\nv = vec3f(v.xy * uv, v.z);\nv = vec3f(uv.y, v.y, uv.x);\nreturn vec4f(v, 1.0);');
});

test('the preprocessor', () => {
    const code = `#define TINT(a, b) (a * b##_scale)
#define LOW 0
#if defined(LOW) && LOW == 1
broken
#elif !defined(OTHER)
static const float x_scale = 0.5; // Half
#endif
float4 mainFragment(float2 uv) {
    // The color
    return TINT(uv.x, \\
        x).xxxx;
}`;
    expect(translate(code, 'glsl')).toBe('const float xScale = 0.5;\n\nvec4 mainFragment(vec2 uv) {\n    // The color\n    return vec4(uv.x * xScale);\n}'.replace('xScale', 'x_scale').replace('xScale', 'x_scale'));
});

test('textures keep their sampler only in WGSL', () => {
    const code = `float4 Read(Texture2D t, SamplerState s, float2 uv) { return SAMPLE_TEXTURE2D(t, s, uv) + t.SampleLevel(sampler_PointClamp, uv, 0); }
float4 mainFragment(float2 uv) { return Read(image.tex, image.samplerstate, uv); }`;
    expect(translate(code, 'glsl')).toContain('vec4 read(sampler2D t, vec2 uv) {\n    return texture(t, uv) + textureLod(t, uv, 0.0);');
    expect(translate(code, 'glsl')).toContain('return read(image, uv);');
    expect(translate(code, 'wgsl')).toContain('return textureSample(t, s, uv) + textureSampleLevel(t, nearestSampler, uv, 0.0);');
    expect(translate(code, 'wgsl')).toContain('return read(image, bilinearSampler, uv);');
});

test('loops with two counters, switch and names that only HLSL allows', () => {
    const code = `float4 mainFragment(float2 uv) {
    float sample = 0;
    for (int i = 0, j = 4; i < j; i++, j--) sample += i;
    switch (int(uv.x)) { case 0: case 1: sample = 1; break; default: sample = 2; }
    return sample;
}`;
    const wgsl = translate(code, 'wgsl');
    expect(wgsl).toContain('var sample2 = 0.0;');
    expect(wgsl).toContain('for (; i < j; ) {\n            sample2 += f32(i);\n            i++;\n            j--;\n        }');
    expect(wgsl).toContain('switch i32(uv.x) {\n        case 0, 1: {\n            sample2 = 1.0;\n        }');
});

test('constants that would be infinite, which WGSL rejects', () => {
    expect(body('return float4(1 / 0.0, log(0.0), normalize(float3(0, 0, 0)).xy);', 'wgsl')).toBe('return vec4f(3.4e+38, -3.4e+38, 0.0, 0.0);'.replaceAll('e+', 'e'));
});

test('what is broken does not take the rest with it', () => {
    const program = new HlslProgram('glsl');
    const broken = program.add('class Bad { void f(); };\nvoid Worse() { int = ; }\nfloat4 mainFragment(float2 uv) { return Missing(uv); }\nfloat Good() { return 1; }', { section: 'graph', source: 'file' });
    expect([...broken.keys()]).toContain('Worse');
    expect(program.translator.hasFunction('Good')).toBe(true);
    expect(() => program.translator.entry('mainFragment', 'fragment')).toThrow('Missing is not defined');
});

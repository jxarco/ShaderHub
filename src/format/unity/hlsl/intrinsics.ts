import type { Language } from '@/format/project';

/** Functions of HLSL that work number by number, whatever the size of the vector. */

export interface Elementwise {
    names: Record<Language, string>;
    /** Arguments that can stay a single number while the others are vectors. */
    loose?: Partial<Record<Language, number[]>>;
    /** Also exists for whole numbers. */
    whole?: boolean;
    /** Its value, to know what it gives with constants. */
    evaluate: (...values: number[]) => number;
}

const same = (name: string, evaluate: Elementwise['evaluate'], more: Partial<Elementwise> = {}): Elementwise => ({ names: { glsl: name, wgsl: name }, evaluate, ...more });
const named = (glsl: string, wgsl: string, evaluate: Elementwise['evaluate'], more: Partial<Elementwise> = {}): Elementwise => ({ names: { glsl, wgsl }, evaluate, ...more });

export const ELEMENTWISE: Record<string, Elementwise> = {
    abs: same('abs', Math.abs, { whole: true }),
    acos: same('acos', Math.acos),
    asin: same('asin', Math.asin),
    atan: same('atan', Math.atan),
    atan2: named('atan', 'atan2', Math.atan2),
    ceil: same('ceil', Math.ceil),
    clamp: same('clamp', (x, low, high) => (low > high ? NaN : Math.min(Math.max(x, low), high)), { loose: { glsl: [1, 2] }, whole: true }),
    cos: same('cos', Math.cos),
    cosh: same('cosh', Math.cosh),
    degrees: same('degrees', (x) => (x * 180) / Math.PI),
    exp: same('exp', Math.exp),
    exp2: same('exp2', (x) => 2 ** x),
    floor: same('floor', Math.floor),
    frac: same('fract', (x) => x - Math.floor(x)),
    lerp: same('mix', (a, b, t) => a + (b - a) * t, { loose: { glsl: [2], wgsl: [2] } }),
    log: same('log', Math.log),
    log2: same('log2', Math.log2),
    max: same('max', Math.max, { loose: { glsl: [1] }, whole: true }),
    min: same('min', Math.min, { loose: { glsl: [1] }, whole: true }),
    pow: same('pow', (x, y) => (x < 0 ? NaN : x ** y)),
    radians: same('radians', (x) => (x * Math.PI) / 180),
    round: named('roundEven', 'round', (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x))),
    rsqrt: named('inversesqrt', 'inverseSqrt', (x) => 1 / Math.sqrt(x)),
    sign: same('sign', Math.sign, { whole: true }),
    sin: same('sin', Math.sin),
    sinh: same('sinh', Math.sinh),
    smoothstep: same(
        'smoothstep',
        (low, high, x) => {
            const t = Math.min(Math.max((x - low) / (high - low), 0), 1);
            return low >= high ? NaN : t * t * (3 - 2 * t);
        },
        { loose: { glsl: [0, 1] } }
    ),
    sqrt: same('sqrt', Math.sqrt),
    step: same('step', (edge, x) => Number(x >= edge), { loose: { glsl: [0] } }),
    tan: same('tan', Math.tan),
    tanh: same('tanh', Math.tanh),
    trunc: same('trunc', Math.trunc)
};

/** How fast a value changes between pixels. There is nothing to compare with while placing vertices. */
export const DERIVATIVES: Record<string, Record<Language, string>> = {
    ddx: { glsl: 'dFdx', wgsl: 'dpdx' },
    ddy: { glsl: 'dFdy', wgsl: 'dpdy' },
    ddx_coarse: { glsl: 'dFdx', wgsl: 'dpdx' },
    ddy_coarse: { glsl: 'dFdy', wgsl: 'dpdy' },
    ddx_fine: { glsl: 'dFdx', wgsl: 'dpdx' },
    ddy_fine: { glsl: 'dFdy', wgsl: 'dpdy' },
    fwidth: { glsl: 'fwidth', wgsl: 'fwidth' }
};

/** Written with other HLSL, because the other two languages have nothing like them. */
export const REWRITTEN: Record<string, { parameters: string[]; body: string }> = {
    clip: { parameters: ['x'], body: '' },
    log10: { parameters: ['x'], body: 'log(x) / 2.302585' },
    mad: { parameters: ['a', 'b', 'c'], body: 'a * b + c' },
    fma: { parameters: ['a', 'b', 'c'], body: 'a * b + c' },
    rcp: { parameters: ['x'], body: '1.0 / x' },
    ldexp: { parameters: ['x', 'e'], body: 'x * exp2(e)' },
    faceforward: { parameters: ['n', 'i', 'g'], body: 'dot(i, g) < 0.0 ? n : -n' },
    dst: { parameters: ['a', 'b'], body: 'float4(1.0, a.y * b.y, a.z, b.w)' },
    isnan: { parameters: ['x'], body: 'x != x' },
    isinf: { parameters: ['x'], body: 'abs(x) > 3.4e38' },
    isfinite: { parameters: ['x'], body: 'abs(x) <= 3.4e38' }
};

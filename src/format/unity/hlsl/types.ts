import type { Language } from '@/format/project';

export type Scalar = 'bool' | 'int' | 'uint' | 'float';

export type Type =
    /** With size 1, a single number. */
    | { kind: 'vector'; scalar: Scalar; size: number }
    /** Rows and columns as HLSL sees them. See `printType`. */
    | { kind: 'matrix'; rows: number; columns: number }
    | { kind: 'array'; of: Type; length: number }
    | { kind: 'struct'; name: string }
    /** A paired texture brings its own sampler. */
    | { kind: 'texture'; dimension: '2d' | 'array' | '3d' | 'cube'; paired: boolean }
    | { kind: 'sampler' }
    | { kind: 'void' };

export const vector = (size: number, scalar: Scalar = 'float'): Type => ({ kind: 'vector', scalar, size });
export const FLOAT = vector(1);
export const VOID: Type = { kind: 'void' };

const TEXTURES: Record<string, Type> = {
    '2D': { kind: 'texture', dimension: '2d', paired: false },
    '2DArray': { kind: 'texture', dimension: 'array', paired: false },
    '3D': { kind: 'texture', dimension: '3d', paired: false },
    Cube: { kind: 'texture', dimension: 'cube', paired: false },
    CUBE: { kind: 'texture', dimension: 'cube', paired: false }
};

/** Null for types that shaders here cannot have, such as buffers. */
export function readType(name: string): Type | null {
    if (name === 'void') return VOID;
    if (name === 'matrix') return { kind: 'matrix', rows: 4, columns: 4 };
    const numeric = /^(float|half|real|fixed|double|min16float|min10float|int|min16int|min12int|uint|min16uint|dword|bool)([1-4])?(?:x([1-4]))?$/.exec(name);
    if (numeric) {
        const [, base, first, second] = numeric;
        if (second) return { kind: 'matrix', rows: Number(first), columns: Number(second) };
        return vector(Number(first ?? 1), base === 'bool' ? 'bool' : /uint|dword/.test(base) ? 'uint' : /int/.test(base) ? 'int' : 'float');
    }
    if (/^(SamplerState|UnitySamplerState|sampler|sampler_state)$/.test(name)) return { kind: 'sampler' };
    const texture = /^(UnityTexture|[Tt]exture|sampler)(2D|2DArray|3D|Cube|CUBE)(_float|_half)?$/.exec(name);
    if (texture) return { ...TEXTURES[texture[2]], paired: !/^texture$/i.test(texture[1]) } as Type;
    return /^(RW|Structured|ByteAddress|Buffer|Texture|sampler|Sampler|string|vector)/.test(name) ? null : { kind: 'struct', name };
}

const VECTORS: Record<Language, Record<Scalar, [scalar: string, vector: (size: number) => string]>> = {
    glsl: {
        float: ['float', (size) => `vec${size}`],
        int: ['int', (size) => `ivec${size}`],
        uint: ['uint', (size) => `uvec${size}`],
        bool: ['bool', (size) => `bvec${size}`]
    },
    wgsl: {
        float: ['f32', (size) => `vec${size}f`],
        int: ['i32', (size) => `vec${size}i`],
        uint: ['u32', (size) => `vec${size}u`],
        bool: ['bool', (size) => `vec${size}<bool>`]
    }
};

/**
 * HLSL fills matrices by rows and the other two by columns. Keeping the rows of HLSL as columns here means that
 * m[i] and constructors stay the same, and that only the order of the products changes.
 */
export function printType(type: Type, language: Language): string {
    switch (type.kind) {
        case 'vector': {
            const [scalar, many] = VECTORS[language][type.scalar];
            return type.size === 1 ? scalar : many(type.size);
        }
        case 'matrix': {
            const size = type.rows === type.columns && language === 'glsl' ? `${type.rows}` : `${type.rows}x${type.columns}`;
            return language === 'glsl' ? `mat${size}` : `mat${size}f`;
        }
        case 'array':
            return language === 'glsl' ? `${printType(type.of, language)}[${type.length}]` : `array<${printType(type.of, language)}, ${type.length}>`;
        case 'struct':
            return type.name;
        case 'texture':
            return language === 'glsl' ? 'sampler2D' : 'texture_2d<f32>';
        case 'sampler':
            return 'sampler';
        case 'void':
            return 'void';
    }
}

export const sameType = (a: Type, b: Type): boolean => JSON.stringify(a) === JSON.stringify(b);

/** With as few digits as it takes to be the same 32-bit number, and always written as a decimal one. */
export function printNumber(value: number): string {
    let digits = 6;
    while (digits < 9 && Math.fround(Number(value.toPrecision(digits))) !== Math.fround(value)) digits++;
    const text = String(Number(value.toPrecision(digits)));
    return /[.e]/.test(text) ? text.replace(/^(-?\d+)e/, '$1.0e').replace('e+', 'e') : `${text}.0`;
}

/** Words that a variable cannot be called in one of the two languages, and names that the engine already uses. */
export const RESERVED = new Set(
    `alias and array as asm atomic attribute auto become bool bvec2 bvec3 bvec4 case cast catch centroid class common compile compute const const_assert
    const_cast continue continuing coherent crate default delete demote diagnostic discard do double dvec2 dvec3 dvec4 else enable enum explicit export extends
    extern external f16 f32 fallthrough false filter final fixed flat float fn for friend from fvec2 fvec3 fvec4 get goto groupshared half highp hvec2 hvec3 hvec4
    i32 if impl implements import in inline inout input int interface invariant isampler2D ivec2 ivec3 ivec4 layout let long loop lowp macro macro_rules
    mat2 mat3 mat4 match mediump meta mod module move mut mutable namespace new nil noexcept noinline noperspective null nullptr of operator out output override
    package partition pass patch pixelfragment precise precision premerge priv protected ptr pub public readonly ref regardless register reinterpret_cast require
    resource restrict return sampler sampler2D sampler3D samplerCube self set shared short signed sizeof smooth static static_assert static_cast std struct
    subroutine super superp switch target template texture_2d this thread_local throw trait true try type typedef typeid typename typeof u32 uint uniform union
    unless unorm unsafe unsigned unsized use using uvec2 uvec3 uvec4 var varying vec2 vec3 vec4 vec2f vec3f vec4f vec2i vec3i vec4i virtual void volatile wgsl where while with
    writeonly yield private snorm sample buffer main image active
    abs acos acosh all any asin asinh atan atan2 atanh bitcast ceil clamp cos cosh cross degrees determinant dFdx dFdy dot distance dpdx dpdy equal exp exp2
    faceforward floor fma fract fwidth greaterThan inverse inverseSqrt inversesqrt length lessThan log log2 matrixCompMult max min mix modf normalize not notEqual
    pow radians reflect refract reverseBits round roundEven saturate select sign sin sinh smoothstep sqrt step tan tanh texture texelFetch textureGrad textureLod textureSize
    textureLoad textureSample textureSampleLevel textureDimensions transpose trunc
    iTime iTimeDelta iFrame iRefreshRate iResolution iDate iMouse iScene iChannel0 iChannel1 iChannel2 iChannel3 iChannel4 iChannel5 iChannel6 iChannel7
    nearestSampler bilinearSampler trilinearSampler nearestRepeatSampler bilinearRepeatSampler trilinearRepeatSampler
    mainImage mainVertex mainFragment VertexInput Varyings MouseData SceneData`.split(/\s+/)
);

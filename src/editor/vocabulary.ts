import type { Language } from '@/format/project';

/** The words of each language, for coloring and suggesting them. */

const words = (text: string) => text.trim().split(/\s+/);

export const UNIFORMS = words('iTime iTimeDelta iFrame iRefreshRate iResolution iDate iMouse iScene iChannel0 iChannel1 iChannel2 iChannel3 VOLUME_SIZE');

const SHARED_FUNCTIONS = words(`abs acos asin atan ceil clamp cos cosh cross degrees determinant distance dot exp exp2 floor fract inverseSqrt length log log2
    max min mix normalize pow radians reflect refract round sign sin sinh smoothstep sqrt step tan tanh transpose trunc fwidth`);

export const VOCABULARY: Record<Language, { keywords: string[]; types: string[]; functions: string[] }> = {
    wgsl: {
        keywords: words(`alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override
            return struct switch true var while`),
        types: words(`array atomic bool f16 f32 i32 u32 ptr sampler texture_2d texture_3d texture_cube MouseData SceneData VertexInput Varyings
            vec2 vec3 vec4 vec2f vec3f vec4f vec2i vec3i vec4i vec2u vec3u vec4u
            mat2x2f mat2x3f mat2x4f mat3x2f mat3x3f mat3x4f mat4x2f mat4x3f mat4x4f`),
        functions: [
            ...SHARED_FUNCTIONS,
            ...words(`all any arrayLength atan2 atomicAdd atomicLoad atomicMax atomicMin atomicStore dpdx dpdy faceForward fma keyDown keyPressed keyState storageBarrier modf saturate select textureDimensions textureLoad textureSample textureSampleGrad
                textureSampleLevel textureStore workgroupBarrier nearestSampler bilinearSampler trilinearSampler nearestRepeatSampler bilinearRepeatSampler trilinearRepeatSampler`)
        ]
    },
    glsl: {
        keywords: words(`break case const continue default discard do else false flat for highp if in inout lowp mediump out precision return struct switch
            true uniform while`),
        types: words(`bool float int uint void sampler2D sampler3D samplerCube MouseData SceneData VertexInput Varyings vec2 vec3 vec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4
            bvec2 bvec3 bvec4 mat2 mat3 mat4 mat2x3 mat2x4 mat3x2 mat3x4 mat4x2 mat4x3`),
        functions: [
            ...SHARED_FUNCTIONS.filter((name) => name !== 'inverseSqrt'),
            ...words('all any dFdx dFdy equal faceforward greaterThan inverse inversesqrt keyDown keyPressed keyState lessThan mod modf not texelFetch texture textureGrad textureLod textureSize')
        ]
    }
};

export const NUMBER = /^(0[xX][\da-fA-F]+[iu]?|(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?[fhiuFU]?)/;

export type WordKind = 'keyword' | 'typeName' | 'function' | 'uniform';

export function wordKinds(language: Language): Map<string, WordKind> {
    const { keywords, types, functions } = VOCABULARY[language];
    return new Map<string, WordKind>([
        ...functions.map((word) => [word, 'function'] as const),
        ...types.map((word) => [word, 'typeName'] as const),
        ...keywords.map((word) => [word, 'keyword'] as const),
        ...UNIFORMS.map((word) => [word, 'uniform'] as const)
    ]);
}

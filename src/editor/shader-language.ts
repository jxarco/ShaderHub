import { completeAnyWord, completeFromList, type Completion } from '@codemirror/autocomplete';
import { HighlightStyle, LanguageSupport, StreamLanguage, syntaxHighlighting, type StringStream } from '@codemirror/language';
import { tags } from '@lezer/highlight';
import type { Language } from '@/format/project';

const words = (text: string) => text.trim().split(/\s+/);

const UNIFORMS = words('iTime iTimeDelta iFrame iRefreshRate iResolution iDate iMouse iScene iChannel0 iChannel1 iChannel2 iChannel3');

const SHARED_FUNCTIONS = words(`abs acos asin atan ceil clamp cos cosh cross degrees determinant distance dot exp exp2 floor fract inverseSqrt length log log2
    max min mix normalize pow radians reflect refract round sign sin sinh smoothstep sqrt step tan tanh transpose trunc fwidth`);

const VOCABULARY: Record<Language, { keywords: string[]; types: string[]; functions: string[] }> = {
    wgsl: {
        keywords: words(`alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override
            return struct switch true var while`),
        types: words(`array atomic bool f16 f32 i32 u32 ptr sampler texture_2d MouseData SceneData VertexInput Varyings
            vec2 vec3 vec4 vec2f vec3f vec4f vec2i vec3i vec4i vec2u vec3u vec4u
            mat2x2f mat2x3f mat2x4f mat3x2f mat3x3f mat3x4f mat4x2f mat4x3f mat4x4f`),
        functions: [
            ...SHARED_FUNCTIONS,
            ...words(`all any arrayLength atan2 dpdx dpdy faceForward fma modf saturate select textureDimensions textureLoad textureSample textureSampleGrad
                textureSampleLevel nearestSampler bilinearSampler trilinearSampler nearestRepeatSampler bilinearRepeatSampler trilinearRepeatSampler`)
        ]
    },
    glsl: {
        keywords: words(`break case const continue default discard do else false flat for highp if in inout lowp mediump out precision return struct switch
            true uniform while`),
        types: words(`bool float int uint void sampler2D MouseData SceneData VertexInput Varyings vec2 vec3 vec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4
            bvec2 bvec3 bvec4 mat2 mat3 mat4 mat2x3 mat2x4 mat3x2 mat3x4 mat4x2 mat4x3`),
        functions: [
            ...SHARED_FUNCTIONS.filter((name) => name !== 'inverseSqrt'),
            ...words('all any dFdx dFdy equal faceforward greaterThan inverse inversesqrt lessThan mod modf not texelFetch texture textureGrad textureLod textureSize')
        ]
    }
};

const NUMBER = /^(0[xX][\da-fA-F]+[iu]?|(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?[fhiuFU]?)/;

function createParser(language: Language) {
    const { keywords, types, functions } = VOCABULARY[language];
    const kinds = new Map<string, string>([
        ...functions.map((word) => [word, 'function'] as const),
        ...types.map((word) => [word, 'typeName'] as const),
        ...keywords.map((word) => [word, 'keyword'] as const),
        ...UNIFORMS.map((word) => [word, 'uniform'] as const)
    ]);

    return StreamLanguage.define<{ comment: boolean }>({
        name: language,
        startState: () => ({ comment: false }),
        token(stream: StringStream, state) {
            if (state.comment || stream.match('/*')) {
                state.comment = !stream.match(/^.*?\*\//);
                if (state.comment) stream.skipToEnd();
                return 'comment';
            }
            if (stream.eatSpace()) return null;
            if (stream.match('//')) {
                stream.skipToEnd();
                return 'comment';
            }
            if (stream.match(/^[#@][a-zA-Z_]+/)) return 'keyword';
            // A field such as in.normal is never a keyword or a function
            if (stream.match(/^\.[a-zA-Z_]\w*/)) return null;
            if (stream.match(NUMBER)) return 'number';
            const word = stream.match(/^[a-zA-Z_]\w*/) as RegExpMatchArray | null;
            if (word) return kinds.get(word[0]) ?? null;
            stream.next();
            return null;
        },
        tokenTable: { uniform: tags.special(tags.variableName), function: tags.standard(tags.variableName) },
        languageData: {
            commentTokens: { line: '//', block: { open: '/*', close: '*/' } },
            closeBrackets: { brackets: ['(', '[', '{'] },
            indentOnInput: /^\s*\}$/
        }
    });
}

// Colors live in index.css so both themes share this style
const highlighting = syntaxHighlighting(
    HighlightStyle.define([
        { tag: tags.keyword, color: 'var(--code-keyword)' },
        { tag: tags.typeName, color: 'var(--code-type)' },
        { tag: tags.number, color: 'var(--code-number)' },
        { tag: tags.comment, color: 'var(--code-comment)' },
        { tag: tags.special(tags.variableName), color: 'var(--code-uniform)' },
        { tag: tags.standard(tags.variableName), color: 'var(--code-builtin)' }
    ])
);

function createSupport(language: Language) {
    const parser = createParser(language);
    const { keywords, types, functions } = VOCABULARY[language];
    const options: Completion[] = [
        ...UNIFORMS.map((label) => ({ label, type: 'variable', boost: 2 })),
        ...functions.map((label) => ({ label, type: 'function', boost: 1 })),
        ...types.map((label) => ({ label, type: 'type' })),
        ...keywords.map((label) => ({ label, type: 'keyword' }))
    ];
    return new LanguageSupport(parser, [
        highlighting,
        parser.data.of({ autocomplete: completeFromList(options) }),
        parser.data.of({ autocomplete: completeAnyWord })
    ]);
}

const SUPPORT: Record<Language, LanguageSupport> = { wgsl: createSupport('wgsl'), glsl: createSupport('glsl') };

export const shaderLanguage = (language: Language) => SUPPORT[language];

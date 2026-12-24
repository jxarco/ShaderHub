import { isRecord, list, number, type Json } from './graph';

/**
 * What each node of Shader Graph does, as HLSL. In the texts, $0 is the value of the slot with that id, $D the size
 * of the vectors of the node, and $s the shared value. The rest of the names are from library.ts.
 */

/** Data of the model at each point, which nodes ask for by name. */
export type Need =
    | 'uv' | 'position' | 'viewPosition' | 'normal' | 'viewNormal' | 'tangent' | 'viewTangent' | 'bitangent' | 'viewBitangent' | 'viewDirection' | 'viewSpaceDirection' | 'tangentViewDirection'
    | 'screen' | 'frontFace' | 'vertexIndex';

export interface NodeView {
    /** The value of an input, with the type its slot asks for. */
    input(id: number): string;
    /** What is connected to an input before any conversion, or its own value. */
    source(id: number): { text: string; type: string };
    connected(id: number): boolean;
    /** Of the vectors, or the matrices, that adapt to what is connected. */
    size: number;
    version: number;
    raw: Json;
    need(name: Need): string;
    /** The texture of an input and the sampler to read it with. Null when it has none. */
    texture(texture: number, sampler?: number): { image: string; sampler: string } | null;
    /** What to show instead of a texture that is not there. */
    blank(texture: number): string;
    /** What is behind the model. */
    scene(): void;
    report(message: string): void;
}

type Text = string | ((node: NodeView) => string);

export interface NodeSpec {
    outputs: Record<number, Text>;
    /** Calculated once for all the outputs. */
    shared?: { type: Text; value: Text };
    /** The size of an output, when it is not the one of its slot. */
    size?: (node: NodeView) => number;
}

const one = (output: number, value: Text): NodeSpec => ({ outputs: { [output]: value } });
const parts = (value: Text, ids: number[], type = 'float4'): NodeSpec => ({ shared: { type, value }, outputs: Object.fromEntries(ids.map((id, i) => [id, i ? `$s.${'rgba'[i - 1]}` : '$s'])) });
const field = (node: NodeView, name: string, fallback = 0) => number(node.raw[name], fallback);
const pick = (name: string, options: string[], fallback = 0) => (node: NodeView) => options[field(node, name, fallback)] ?? options[fallback];
const float = (value: number) => `${Number(value.toPrecision(8))}`;
const vectorOf = (value: unknown, keys: string[]) => keys.map((key) => float(number(isRecord(value) ? value[key] : 0)));
const flag = (node: NodeView, name: string) => (node.raw[name] === true ? '1.0' : '0.0');

/** Object, View, World, Tangent, Absolute World and Screen. Here models do not move, so three of them are the same. */
const VIEW = 1;
const TANGENT = 3;
const SCREEN = 5;
const isWorld = (space: number) => ![VIEW, TANGENT, SCREEN].includes(space);

export function directionIn(node: Pick<NodeView, 'need'>, name: 'normal' | 'tangent' | 'bitangent' | 'viewDirection', space: number): string {
    if (space === TANGENT) return name === 'viewDirection' ? node.need('tangentViewDirection') : { normal: 'float3(0.0, 0.0, 1.0)', tangent: 'float3(1.0, 0.0, 0.0)', bitangent: 'float3(0.0, 1.0, 0.0)' }[name];
    if (space === VIEW) return node.need(({ normal: 'viewNormal', tangent: 'viewTangent', bitangent: 'viewBitangent', viewDirection: 'viewSpaceDirection' } as const)[name]);
    return node.need(name);
}

export const positionIn = (node: Pick<NodeView, 'need'>, space: number) => (space === TANGENT ? 'float3(0.0, 0.0, 0.0)' : node.need(space === VIEW ? 'viewPosition' : 'position'));

/** Default, Raw, Center, Tiled and Pixel. */
export function screenPosition(node: Pick<NodeView, 'need'>, mode: number): string {
    const screen = node.need('screen');
    const at = `${screen}.xy / ${screen}.w`;
    return (
        [
            `float4(${at}, 0.0, 0.0)`,
            screen,
            `float4(${at} * 2.0 - 1.0, 0.0, 0.0)`,
            `float4(frac((${at} * 2.0 - 1.0) * float2(iResolution.x / iResolution.y, 1.0)), 0.0, 0.0)`,
            `float4(${at} * iResolution, 0.0, 0.0)`
        ][mode] ?? `float4(${at}, 0.0, 0.0)`
    );
}

const basis = (node: NodeView) => `float3x3(${node.need('tangent')}, ${node.need('bitangent')}, ${node.need('normal')})`;

/** Kind 0 is a position, 1 a direction and 2 a normal. */
function transform(node: NodeView, value: string, from: number, to: number, kind: number, normalize: boolean): string {
    if (from === to || (isWorld(from) && isWorld(to))) return kind !== 0 && normalize ? `SafeNormalize(${value})` : value;
    if (!isWorld(from) && !isWorld(to)) return transform(node, transform(node, value, from, 2, kind, false), 2, to, kind, normalize);
    if (isWorld(from)) {
        if (to === VIEW) return kind === 0 ? `TransformWorldToView(${value})` : `TransformWorldToViewDir(${value}, ${normalize})`;
        if (to === SCREEN) return kind === 0 ? `float3(ScreenOf(${value}), 0.0)` : `float3(TransformWorldToViewDir(${value}, true).xy * 0.5 + 0.5, 0.0)`;
        return kind === 0 ? `mul(${basis(node)}, ${value} - ${node.need('position')})` : `TransformWorldToTangent(${value}, ${basis(node)}, ${normalize})`;
    }
    if (from === VIEW) return kind === 0 ? `TransformViewToWorld(${value})` : `TransformViewToWorldDir(${value}, ${normalize})`;
    if (from === SCREEN) return `ComputeWorldSpacePosition((${value}).xy, (${value}).z, IdentityMatrix())`;
    return kind === 0 ? `(mul(${value}, ${basis(node)}) + ${node.need('position')})` : `TransformTangentToWorld(${value}, ${basis(node)}, ${normalize})`;
}

function transformNode(node: NodeView): string {
    const conversion = isRecord(node.raw.m_Conversion) ? node.raw.m_Conversion : {};
    const [from, to] = [number(conversion.from), number(conversion.to, 2)];
    let kind = field(node, 'm_ConversionType');
    let normalize = node.raw.m_Normalize !== false;
    if (node.version < 2) {
        // Until 2021.2 directions were always normalized, except from and to the view
        if (from === TANGENT || to === TANGENT) kind = kind === 0 && from !== TANGENT ? 1 : kind;
        normalize = from !== VIEW && to !== VIEW && from !== to;
    }
    return transform(node, node.input(0), from, to, kind, normalize);
}

const BLENDS = [
    '1.0 - (1.0 - $1) / ($0 + 1e-12)',
    'min($1, $0)',
    'abs($1 - $0)',
    '$0 / (1.0 - clamp($1, 0.000001, 0.999999))',
    '$0 / ($1 + 1e-12)',
    '$1 + $0 - 2.0 * $1 * $0',
    'lerp(1.0 - 2.0 * (1.0 - $0) * (1.0 - $1), 2.0 * $0 * $1, step($1, 0.5))',
    'step(1.0 - $0, $1)',
    'max($1, $0)',
    '$0 + $1 - 1.0',
    '$0 + $1',
    'lerp(min($0 + 2.0 * ($1 - 0.5), 1.0), max($0 + 2.0 * $1 - 1.0, 0.0), 1.0 - step(0.5, $1))',
    '$1 + 2.0 * $0 - 1.0',
    '$0 * $1',
    '1.0 - abs(1.0 - $1 - $0)',
    'lerp(1.0 - 2.0 * (1.0 - $0) * (1.0 - $1), 2.0 * $0 * $1, step($0, 0.5))',
    'lerp(min(2.0 * $0, $1), max(2.0 * ($0 - 0.5), $1), step(0.5, $1))',
    '1.0 - (1.0 - $1) * (1.0 - $0)',
    'lerp(2.0 * $0 * $1 + $0 * $0 * (1.0 - 2.0 * $1), sqrt($0) * (2.0 * $1 - 1.0) + 2.0 * $0 * (1.0 - $1), step(0.5, $1))',
    '$0 - $1',
    'lerp(1.0 - (1.0 - $1) / (2.0 * clamp($0, 0.000001, 0.999999)), $1 / (2.0 * (1.0 - clamp($0, 0.000001, 0.999999))), step(0.5, $0))',
    '$1'
];

const METALS = ['0.560, 0.570, 0.580', '0.972, 0.960, 0.915', '0.913, 0.921, 0.925', '1.000, 0.766, 0.336', '0.955, 0.637, 0.538', '0.550, 0.556, 0.554', '0.660, 0.609, 0.526', '0.542, 0.497, 0.449', '0.662, 0.655, 0.634', '0.672, 0.637, 0.585'];

/** A name for each letter: the channels of old swizzles are numbers. */
const swizzle = (node: NodeView) => (typeof node.raw._maskInput === 'string' ? node.raw._maskInput : ['m_RedChannel', 'm_GreenChannel', 'm_BlueChannel', 'm_AlphaChannel'].map((name, i) => 'rgba'[field(node, name, i)] ?? 'r').join(''));
const sizeOfType = (type: string) => Number(/^(?:float|bool|int)([2-4])?$/.exec(type)?.[1] ?? 1);

/** The first letters of a value. A single number has none. */
const component = ({ text: value, type }: { text: string; type: string }, i: number) => {
    const size = sizeOfType(type);
    if (i >= size) return '0.0';
    return size === 1 ? value : `${value}.${'rgba'[i]}`;
};

const mask = (node: NodeView, names: string[]) => names.slice(0, node.size).map((name) => flag(node, name));
const CHANNELS = ['m_RedChannel', 'm_GreenChannel', 'm_BlueChannel', 'm_AlphaChannel'];

function sampleTexture(ids: { texture: number; uv: number; sampler: number; bias?: number; lod?: number; dx?: number; dy?: number }, always?: 'lod') {
    return (node: NodeView): string => {
        const found = node.texture(ids.texture, ids.sampler);
        const normal = field(node, 'm_TextureType') === 1;
        if (!found) return normal ? 'float4(0.0, 0.0, 1.0, 1.0)' : node.blank(ids.texture);
        const { image, sampler } = found;
        const mode = always ? 1 : field(node, 'm_MipSamplingMode');
        const uv = node.input(ids.uv);
        const sample =
            mode === 1 && ids.lod !== undefined ? `${image}.SampleLevel(${sampler}, ${uv}, ${node.input(ids.lod)})`
            : mode === 2 && ids.dx !== undefined && ids.dy !== undefined ? `${image}.SampleGrad(${sampler}, ${uv}, ${node.input(ids.dx)}, ${node.input(ids.dy)})`
            : mode === 3 && ids.bias !== undefined ? `${image}.SampleBias(${sampler}, ${uv}, ${node.input(ids.bias)})`
            : `${image}.Sample(${sampler}, ${uv})`;
        return normal ? `float4(UnpackNormal(${sample}), 1.0)` : sample;
    };
}

const gather = (node: NodeView): string => {
    const found = node.texture(1, 3);
    if (!found) return node.blank(1);
    const { image } = found;
    const corners = ['-0.5, 0.5', '0.5, 0.5', '0.5, -0.5', '-0.5, -0.5'];
    return `float4(${corners.map((corner) => `${image}.SampleLevel(${found.sampler}, (floor(${node.input(2)} * ${image}.texelSize.zw + float2(${corner})) + ${node.input(4)} + 0.5) * ${image}.texelSize.xy, 0.0).r`).join(', ')})`;
};

const depth = (node: NodeView, uv: string): string => {
    node.scene();
    const eye = `SceneEyeDepth((${uv}).xy)`;
    return [`(${eye} * 0.023)`, `DepthOfEye(${eye})`, eye][field(node, 'm_DepthSamplingMode')] ?? eye;
};

const sceneColor = (output: number) => one(output, (node) => {
    node.scene();
    return 'SampleSceneColor(($0).xy)';
});

const COLOR_SPACES: Record<string, string> = {
    '0 1': 'SRGBToLinear($0)', '0 2': 'RgbToHsv($0)', '1 0': 'LinearToSRGB($0)', '1 2': 'RgbToHsv(LinearToSRGB($0))', '2 0': 'HsvToRgb($0)', '2 1': 'SRGBToLinear(HsvToRgb($0))'
};

function gradient(raw: Json): string {
    const colors = list(raw.m_SerializableColorKeys).map((key) => vectorOf(key, ['x', 'y', 'z', 'w']));
    const alphas = list(raw.m_SerializableAlphaKeys).map((key) => vectorOf(key, ['x', 'y']));
    return gradientValue(number(raw.m_SerializableMode), colors, alphas);
}

export function gradientValue(mode: number, colors: string[][], alphas: string[][]): string {
    const fill = (keys: string[][], empty: string[]) => Array.from({ length: 8 }, (_, i) => `float${empty.length}(${(keys[i] ?? empty).join(', ')})`).join(', ');
    return `{ ${mode}, ${Math.min(colors.length, 8)}, ${Math.min(alphas.length, 8)}, { ${fill(colors, ['0.0', '0.0', '0.0', '1.0'])} }, { ${fill(alphas, ['1.0', '1.0'])} } }`;
}

const SPECS: Record<string, NodeSpec> = {
    // Basic values
    Boolean: one(0, (node) => String(node.raw.m_Value === true)),
    Color: one(0, (node) => {
        const color = isRecord(node.raw.m_Color) ? node.raw.m_Color : {};
        const values = vectorOf(color.color ?? color, ['r', 'g', 'b', 'a']);
        const high = number(color.mode) === 1 && node.version > 0;
        return high ? `float4(${values.join(', ')})` : `float4(SRGBToLinear(float3(${values.slice(0, 3).join(', ')})), ${values[3]})`;
    }),
    Constant: one(0, pick('m_constant', ['3.1415926', '6.2831853', '1.618034', '2.718282', '1.414214'])),
    Integer: one(0, (node) => float(field(node, 'm_Value'))),
    Slider: one(0, (node) => vectorOf(node.raw.m_Value, ['x'])[0]),
    Time: { outputs: { 0: 'iTime', 1: 'sin(iTime)', 2: 'cos(iTime)', 3: 'iTimeDelta', 4: 'iTimeDelta' } },
    Vector1: one(0, (node) => (node.source(1).text ? '$1' : float(field(node, 'm_Value')))),
    Vector2: one(0, 'float2($1, $2)'),
    Vector3: one(0, 'float3($1, $2, $3)'),
    Vector4: one(0, 'float4($1, $2, $3, $4)'),
    Matrix2: one(0, (node) => `float2x2(${['m_Row0', 'm_Row1'].flatMap((row) => vectorOf(node.raw[row], ['x', 'y'])).join(', ')})`),
    Matrix3: one(0, (node) => `float3x3(${['m_Row0', 'm_Row1', 'm_Row2'].flatMap((row) => vectorOf(node.raw[row], ['x', 'y', 'z'])).join(', ')})`),
    Matrix4: one(0, (node) => `float4x4(${['m_Row0', 'm_Row1', 'm_Row2', 'm_Row3'].flatMap((row) => vectorOf(node.raw[row], ['x', 'y', 'z', 'w'])).join(', ')})`),
    Gradient: one(0, (node) => gradient(node.raw)),
    SampleGradient: one(2, 'GradientAt($0, $1)'),
    Blackbody: one(1, 'ColorBlackbody($0)'),
    DielectricSpecular: one(0, (node) => {
        const material = isRecord(node.raw.m_Material) ? node.raw.m_Material : {};
        const index = number(material.indexOfRefraction, 1);
        return [`lerp(0.034, 0.048, ${float(number(material.range, 0.5))})`, '0.03', '0.02', '0.018', '0.04', float(((index - 1) / (index + 1)) ** 2)][number(material.type)] ?? '0.04';
    }),
    MetalReflectance: one(0, (node) => `float3(${METALS[field(node, 'm_Material')] ?? METALS[0]})`),

    // The model and the screen
    Position: one(0, (node) => positionIn(node, field(node, 'm_Space', 2))),
    NormalVector: one(0, (node) => directionIn(node, 'normal', field(node, 'm_Space', 2))),
    TangentVector: one(0, (node) => directionIn(node, 'tangent', field(node, 'm_Space', 2))),
    BitangentVector: one(0, (node) => directionIn(node, 'bitangent', field(node, 'm_Space', 2))),
    ViewDirection: one(0, (node) => directionIn(node, 'viewDirection', field(node, 'm_Space', 2))),
    ViewVector: one(0, (node) => {
        const space = field(node, 'm_Space', 2);
        if (space === VIEW) return `-${node.need('viewPosition')}`;
        const away = `CameraPosition() - ${node.need('position')}`;
        return space === TANGENT ? `mul(${basis(node)}, ${away})` : away;
    }),
    UV: one(0, (node) => `float4(${node.need('uv')}, 0.0, 0.0)`),
    VertexColor: one(0, 'float4(1.0, 1.0, 1.0, 1.0)'),
    VertexID: one(0, (node) => node.need('vertexIndex')),
    InstanceID: one(0, '0.0'),
    ScreenPosition: one(0, (node) => screenPosition(node, field(node, 'm_ScreenSpaceType'))),
    Screen: { outputs: { 0: 'iResolution.x', 1: 'iResolution.y' } },
    Camera: { outputs: { 0: 'CameraPosition()', 1: 'GetViewForwardDir()', 2: '0.0', 3: '0.0434783', 4: '43.4783', 5: '1.0', 6: '1.0', 7: '1.0' } },
    Object: { outputs: { 0: 'float3(0.0, 0.0, 0.0)', 1: 'float3(1.0, 1.0, 1.0)', 2: 'float3(-0.5, -0.5, -0.5)', 3: 'float3(0.5, 0.5, 0.5)', 4: 'float3(1.0, 1.0, 1.0)' } },
    EyeIndex: one(0, '0.0'),
    IsFrontFace: one(0, (node) => node.need('frontFace')),
    TransformationMatrix: one(0, (node) => {
        // Older graphs have another list: model and view, view, projection, both, and four more of the model
        const old = field(node, 'm_matrix', -1);
        const matrix = old >= 0 && node.raw.m_MatrixType === undefined ? [0, 2, 4, 6, 0, 0, 0, 1][old] : field(node, 'm_MatrixType');
        return ['UNITY_MATRIX_M', 'UNITY_MATRIX_I_M', 'UNITY_MATRIX_V', 'UNITY_MATRIX_I_V', 'UNITY_MATRIX_P', 'UNITY_MATRIX_I_P', 'UNITY_MATRIX_VP', 'UNITY_MATRIX_I_VP'][matrix ?? 0] ?? 'UNITY_MATRIX_M';
    }),

    // What surrounds the model
    Ambient: { outputs: { 0: 'SampleSH(float3(0.0, 1.0, 0.0))', 1: 'SampleSH(float3(1.0, 0.0, 0.0))', 2: 'SampleSH(float3(0.0, -1.0, 0.0))' } },
    BakedGI: one(1, 'SampleSH($0)'),
    MainLightDirection: one(0, '-MainLightDirection()'),
    MainLightData: { outputs: { 0: 'GetMainLight().color', 1: 'MainLightDirection()', 2: '1.0', 3: 'MainLightDirection()' } },
    ReflectionProbe: one(3, 'GraphSky(reflect(-$0, $1), $2).rgb'),
    Fog: { outputs: { 0: 'float4(0.5, 0.55, 0.6, 1.0)', 1: '0.0' } },
    SceneColor: sceneColor(1),
    HDSceneColor: sceneColor(2),
    CustomColorBuffer: one(1, (node) => {
        node.scene();
        return 'float4(SampleSceneColor(($0).xy), 1.0)';
    }),
    UniversalSampleBuffer: one(2, (node) => {
        node.scene();
        // Normal, motion vectors and the picture so far
        return ['float4(SampleSceneNormals(($0).xy), 1.0)', 'float4(0.0, 0.0, 0.0, 0.0)'][field(node, 'm_BufferType')] ?? 'float4(SampleSceneColor(($0).xy), 1.0)';
    }),
    HDSampleBuffer: one(2, (node) => {
        node.scene();
        const [type, size] = [field(node, 'm_BufferType'), node.source(2).type];
        const color = 'float4(SampleSceneColor(($0).xy), 1.0)';
        const value = type === 0 ? 'float4(SampleSceneNormals(($0).xy), 1.0)' : type === 1 ? 'float4(0.5, 0.5, 0.5, 0.5)' : type === 2 ? 'float4(0.0, 0.0, 0.0, 0.0)' : color;
        return size === 'float4' ? value : `(${value}).${'xyzw'.slice(0, sizeOfType(size))}`;
    }),
    SceneDepth: one(1, (node) => depth(node, node.input(0))),
    HDSceneDepth: one(2, (node) => depth(node, node.input(0))),
    CustomDepthBuffer: one(1, (node) => depth(node, node.input(0))),
    SceneDepthDifference: one(0, (node) => {
        const eye = `-${node.need('viewPosition')}.z`;
        const here = [`(${eye} * 0.023)`, `DepthOfEye(${eye})`, `(${eye})`][field(node, 'm_DepthSamplingMode')] ?? eye;
        return `${depth(node, node.input(1))} - ${here}`;
    }),
    HDSceneDepthDifference: one(0, (node) => `${depth(node, node.input(1))} - (-${node.need('viewPosition')}.z)`),
    Exposure: one(0, 'float3(1.0, 1.0, 1.0)'),
    Emission: one(0, '$1 * $2'),
    DiffusionProfile: one(0, '0.0'),
    HDFresnelEquation: one(5, 'pow(1.0 - saturate($0), 5.0)'),

    // Textures
    SampleTexture2D: parts(sampleTexture({ texture: 1, uv: 2, sampler: 3, bias: 8, lod: 9, dx: 10, dy: 11 }), [0, 4, 5, 6, 7]),
    Texture2D: parts(sampleTexture({ texture: 1, uv: 2, sampler: 3 }), [0, 4, 5, 6, 7]),
    SampleTexture2DLOD: parts(sampleTexture({ texture: 1, uv: 2, sampler: 3, lod: 4 }, 'lod'), [0, 5, 6, 7, 8]),
    SampleTexture2DArray: parts(sampleTexture({ texture: 1, uv: 2, sampler: 3, bias: 9, lod: 10, dx: 11, dy: 12 }), [0, 4, 5, 6, 7]),
    SampleTexture3D: parts((node) => {
        node.report('3D textures are replaced with noise');
        return 'GraphVolume($2)';
    }, [0, 5, 6, 7, 8]),
    SampleCubemap: one(0, 'GraphSky(reflect(-$2, $3), $4)'),
    SampleRawCubemap: one(0, 'GraphSky($2, $4)'),
    GatherTexture2D: parts(gather, [0, 5, 6, 7, 8]),
    CalculateLevelOfDetailTexture2D: one(0, (node) => {
        const found = node.texture(1, 3);
        if (!found) return '0.0';
        const uv = `$2 * ${found.image}.texelSize.zw`;
        return `max(0.5 * log2(max(dot(ddx(${uv}), ddx(${uv})), dot(ddy(${uv}), ddy(${uv})))), 0.0)`;
    }),
    Texture2DProperties: {
        outputs: Object.fromEntries([[0, 'z'], [2, 'w'], [3, 'x'], [4, 'y']].map(([id, letter]) => [id, (node: NodeView) => {
            const found = node.texture(1);
            return found ? `${found.image}.texelSize.${letter}` : 'zw'.includes(letter as string) ? '1.0' : '1.0';
        }]))
    },
    NormalFromTexture: one(5, (node) => {
        const found = node.texture(0, 2);
        return found ? `NormalFromImage(${found.image}, $1, $3, $4)` : 'float3(0.0, 0.0, 1.0)';
    }),
    NormalCreate: one(5, (node) => {
        const found = node.texture(0, 2);
        return found ? `NormalFromImage(${found.image}, $1, $3, $4)` : 'float3(0.0, 0.0, 1.0)';
    }),
    Triplanar: one(0, (node) => {
        const found = node.texture(1, 2);
        const normal = field(node, 'm_TextureType') === 1;
        if (!found) return normal ? 'float4(0.0, 0.0, 1.0, 1.0)' : node.blank(1);
        const call = `(${found.image}, $3, $4, $5, $6)`;
        return normal ? `float4(${transform(node, `TriplanarNormal${call}`, field(node, 'm_InputSpace', 4), field(node, 'm_NormalOutputSpace', TANGENT), 2, true)}, 1.0)` : `TriplanarSample${call}`;
    }),
    ParallaxMapping: one(0, (node) => {
        const found = node.texture(1, 2);
        return found ? `$4 + UvParallax(${found.image}.Sample(${found.sampler}, $4).${'rgba'[field(node, 'm_Channel', 1)] ?? 'g'}, $3 * 0.01, ${node.need('tangentViewDirection')})` : '$4';
    }),
    ParallaxOcclusionMapping: {
        shared: {
            type: 'float3',
            value: (node) => {
                const found = node.texture(2, 3);
                const channel = ['1.0, 0.0, 0.0, 0.0', '0.0, 1.0, 0.0, 0.0', '0.0, 0.0, 1.0, 0.0', '0.0, 0.0, 0.0, 1.0'][field(node, 'm_Channel')];
                const uv = node.source(10).text ? '($6 * $10 + $11)' : '$6';
                return found ? `UvParallaxOcclusion(${found.image}, float4(${channel}), ${uv}, ${node.need('tangentViewDirection')}, float2($4, $4) * 0.01, $5, $7, $8)` : `float3(${uv}, 1.0)`;
            }
        },
        outputs: { 0: '(1.0 - $s.z) * $4 * 0.01', 1: '$s.xy' }
    },

    // Colors
    ChannelMixer: one(1, (node) => {
        const mixer = isRecord(node.raw.m_ChannelMixer) ? node.raw.m_ChannelMixer : {};
        return `float3(${['outRed', 'outGreen', 'outBlue'].map((name) => `dot($0, float3(${vectorOf(mixer[name], ['x', 'y', 'z']).join(', ')}))`).join(', ')})`;
    }),
    Contrast: one(2, '($0 - 0.217637641) * $1 + 0.217637641'),
    Hue: one(2, (node) => (field(node, 'm_HueMode') === 0 ? 'ColorHue($0, $1 / 360.0)' : 'ColorHue($0, $1)')),
    InvertColors: one(1, (node) => (node.size === 1 ? `abs(${mask(node, CHANNELS)[0]} - $0)` : `abs(float$D(${mask(node, CHANNELS).join(', ')}) - $0)`)),
    ReplaceColor: one(4, 'lerp($2, $0, saturate((distance($1, $0) - $3) / max($5, 0.00001)))'),
    Saturation: one(2, 'lerp(Luminance($0).xxx, $0, $1)'),
    WhiteBalance: one(3, 'ColorWhiteBalance($0, $1, $2)'),
    Blend: one(2, (node) => `lerp($0, ${BLENDS[field(node, 'm_BlendMode', 15)] ?? BLENDS[15]}, $3)`),
    Dither: one(2, '$0 - PatternDither($1)'),
    FadeTransition: one(0, 'saturate($2 * ($3 + 1.0) + ($1 - 1.0) * $3)'),
    ChannelMask: one(1, (node) => {
        const bits = field(node, 'm_ChannelMask', -1);
        if (bits === -1 || bits >= 2 ** node.size) return '$0';
        return node.size === 1 ? (bits & 1 ? '$0' : '0.0') : `$0 * float$D(${Array.from({ length: node.size }, (_, i) => (bits & (1 << i) ? '1.0' : '0.0')).join(', ')})`;
    }),
    ColorMask: one(3, 'saturate(1.0 - (distance($1, $0) - $2) / max($4, 0.00001))'),
    ColorspaceConversion: one(1, (node) => {
        const conversion = isRecord(node.raw.m_Conversion) ? node.raw.m_Conversion : {};
        return COLOR_SPACES[`${number(conversion.from)} ${number(conversion.to)}`] ?? '$0';
    }),

    // Normals
    NormalBlend: one(2, (node) => (field(node, 'm_BlendMode') === 1 ? 'BlendNormalRNM($0, $1)' : 'SafeNormalize(float3($0.rg + $1.rg, $0.b * $1.b))')),
    NormalFromHeight: one(1, (node) => {
        const world = `NormalFromSlope($0, ${node.connected(2) || node.source(2).text ? '$2' : '0.01'}, ${node.need('position')}, ${node.need('normal')})`;
        return field(node, 'm_OutputSpace') === 1 ? world : `TransformWorldToTangent(${world}, ${basis(node)})`;
    }),
    NormalReconstructZ: one(2, 'normalize(float3($0, sqrt(1.0 - saturate(dot($0, $0)))))'),
    NormalStrength: one(2, 'float3($0.rg * $1, lerp(1.0, $0.b, saturate($1)))'),
    NormalUnpack: one(1, 'UnpackNormal($0)'),
    SurfaceGradientResolveNormal: one(2, '$0'),

    // Channels
    AppendVector: { outputs: { 2: (node) => `float${appendSize(node)}(${appendParts(node)})` }, size: (node) => appendSize(node) },
    Combine: { outputs: { 4: 'float4($0, $1, $2, $3)', 5: 'float3($0, $1, $2)', 6: 'float2($0, $1)' } },
    Flip: one(1, (node) => (node.size === 1 ? `$0 * ${node.raw.m_RedChannel === true ? '-1.0' : '1.0'}` : `$0 * float$D(${CHANNELS.slice(0, node.size).map((name) => (node.raw[name] === true ? '-1.0' : '1.0')).join(', ')})`)),
    Split: { outputs: Object.fromEntries([1, 2, 3, 4].map((id, i) => [id, (node: NodeView) => component(node.source(0), i)])) },
    Swizzle: {
        size: (node) => (typeof node.raw._maskInput === 'string' ? Math.min(Math.max(node.raw._maskInput.length, 1), 4) : node.size),
        outputs: {
            1: (node) => {
                const source = node.source(0);
                const letters = [...swizzle(node).toLowerCase()].slice(0, typeof node.raw._maskInput === 'string' ? 4 : node.size);
                const places = letters.map((letter) => Math.max('xyzwrgba'.indexOf(letter), 0) % 4);
                const size = sizeOfType(source.type);
                if (places.some((place) => place >= size)) return letters.length === 1 ? component(source, places[0]) : `float${letters.length}(${places.map((place) => component(source, place)).join(', ')})`;
                return `${source.text}.${places.map((place) => 'xyzw'[place]).join('')}`;
            }
        }
    },

    // Math
    Absolute: one(1, 'abs($0)'),
    Exponential: one(1, pick('m_ExponentialBase', ['exp($0)', 'exp2($0)'])),
    Length: one(1, 'length($0)'),
    Log: one(1, pick('m_LogBase', ['log($0)', 'log2($0)', 'log10($0)'])),
    Modulo: one(2, 'fmod($0, $1)'),
    Negate: one(1, '-$0'),
    Normalize: one(1, 'normalize($0)'),
    Posterize: one(2, 'floor($0 * $1) / $1'),
    Reciprocal: one(1, '1.0 / $0'),
    ReciprocalSquareRoot: one(1, 'rsqrt($0)'),
    Add: one(2, '$0 + $1'),
    Divide: one(2, '$0 / $1'),
    Multiply: one(2, (node) => (/x/.test(node.source(0).type + node.source(1).type) ? 'mul($0, $1)' : '$0 * $1')),
    Power: one(2, 'pow($0, $1)'),
    SquareRoot: one(1, 'sqrt($0)'),
    Subtract: one(2, '$0 - $1'),
    DDX: one(1, 'ddx($0)'),
    DDY: one(1, 'ddy($0)'),
    DDXY: one(1, 'abs(ddx($0)) + abs(ddy($0))'),
    Fwidth: one(1, 'fwidth($0)'),
    InverseLerp: one(3, '($2 - $0) / ($1 - $0)'),
    Lerp: one(3, 'lerp($0, $1, $2)'),
    Smoothstep: one(3, 'smoothstep($0, $1, $2)'),
    Clamp: one(3, 'clamp($0, $1, $2)'),
    Fraction: one(1, 'frac($0)'),
    Maximum: one(2, 'max($0, $1)'),
    Minimum: one(2, 'min($0, $1)'),
    OneMinus: one(1, '1.0 - $0'),
    RandomRange: one(3, 'lerp($1, $2, HashSine($0))'),
    Remap: one(3, '$2.x + ($0 - $1.x) * ($2.y - $2.x) / ($1.y - $1.x)'),
    Saturate: one(1, 'saturate($0)'),
    Ceiling: one(1, 'ceil($0)'),
    Floor: one(1, 'floor($0)'),
    Round: one(1, 'round($0)'),
    Sign: one(1, 'sign($0)'),
    Step: one(2, 'step($0, $1)'),
    Truncate: one(1, 'trunc($0)'),
    Arccosine: one(1, 'acos($0)'),
    Arcsine: one(1, 'asin($0)'),
    Arctangent: one(1, 'atan($0)'),
    Arctangent2: one(2, 'atan2($0, $1)'),
    Cosine: one(1, 'cos($0)'),
    Sine: one(1, 'sin($0)'),
    Tangent: one(1, 'tan($0)'),
    HyperbolicCosine: one(1, 'cosh($0)'),
    HyperbolicSine: one(1, 'sinh($0)'),
    HyperbolicTangent: one(1, 'tanh($0)'),
    DegreesToRadians: one(1, 'radians($0)'),
    RadiansToDegrees: one(1, 'degrees($0)'),
    CrossProduct: one(2, 'cross($0, $1)'),
    Distance: one(2, 'distance($0, $1)'),
    DotProduct: one(2, 'dot($0, $1)'),
    Fresnel: one(3, 'pow(1.0 - saturate(dot(normalize($0), $1)), $2)'),
    Projection: one(2, '$1 * dot($0, $1) / dot($1, $1)'),
    Rejection: one(2, '$0 - $1 * dot($0, $1) / dot($1, $1)'),
    Reflection: one(2, 'reflect($0, $1)'),
    Refract: {
        outputs: {
            4: 'refract($0, $1, max($2, 1.0) / max($3, 1.0))',
            5: 'RefractIntensity(dot($0, $1), max($2, 1.0), max($3, 1.0))'
        }
    },
    RotateAboutAxis: {
        shared: { type: 'float3', value: 'normalize($1)' },
        outputs: { 3: (node) => ((angle) => `$0 * cos(${angle}) + cross($s, $0) * sin(${angle}) + $s * dot($s, $0) * (1.0 - cos(${angle}))`)(field(node, 'm_Unit') === 1 ? 'radians($2)' : '$2') }
    },
    SphereMask: one(4, '1.0 - saturate((distance($0, $1) - $2) / (1.0 - $3))'),
    Transform: one(1, transformNode),
    OldTransform: one(1, transformNode),
    NoiseSineWave: { shared: { type: 'float$D', value: 'sin($0)' }, outputs: { 2: '$s + lerp($1.x, $1.y, frac(sin(($s - sin($0 + 1.0)) * 91.2228) * 43758.5453))' } },
    SawtoothWave: one(1, '2.0 * ($0 - floor(0.5 + $0))'),
    SquareWave: one(1, '1.0 - 2.0 * round(frac($0))'),
    TriangleWave: one(1, '2.0 * abs(2.0 * ($0 - floor(0.5 + $0))) - 1.0'),
    TriangleWaveSample: one(1, 'abs(frac($0 + 0.5) * 2.0 - 1.0)'),
    SmoothCurveSample: one(1, '$0 * $0 * (3.0 - 2.0 * $0)'),
    MatrixConstruction: {
        outputs: Object.fromEntries([[4, 4], [5, 3], [6, 2]].map(([id, size]) => [id, (node: NodeView) => {
            const letters = 'xyzw'.slice(0, size);
            const cells = Array.from({ length: size }, (_, row) => [...letters].map((_, column) => (field(node, 'm_Axis') === 1 ? `$${column}.${letters[row]}` : `$${row}.${letters[column]}`)));
            return `float${size}x${size}(${cells.flat().join(', ')})`;
        }]))
    },
    MatrixDeterminant: one(1, 'determinant($0)'),
    MatrixTranspose: one(1, 'transpose($0)'),
    MatrixSplit: {
        outputs: Object.fromEntries([1, 2, 3, 4].map((id, row) => [id, (node: NodeView) => {
            const size = node.size;
            if (row >= size || !node.connected(0)) return `float${size}(${Array.from({ length: size }, (_, column) => (column === row ? '1.0' : '0.0')).join(', ')})`;
            return field(node, 'm_Axis') === 1 ? `float${size}(${Array.from({ length: size }, (_, i) => `$0[${i}][${row}]`).join(', ')})` : `$0[${row}]`;
        }]))
    },

    // Patterns
    Checkerboard: one(4, 'PatternCheckerboard($0, $1, $2, $3)'),
    GradientNoise: one(2, (node) => `${older(node) ? 'NoiseGradientMod' : 'NoiseGradient'}($0, $1)`),
    Noise: one(2, (node) => `${older(node) ? 'NoiseSimpleSine' : 'NoiseSimple'}($0, $1)`),
    Voronoi: { shared: { type: 'float2', value: (node) => `${older(node) ? 'NoiseVoronoiSine' : 'NoiseVoronoi'}($0, $1, $2)` }, outputs: { 3: '$s.x', 4: '$s.y' } },
    IntegerHash: one(0, (node) => ((size) => (size === 1 ? 'Hash($1.xy)' : `float3(Hash2($1.xy), Hash($1.yx)).${'xyz'.slice(0, Math.min(size, 3))}`))(sizeOfType(node.source(0).type))),
    Ellipse: one(4, 'ShapeEllipse($0, $2, $3)'),
    Polygon: one(4, 'ShapePolygon($0, $1, $2, $3)'),
    Hexagon: one(4, 'ShapePolygon($0, 6.0, $2, $2)'),
    Triangle: one(4, 'ShapePolygon($0, 3.0, $2, $2)'),
    Rectangle: one(3, 'ShapeRectangle($0, $1, $2)'),
    RoundedPolygon: one(5, 'ShapeRoundedPolygon($0, $1, $2, $3, $4)'),
    RoundedRectangle: one(4, 'ShapeRoundedRectangle($0, $1, $2, $3)'),

    // Coordinates
    Flipbook: one(4, (node) => `UvFlipbook($0, $1, $2, $3, float2(${flag(node, 'm_InvertX')}, ${node.raw.m_InvertY === false ? '0.0' : '1.0'}))`),
    PolarCoordinates: one(4, 'UvPolar($0, $1, $2, $3)'),
    RadialShear: one(4, 'UvRadialShear($0, $1, $2, $3)'),
    Rotate: one(3, (node) => `UvRotate($0, $1, ${field(node, 'm_Unit') === 1 ? 'radians($2)' : '$2'})`),
    Spherize: one(4, 'UvSpherize($0, $1, $2, $3)'),
    TilingAndOffset: one(3, '$0 * $1 + $2'),
    Twirl: one(4, 'UvTwirl($0, $1, $2, $3)'),

    // Logic
    All: one(1, 'all($0)'),
    And: one(2, '$0 && $1'),
    Any: one(1, 'any($0)'),
    Branch: one(3, '$0 ? $1 : $2'),
    BranchOnInputConnection: one(3, '$0 ? $1 : $2'),
    Comparison: one(2, pick('m_ComparisonType', ['$0 == $1', '$0 != $1', '$0 < $1', '$0 <= $1', '$0 > $1', '$0 >= $1'])),
    IsInfinite: one(1, 'isinf($0)'),
    IsNan: one(1, 'isnan($0)'),
    Nand: one(2, '!($0 && $1)'),
    Not: one(1, '!$0'),
    Or: one(2, '$0 || $1'),

    // Deformation comes from data that only Unity has: the model stays as it is
    LinearBlendSkinning: { outputs: { 3: '$0', 4: '$1', 5: '$2' } },
    ComputeDeform: { outputs: { 0: (node) => node.need('position'), 1: (node) => node.need('normal'), 2: (node) => node.need('tangent') } },
    CustomTextureSize: { outputs: { 0: 'iResolution.x', 1: 'iResolution.y', 2: '1.0' } }
};

/** Noise and Voronoi got a new random function in 2021.2. Graphs from before keep the look they had. */
const older = (node: NodeView) => node.version < 1 || field(node, 'm_HashType') === 1;

function appendSize(node: NodeView) {
    const first = Math.min(sizeOfType(node.source(0).type), 3);
    return first + Math.min(sizeOfType(node.source(1).type), 4 - first);
}

function appendParts(node: NodeView) {
    const first = Math.min(sizeOfType(node.source(0).type), 3);
    const second = Math.min(sizeOfType(node.source(1).type), 4 - first);
    const cut = (id: number, size: number) => (sizeOfType(node.source(id).type) === 1 ? node.source(id).text : `${node.source(id).text}.${'xyzw'.slice(0, size)}`);
    return `${cut(0, first)}, ${cut(1, second)}`;
}

const ALIASES: Record<string, string> = {
    SimpleNoise: 'Noise', FresnelEffect: 'Fresnel', VoronoAbstractMaterial: 'Voronoi', Vorono: 'Voronoi', TexelSize: 'Texture2DProperties', SurfaceGradientResolve: 'SurfaceGradientResolveNormal', Sampler2D: 'SampleTexture2D'
};

export const findSpec = (type: string): NodeSpec | undefined => SPECS[ALIASES[type] ?? type];

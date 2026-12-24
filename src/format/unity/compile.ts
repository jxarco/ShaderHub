import { MAX_CHANNELS, UNIFORM_SIZES, type Language, type Uniform, type UniformType } from '@/format/project';
import { isRecord, list, number, text, type Choice, type Graph, type GraphNode, type Json, type Property, type Slot } from './graph';
import { HlslError, HlslProgram } from './hlsl';
import { RESERVED } from './hlsl/types';
import { LIBRARY, MACROS, SCENE_READERS } from './library';
import { directionIn, findSpec, gradientValue, positionIn, screenPosition, type Need, type NodeSpec, type NodeView } from './nodes';

/** Turns a graph into the code of a pass, in three steps: nodes to HLSL, HLSL to one language, and its uniforms and textures. */

/** What a graph needs from other files. */
export interface Library {
    /** The graph inside of a node, or null when that file is missing. */
    subgraph: (node: GraphNode) => { key: string; name: string; graph: Graph } | null;
    /** The code of a function that lives in its own file. */
    code: (node: GraphNode, name: string) => { key: string; text: string } | null;
    include: (path: string) => string | null;
}

export type Notice =
    | { kind: 'subgraph' | 'function'; name: string }
    /** Something that works in another way here, or not at all. */
    | { kind: 'node' | 'note'; name: string };

export interface TextureUse {
    /** Its name in the code. */
    name: string;
    /** The one it has in Unity. */
    label: string;
    /** The file it reads in Unity. */
    guid: string;
    /** What Unity shows without a file. */
    fallback: 'white' | 'black' | 'grey' | 'normal' | 'red';
    filter: 'linear' | 'nearest' | 'mipmap';
    wrap: 'clamp' | 'repeat';
    /** Whether the graph reads it as a normal map. */
    normal: boolean;
}

export interface Compiled {
    /** Helpers, for the Common pass. Each one only uses the ones before it. */
    common: string[];
    code: string;
    uniforms: Uniform[];
    textures: TextureUse[];
    notices: Notice[];
    surface: Surface;
    /** Reads the picture of what is behind it. */
    scene: boolean;
    /** Gives light and not colors: an Image pass has to mix it with what is behind. */
    mixed: boolean;
}

export interface Surface {
    kind: 'lit' | 'unlit' | 'fullscreen';
    transparent: boolean;
    /** 0 mixes, 1 is already mixed, 2 adds and 3 multiplies. */
    blending: number;
    clip: boolean;
    twoSided: boolean;
    specular: boolean;
    normalSpace: 'tangent' | 'object' | 'world';
    /** Made for something flat: a sprite, a particle, a part of an interface, or a drawing that only knows its uv. */
    flat: boolean;
}

interface Source {
    text: string;
    /** In HLSL. A sampler without text is the one of its texture. */
    type: string;
    /** For textures that are not a parameter, to read them with another sampler. */
    global?: TextureProperty;
    sampler?: { filter: TextureUse['filter']; wrap: TextureUse['wrap'] };
}

interface TextureProperty {
    label: string;
    guid: string;
    fallback: TextureUse['fallback'];
}

const TYPES: Record<string, string> = {
    Vector1: 'float', Vector2: 'float2', Vector3: 'float3', Vector4: 'float4', Boolean: 'bool', Matrix2: 'float2x2', Matrix3: 'float3x3', Matrix4: 'float4x4',
    UV: 'float2', Position: 'float3', Normal: 'float3', Tangent: 'float3', Bitangent: 'float3', ViewDirection: 'float3', ScreenPosition: 'float4', VertexColor: 'float4', ColorRGB: 'float3', ColorRGBA: 'float4', DefaultVector2: 'float2', DefaultVector4: 'float4',
    Texture2DInput: 'UnityTexture2D', Texture2D: 'UnityTexture2D', Texture2DArrayInput: 'UnityTexture2DArray', Texture2DArray: 'UnityTexture2DArray', Texture3DInput: 'UnityTexture3D', Texture3D: 'UnityTexture3D', CubemapInput: 'UnityTextureCube', Cubemap: 'UnityTextureCube',
    SamplerState: 'UnitySamplerState', Gradient: 'Gradient', GradientInput: 'Gradient', PropertyConnectionState: 'bool', VirtualTexture: 'virtual', VirtualTextureInput: 'virtual', DiffusionProfileInput: 'float', Color: 'float4'
};

const isDynamic = ({ kind }: Slot) => /^Dynamic/.test(kind);
const slotType = (slot: Slot): string => TYPES[slot.kind] ?? 'float';
const sizeOf = (type: string) => Number(/^(?:float|bool|int)([2-4])?$/.exec(type)?.[1] ?? (/^(float|bool|int)$/.test(type) ? 1 : 0));
const matrixSize = (type: string) => Number(/^float([2-4])x\1$/.exec(type)?.[1] ?? 0);
const isTexture = (type: string) => /^UnityTexture/.test(type);
const float = (value: unknown) => String(Number(number(value).toPrecision(8)));
const atomic = (value: string) => /^[\w.]+$|^\w+\([^()]*(\([^()]*\)[^()]*)*\)(\.\w+)?$/.test(value);
const wrap = (value: string) => (atomic(value) ? value : `(${value})`);
const vectorText = (values: number[]) => (values.length === 1 ? float(values[0]) : `float${values.length}(${values.map(float).join(', ')})`);

/** The name of a node or a property as the name of a variable. */
export function codeName(name: string, fallback = 'value'): string {
    const words = name.replace(/([a-z\d])([A-Z])/g, '$1 $2').split(/[^A-Za-z\d]+/).filter(Boolean);
    const joined = words.map((word, i) => (i ? word[0].toUpperCase() + word.slice(1).toLowerCase() : word.toLowerCase())).join('').slice(0, 40);
    const clean = /^[a-z]/.test(joined) ? joined : joined ? `${fallback}${joined[0].toUpperCase()}${joined.slice(1)}` : fallback;
    return RESERVED.has(clean) || HLSL_WORDS.has(clean) ? `${clean}Value` : clean;
}
const HLSL_WORDS = new Set('frac lerp clip rcp mul mad rsqrt ddx ddy vector matrix string linear shared packed technique point line triangle'.split(' '));

/** How Unity converts what comes out of a node to what goes into the next one. */
function adapt({ text: value, type }: Source, to: string): string {
    if (type === to || isTexture(type) || type === 'UnitySamplerState' || type === 'Gradient') return value;
    if (to === 'bool') return type === 'bool' ? value : `${wrap(sizeOf(type) > 1 ? `${wrap(value)}.x` : value)} != 0.0`;
    const [from, size] = [sizeOf(type), sizeOf(to)];
    if (matrixSize(type)) return matrixSize(to) && matrixSize(to) < matrixSize(type) ? `(${to})${wrap(value)}` : value;
    if (!from || !size) return value;
    if (type === 'bool') return adapt({ text: `(${value} ? 1.0 : 0.0)`, type: 'float' }, to);
    if (from === size) return value;
    if (from === 1) return `float${size}(${Array<string>(size).fill(value).join(', ')})`;
    if (from > size) return `${wrap(value)}.${'xyzw'.slice(0, size)}`;
    if (size === 4) return from === 2 ? `float4(${value}, 0.0, 1.0)` : `float4(${value}, 1.0)`;
    return `float3(${value}, 0.0)`;
}

/** Numbers of a slot, a property or a color, however they are written. */
function numbers(value: unknown): number[] {
    if (typeof value === 'number') return [value];
    if (typeof value === 'boolean') return [Number(value)];
    if (!isRecord(value)) return [0, 0, 0, 0];
    for (const keys of [['x', 'y', 'z', 'w'], ['r', 'g', 'b', 'a'], ['e00', 'e01', 'e02', 'e03']]) if (keys[0] in value) return keys.filter((key) => key in value).map((key) => number(value[key]));
    return [0, 0, 0, 0];
}

const matrixText = (value: unknown, size: number) =>
    `float${size}x${size}(${Array.from({ length: size * size }, (_, i) => {
        const [row, column] = [Math.floor(i / size), i % size];
        return float(isRecord(value) ? (value[`e${row}${column}`] ?? 0) : Number(row === column));
    }).join(', ')})`;

/** "{ "texture": { "guid": "..." } }", as text inside of the JSON. */
function assetGuid(value: unknown): string {
    if (!isRecord(value)) return '';
    const inside = Object.values(value).filter((item) => typeof item === 'string').map((item) => /"guid"\s*:\s*"(\w+)"/.exec(item)?.[1]).find(Boolean);
    return text(value.m_Guid) || text(value.guid) || inside || '';
}

/** Nodes that need their vectors whole, because they measure them. */
const MEASURED = /^(Length|Distance|DotProduct|SphereMask|Normalize|Projection|Rejection|Reflection|Any|All)$/;

/** Properties with these names are a way to ask Unity for its light. */
const UNITY_VALUES: Record<string, string> = {
    _WorldSpaceLightPos0: 'float4(MainLightDirection(), 0.0)', _MainLightPosition: 'float4(MainLightDirection(), 0.0)', _LightColor0: 'float4(1.0, 0.96, 0.88, 1.0)', _MainLightColor: 'float4(1.0, 0.96, 0.88, 1.0)', _WorldSpaceCameraPos: 'float4(CameraPosition(), 1.0)'
};

const WRAPS: TextureUse['wrap'][] = ['repeat', 'clamp', 'repeat', 'clamp'];
const FILTERS: TextureUse['filter'][] = ['linear', 'nearest', 'mipmap'];

/** Where Unity leaves what the camera sees, for a graph that changes the whole screen. */
const CAMERA_IMAGE = /^_(MainTex|BlitTexture|Source|SourceTex|CameraOpaqueTexture|CameraColorTexture)$/;

const BLOCKS: Record<string, string> = {
    color: 'baseColor', basecolor: 'baseColor', albedo: 'baseColor', spritecolor: 'baseColor', diffusecolor: 'baseColor',
    alpha: 'alpha', alphaclipthreshold: 'alphaClip', alphaclip: 'alphaClip', alphacutoff: 'alphaClip',
    normal: 'normal', normalts: 'normal', normalos: 'normal', normalws: 'normal', tangentnormal: 'normal',
    metallic: 'metallic', metalness: 'metallic', specular: 'specular', specularcolor: 'specular', smoothness: 'smoothness', occlusion: 'occlusion', ambientocclusion: 'occlusion', emission: 'emission', emissive: 'emission', emissioncolor: 'emission', emissivecolor: 'emission',
    fullscreencolor: 'baseColor'
};
const BLOCK_TYPES: Record<string, string> = { baseColor: 'float3', alpha: 'float', alphaClip: 'float', normal: 'float3', metallic: 'float', specular: 'float3', smoothness: 'float', occlusion: 'float', emission: 'float3', position: 'float3', vertexNormal: 'float3', vertexTangent: 'float3' };

export function readSurface(graph: Graph): Surface {
    const surface: Surface = { kind: 'unlit', transparent: false, blending: 0, clip: false, twoSided: false, specular: false, normalSpace: 'tangent', flat: false };
    const spaces = ['tangent', 'object', 'world'] as const;
    const [output] = graph.outputs;
    if (graph.subgraph || !output) return surface;
    if (output.type !== 'Block') {
        const { raw, type } = output;
        surface.kind = /Unlit|Vfx/.test(type) ? 'unlit' : 'lit';
        surface.transparent = raw.m_SurfaceType === 1 || /Sprite|Vfx/.test(type);
        surface.blending = number(raw.m_AlphaMode);
        const threshold = output.slots.find(({ name }) => /clip ?threshold/i.test(name));
        surface.clip = raw.m_AlphaTest === true || Boolean(threshold && (numbers(threshold.raw.m_Value)[0] > 0 || graph.edges.some(({ to }) => to.node === output.id && to.slot === threshold.id)));
        surface.twoSided = raw.m_TwoSided === true || number(raw.m_DoubleSidedMode) > 0 || /Sprite/.test(type);
        surface.flat = /Sprite|Vfx/.test(type);
        surface.specular = type === 'PBRMaster' ? raw.m_Model === 0 : raw.m_MaterialType === 4;
        surface.normalSpace = spaces[number(raw.m_NormalDropOffSpace)] ?? 'tangent';
        return surface;
    }
    const target = ['UniversalTarget', 'HDTarget', 'BuiltInTarget'].map((type) => graph.targets.find((target) => target.type === type)).find(Boolean) ?? graph.targets[0];
    const has = (name: string) => graph.outputs.some(({ raw }) => text(raw.m_SerializedDescriptor).endsWith(`.${name}`));
    if (!target) return { ...surface, kind: has('Smoothness') || has('Metallic') ? 'lit' : 'unlit' };
    const settings: Json = Object.assign({}, ...target.parts.map(({ raw }) => raw), target.raw);
    const names = [target.type, ...target.parts.map(({ type }) => type)].join(' ');
    surface.kind = /Fullscreen|CustomRenderTexture|CustomTexture/.test(names) ? 'fullscreen' : /Unlit|Canvas|UISub|FogVolume/.test(names) || (/VFX/.test(names) && settings.m_Lit !== true) ? 'unlit' : 'lit';
    surface.transparent = settings.m_SurfaceType === 1 || /Sprite|Canvas|UISub|VFX|Decal/.test(names);
    surface.blending = number(settings.m_AlphaMode ?? settings.m_BlendMode);
    surface.clip = settings.m_AlphaClip === true || settings.m_AlphaTest === true;
    surface.twoSided = settings.m_RenderFace === 0 || settings.m_TwoSided === true || number(settings.m_DoubleSidedMode) > 0 || /Sprite|Canvas/.test(names);
    surface.flat = /Sprite|Canvas|UISub|VFX/.test(names);
    surface.specular = settings.m_WorkflowMode === 0 || (has('Specular') && !has('Metallic'));
    surface.normalSpace = has('NormalWS') ? 'world' : has('NormalOS') ? 'object' : 'tangent';
    return surface;
}

const NEEDS: Record<Need, { name: string; type: string }> = {
    uv: { name: 'uv', type: 'float2' },
    position: { name: 'position', type: 'float3' },
    viewPosition: { name: 'viewPosition', type: 'float3' },
    normal: { name: 'normal', type: 'float3' },
    viewNormal: { name: 'viewNormal', type: 'float3' },
    tangent: { name: 'tangent', type: 'float3' },
    viewTangent: { name: 'viewTangent', type: 'float3' },
    bitangent: { name: 'bitangent', type: 'float3' },
    viewBitangent: { name: 'viewBitangent', type: 'float3' },
    viewDirection: { name: 'viewDirection', type: 'float3' },
    viewSpaceDirection: { name: 'viewSpaceDirection', type: 'float3' },
    tangentViewDirection: { name: 'tangentView', type: 'float3' },
    screen: { name: 'screen', type: 'float4' },
    frontFace: { name: 'frontFace', type: 'bool' },
    vertexIndex: { name: 'vertexIndex', type: 'float' }
};
/** How to get each one from others. The ones that are not here come from the model. */
const DERIVED: Partial<Record<Need, { from: Need[]; value: string }>> = {
    viewPosition: { from: ['position'], value: 'TransformWorldToView(position)' },
    viewNormal: { from: ['normal'], value: 'TransformWorldToViewDir(normal)' },
    viewTangent: { from: ['tangent'], value: 'TransformWorldToViewDir(tangent)' },
    bitangent: { from: ['normal', 'tangent'], value: '-cross(normal, tangent)' },
    viewBitangent: { from: ['bitangent'], value: 'TransformWorldToViewDir(bitangent)' },
    viewDirection: { from: ['position'], value: 'normalize(CameraPosition() - position)' },
    viewSpaceDirection: { from: ['viewDirection'], value: 'TransformWorldToViewDir(viewDirection)' },
    tangentViewDirection: { from: ['tangent', 'bitangent', 'normal', 'viewDirection'], value: 'mul(float3x3(tangent, bitangent, normal), viewDirection)' },
    frontFace: { from: ['position', 'normal'], value: 'IsFrontFace(position, normal)' },
    vertexIndex: { from: [], value: '0.0' }
};
const NEED_ORDER = Object.keys(NEEDS) as Need[];

type Stage = 'vertex' | 'fragment';

/** The code of one function while its nodes are being written. */
interface Scope {
    graph: Graph;
    stage: Stage;
    lines: string[];
    names: Set<string>;
    values: Map<string, Source>;
    needs: Set<Need>;
    /** Values that the function receives, by the id of their property. */
    parameters: Map<string, Source> | null;
    /** Nodes being written, to notice when they go in circles. */
    open: Set<string>;
}

interface SubgraphFunction {
    name: string;
    inputs: { property: Property; type: string; connectable: boolean }[];
    choices: Choice[];
    needs: Need[];
    outputs: Map<number, string>;
    /** Textures and samplers that it gives as they came: from which property, or which one. */
    passed: Map<number, string | Source>;
}

/** Whether to read the code of a file whole, only the part for the preview of Unity, or not at all. */
type CodeMode = 'whole' | 'preview' | 'none';

const MAX_TRIES = 40;
const MAX_DEPTH = 24;

export function compileGraph(graph: Graph, name: string, language: Language, library: Library): Compiled {
    // Code written by hand can use things that only Unity has. Each file that fails tries again with less
    const modes = new Map<string, CodeMode>();
    for (let i = 0; ; i++) {
        const compiler = new GraphCompiler(graph, name, language, library, modes);
        try {
            return compiler.compile();
        } catch (error) {
            const { source = '' } = error instanceof HlslError ? error : {};
            const mode = modes.get(source) ?? 'whole';
            if (!source || mode === 'none' || i >= MAX_TRIES) throw error;
            modes.set(source, mode === 'whole' ? 'preview' : 'none');
        }
    }
}

/** A program that already knows the functions of Unity and the uniforms of ShaderHub. */
function createProgram(language: Language): HlslProgram {
    const program = new HlslProgram(language);
    const { translator } = program;
    program.define(...MACROS);
    translator.addExternalStruct('SceneData', { model: 'float4x4', view: 'float4x4', projection: 'float4x4', viewProjection: 'float4x4', cameraPos: 'float3' });
    const values = { iTime: ['float', 1], iTimeDelta: ['float', 1], iFrame: ['int', 1], iResolution: ['float', 2] } as const;
    for (const [name, [scalar, size]] of Object.entries(values)) translator.addExternal(name, { text: name, type: { kind: 'vector', scalar, size } });
    translator.addExternal('iScene', { text: 'iScene', type: { kind: 'struct', name: 'SceneData' } });
    program.add(LIBRARY, { section: 'library' });
    return program;
}

/** Another pass of the project, written in HLSL too. Its textures are in the order of their channels. */
export function compilePass(source: string, language: Language, textures: string[] = []): Pick<Compiled, 'common' | 'code'> {
    const program = createProgram(language);
    for (const name of textures) program.translator.addExternal(name, { text: name, sampler: 'bilinearSampler', type: { kind: 'texture', dimension: '2d', paired: true } });
    for (const [, error] of program.add(source, { section: 'graph' })) throw error;
    program.translator.entry('mainImage', 'fragment');
    const { library, graph } = program.translator.output;
    return { common: library, code: [...(textures.length ? [textures.map((name, i) => `#define ${name} iChannel${i}`).join('\n')] : []), ...graph].join('\n\n') + '\n' };
}

class GraphCompiler {
    private readonly program: HlslProgram;
    private readonly surface: Surface;
    private readonly notices = new Map<string, Notice>();
    private readonly uniforms: Uniform[] = [];
    private readonly textures: (TextureUse & { key: string })[] = [];
    private readonly globals = new Map<string, Source>();
    /** Names kept for the textures that are properties, until something reads them. */
    private readonly imageNames = new Map<string, string>();
    /** Names at the top level: uniforms, textures and functions. */
    private readonly names = new Set<string>(['v', 'o', ...NEED_ORDER.map((need) => NEEDS[need].name)]);
    /** Names inside of any function, so that nothing at the top level takes one of them later. */
    private readonly localNames = new Set<string>();
    private readonly subgraphs = new Map<string, SubgraphFunction>();
    private readonly functions: string[] = [];
    private readonly files = new Set<string>();
    private readonly interpolators = new Map<string, { node: GraphNode; name: string; type: string }>();
    private scene = false;
    private depth = 0;

    constructor(
        private readonly graph: Graph,
        private readonly title: string,
        private readonly language: Language,
        private readonly library: Library,
        private readonly modes: Map<string, CodeMode>
    ) {
        this.surface = readSurface(graph);
        this.program = createProgram(language);
        this.program.translator.addExternalStruct('VertexInput', { position: 'float3', normal: 'float3', uv: 'float2', tangent: 'float4' });
    }

    compile(): Compiled {
        const { graph } = this;
        // Custom code can use any property by its name, even when no node reads it
        if ([...graph.nodes.values()].some(({ type }) => type === 'CustomFunction')) this.defineProperties(graph);
        this.createProperties();
        const code = this.surface.kind === 'fullscreen' ? this.fullscreen() : this.mesh();
        if (this.scene) this.program.add(SCENE_READERS, { section: 'graph' });
        for (const text of this.functions) this.program.add(text, { section: 'graph' });
        for (const [, error] of this.program.add(code, { section: 'graph' })) throw error;

        const { translator } = this.program;
        if (this.surface.kind === 'fullscreen') {
            translator.entry('mainImage', 'fragment');
        } else {
            translator.entry('mainVertex', 'vertex');
            translator.entry('mainFragment', 'fragment');
        }
        const aliases = [...this.textures.map(({ name }) => name), ...(this.scene ? ['sceneImage'] : [])].map((name, i) => `#define ${name} iChannel${i}`);
        const title = `// ${this.title.replace(/\s+/g, ' ')}, from Unity Shader Graph`;
        return {
            common: translator.output.library,
            code: [[title, ...aliases].join('\n'), ...translator.output.graph].join('\n\n') + '\n',
            uniforms: this.uniforms,
            textures: this.textures.map(({ key, ...texture }) => texture),
            notices: [...this.notices.values()],
            surface: this.surface,
            scene: this.scene,
            mixed: this.mixed
        };
    }

    /** Lets see what is behind, so an Image pass puts both together. */
    private get mixed() {
        return this.surface.kind !== 'fullscreen' && (this.surface.transparent || this.surface.clip || this.scene);
    }

    /** The other graphs without a model write in a texture, and theirs is an image like any other. */
    private get filtersCamera() {
        return this.surface.kind === 'fullscreen' && this.graph.targets.some(({ type, parts }) => [type, ...parts.map((part) => part.type)].some((name) => name.includes('Fullscreen')));
    }

    private notice(kind: Notice['kind'], name: string) {
        this.notices.set(`${kind} ${name}`, { kind, name } as Notice);
    }

    private createScope(graph: Graph, stage: Stage, parameters: Scope['parameters'] = null): Scope {
        return { graph, stage, lines: [], names: new Set(), values: new Map(), needs: new Set(), parameters, open: new Set() };
    }

    private global(name: string): string {
        let result = name;
        for (let i = 2; this.names.has(result) || this.localNames.has(result) || this.program.translator.isTaken(result) || this.program.translator.hasFunction(result); i++) result = `${name}${i}`;
        this.names.add(result);
        return result;
    }

    private local(scope: Scope, name: string): string {
        let result = name;
        for (let i = 2; this.names.has(result) || scope.names.has(result); i++) result = `${name}${i}`;
        scope.names.add(result);
        this.localNames.add(result);
        return result;
    }

    /** The properties that end up in the result, in the order they have in Unity. */
    private createProperties() {
        const { nodes, edges, outputs, properties } = this.graph;
        const reached = new Set<string>();
        const pending = outputs.map(({ id }) => id);
        for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
            if (reached.has(id)) continue;
            reached.add(id);
            for (const { from, to } of edges) if (to.node === id) pending.push(from.node);
        }
        const used = new Set([...reached].map((id) => nodes.get(id)).map((node) => (node?.type === 'Property' ? text(isRecord(node.raw.m_Property) ? node.raw.m_Property.m_Id : node.raw.m_PropertyGuidSerialized) : '')));
        const scope = this.createScope(this.graph, 'fragment');
        for (const { id, guid, kind, name, reference } of properties) if (/^Texture2D/.test(kind) && (used.has(id) || used.has(guid))) this.imageNames.set(name || reference, this.global(codeName(name || reference, 'image')));
        for (const property of properties) if ((used.has(property.id) || used.has(property.guid)) && !/Texture|Cubemap/.test(property.kind)) this.property(scope, property);
    }

    // The two kinds of pass

    private mesh(): string {
        const { graph, surface } = this;
        const fragment = this.createScope(graph, 'fragment');
        const vertex = this.createScope(graph, 'vertex');
        const blocks = this.blocks(fragment);
        const position = this.block(vertex, 'position');
        const moved = this.block(vertex, 'vertexNormal');
        const turned = this.block(vertex, 'vertexTangent');
        const passed = [...this.interpolators.values()].map(({ node, name, type }) => {
            const [slot] = node.slots.filter(({ output }) => !output);
            return { name, type, value: slot ? adapt(this.inputOf(vertex, node, slot), type) : '0.0' };
        });
        if (surface.kind === 'unlit' && fragment.needs.has('uv') && fragment.needs.size === 1 && !position) surface.flat = true;
        const fragmentCode = this.finish(fragment, blocks);

        const base: [Need, string, string][] = [
            ['uv', 'float2 texcoord', 'v.uv'],
            ['position', 'float3 worldPosition', position ?? 'position'],
            ['normal', 'float3 normal', moved ?? 'normal'],
            ['tangent', 'float3 tangent', turned ?? 'tangent'],
            ['screen', 'float4 screen', 'ComputeScreenPos(o.position)']
        ];
        const used = base.filter(([need]) => fragment.needs.has(need));
        for (const [need, , value] of used) if (value === need) this.need(vertex, need);
        if (!position) this.need(vertex, 'position');
        const fromModel: Partial<Record<Need, string>> = {
            uv: 'v.uv',
            position: 'UnityPosition(v.position)',
            normal: 'UnityDirection(v.normal)',
            tangent: 'UnityDirection(v.tangent.xyz)',
            screen: 'ComputeScreenPos(TransformWorldToHClip(position))'
        };
        if (vertex.needs.has('screen')) this.need(vertex, 'position');
        const place = `mul(float4(ScenePosition(${position ?? 'position'}), 1.0), iScene.viewProjection)`;
        const inFragment: Partial<Record<Need, string>> = { uv: 'v.texcoord', position: 'v.worldPosition', normal: 'normalize(v.normal)', tangent: 'normalize(v.tangent)', screen: 'v.screen' };
        return [
            'struct Varyings {',
            '    float4 position;',
            ...used.map(([, field]) => `    ${field};`),
            ...passed.map(({ name, type }) => `    ${type} ${name};`),
            '};',
            'Varyings mainVertex(VertexInput v) {',
            ...this.declareNeeds(vertex, fromModel),
            ...vertex.lines,
            '    Varyings o;',
            `    o.position = ${place};`,
            ...used.map(([, field, value]) => `    o.${field.split(' ')[1]} = ${value};`),
            ...passed.map(({ name, value }) => `    o.${name} = ${value};`),
            '    return o;',
            '}',
            'float4 mainFragment(Varyings v) {',
            ...this.declareNeeds(fragment, inFragment),
            ...(surface.twoSided || (!surface.transparent && !surface.clip) ? [] : ['    // Unity only draws the side that faces the camera', `    if (!${NEEDS.frontFace.name}) discard;`]),
            ...fragmentCode,
            '}'
        ].join('\n');
    }

    private fullscreen(): string {
        const scope = this.createScope(this.graph, 'fragment');
        const code = this.finish(scope, this.blocks(scope));
        return [
            'float4 mainImage(float2 fragUV, float2 fragCoord) {',
            ...this.declareNeeds(scope, {
                uv: 'fragUV',
                position: 'CameraPosition() + ScreenRay(fragUV)',
                normal: '-GetViewForwardDir()',
                tangent: 'ViewMatrix()[0].xyz',
                screen: 'float4(fragUV, 0.0, 1.0)',
                frontFace: 'true'
            }),
            ...code,
            '}'
        ].join('\n');
    }

    /** The values that come from the model, each one after the ones it needs. */
    private declareNeeds(scope: Scope, sources: Partial<Record<Need, string>>): string[] {
        const lines: string[] = [];
        const done = new Set<Need>();
        const declare = (need: Need) => {
            if (done.has(need)) return;
            done.add(need);
            const derived = sources[need] ? undefined : DERIVED[need];
            derived?.from.forEach(declare);
            const { name, type } = NEEDS[need];
            lines.push(`    ${type} ${name} = ${sources[need] ?? derived?.value ?? '0.0'};`);
        };
        NEED_ORDER.filter((need) => scope.needs.has(need)).forEach(declare);
        return lines;
    }

    private need(scope: Scope, need: Need): string {
        if (!scope.needs.has(need)) {
            scope.needs.add(need);
            DERIVED[need]?.from.forEach((other) => this.need(scope, other));
        }
        return NEEDS[need].name;
    }

    // What the graph gives

    /** The block or the slot of the master node that sets something, and the value it has. */
    private block(scope: Scope, wanted: string): string | null {
        for (const node of this.graph.outputs) {
            const isBlock = node.type === 'Block';
            const [context, field = ''] = text(node.raw.m_SerializedDescriptor).split('.');
            for (const slot of node.slots) {
                if (slot.output) continue;
                const key = (isBlock ? field : slot.reference || slot.name).toLowerCase().replace(/[^a-z]/g, '');
                const forVertex = isBlock ? context === 'VertexDescription' : slot.raw.m_StageCapability === 1 || /^vert/.test(key);
                const plain = key.replace(/^vert(ex)?/, '');
                const role = forVertex ? { position: 'position', normal: 'vertexNormal', tangent: 'vertexTangent' }[plain] : BLOCKS[key];
                if (role !== wanted) continue;
                const connected = this.edgeTo(scope.graph, node, slot);
                // Without a connection these ones are the model as it is
                if (!connected && /^(position|vertexNormal|vertexTangent|normal)$/.test(role)) return null;
                return adapt(this.inputOf(scope, node, slot), BLOCK_TYPES[role]);
            }
        }
        return null;
    }

    private blocks(scope: Scope): Record<string, string | null> {
        if (this.graph.subgraph) return this.preview(scope);
        const wanted = ['baseColor', 'emission', 'alpha', ...(this.surface.clip ? ['alphaClip'] : []), ...(this.surface.kind === 'lit' ? ['normal', 'smoothness', 'occlusion', this.surface.specular ? 'specular' : 'metallic'] : [])];
        return Object.fromEntries(wanted.map((name) => [name, this.block(scope, name)]));
    }

    /** A subgraph on its own shows its first output, like Unity does. */
    private preview(scope: Scope): Record<string, string | null> {
        const [output] = this.graph.outputs;
        const slot = output?.slots.filter(({ output }) => !output).sort((a, b) => a.id - b.id).find((slot) => sizeOf(slotType(slot)));
        if (!output || !slot) return {};
        const type = slotType(slot);
        const source: Source = { text: adapt(this.inputOf(scope, output, slot), type), type };
        const size = sizeOf(type);
        return { baseColor: size === 2 ? `float3(${source.text}, 0.0)` : adapt(source, 'float3') };
    }

    /** The end of the pass: from the values of the graph to a color. */
    private finish(scope: Scope, blocks: Record<string, string | null>): string[] {
        const { surface } = this;
        const lines: string[] = [];
        const result = (name: string, value: string, type = BLOCK_TYPES[name] ?? 'float') => {
            if (/^[A-Za-z_]\w*$/.test(value)) return value;
            const final = this.local(scope, name);
            lines.push(`    ${type} ${final} = ${value};`);
            return final;
        };
        // They ask for nodes, which write lines of their own
        const color = blocks.baseColor ?? 'float3(0.5, 0.5, 0.5)';
        // Many graphs have the option on, with an alpha that never changes
        const clips = surface.clip && blocks.alpha !== null && !/^[\d.]+$/.test(blocks.alpha ?? '1');
        const usesAlpha = surface.transparent || clips;
        const alpha = usesAlpha ? result('alpha', blocks.alpha ?? '1.0') : '1.0';
        if (clips) lines.push(`    clip(${alpha} - ${wrap(blocks.alphaClip ?? '0.5')});`);
        const baseColor = result('baseColor', color);
        let final = baseColor;
        if (surface.kind === 'lit') {
            let normal = this.need(scope, 'normal');
            if (blocks.normal) {
                const value = blocks.normal;
                if (surface.normalSpace === 'tangent') {
                    const basis = `float3x3(${this.need(scope, 'tangent')}, ${this.need(scope, 'bitangent')}, ${normal})`;
                    normal = result('surfaceNormal', `normalize(mul(${value}, ${basis}))`, 'float3');
                } else {
                    normal = result('surfaceNormal', `normalize(${value})`, 'float3');
                }
            }
            const view = this.need(scope, 'viewDirection');
            const smoothness = result('smoothness', blocks.smoothness ?? '0.5');
            const occlusion = result('occlusion', blocks.occlusion ?? '1.0');
            const shade = surface.specular
                ? `ShadeSpecular(${baseColor}, ${result('specular', blocks.specular ?? 'float3(0.2, 0.2, 0.2)')}, ${smoothness}, ${occlusion}, ${normal}, ${view})`
                : `ShadeMetallic(${baseColor}, ${result('metallic', blocks.metallic ?? '0.0')}, ${smoothness}, ${occlusion}, ${normal}, ${view})`;
            final = result('color', shade, 'float3');
        }
        const glows = blocks.emission && !/^(SRGBToLinear\()?float3\((0, 0, 0|0\.0, 0\.0, 0\.0)\)\)?$/.test(blocks.emission);
        const total = glows ? `${final} + ${result('emission', blocks.emission!)}` : final;
        if (this.mixed && surface.transparent && surface.blending === 1) {
            // The color comes multiplied by its alpha, and the edges of the model need it without it
            const opacity = `max(${alpha}, 0.001)`;
            lines.push(`    return float4((${total}) / ${opacity}, ${opacity});`);
        } else if (this.mixed && surface.transparent && surface.blending === 3) lines.push(`    return float4(${total}, sign(saturate(${alpha})));`);
        else if (this.mixed) lines.push(`    return float4(${total}, ${surface.transparent ? alpha : '1.0'});`);
        else lines.push(`    return float4(LinearToSRGB(${total}), 1.0);`);
        if (this.scene && surface.kind !== 'fullscreen') scope.lines.unshift('    // What is behind something of the scene cannot be seen', `    clip(SceneEyeDepth(${this.need(scope, 'screen')}.xy / screen.w) + ${this.need(scope, 'viewPosition')}.z);`);

        const cull = !surface.twoSided && (surface.transparent || surface.clip) && surface.kind !== 'fullscreen';
        if (cull) this.need(scope, 'frontFace');
        return [...scope.lines, '    // What the graph gives', ...lines];
    }

    // Values

    private edgeTo(graph: Graph, node: GraphNode, slot: Slot) {
        return graph.edges.find(({ to }) => to.node === node.id && to.slot === slot.id);
    }

    /** What arrives to an input, or the value it has on its own. */
    private inputOf(scope: Scope, node: GraphNode, slot: Slot): Source {
        const edge = this.edgeTo(scope.graph, node, slot);
        const from = edge && scope.graph.nodes.get(edge.from.node);
        if (slot.kind === 'PropertyConnectionState') {
            const id = text(isRecord(from?.raw.m_Property) ? from.raw.m_Property.m_Id : '');
            return scope.parameters?.get(`${id} connected`) ?? { text: 'false', type: 'bool' };
        }
        const source = from && this.output(scope, from, edge.from.slot);
        return source ?? this.ownValue(scope, slot);
    }

    private ownValue(scope: Scope, slot: Slot): Source {
        const { raw, kind } = slot;
        const type = slotType(slot);
        const view = { need: (need: Need) => this.need(scope, need) };
        const values = numbers(raw.m_Value);
        switch (kind) {
            case 'UV':
                return { text: this.need(scope, 'uv'), type };
            case 'Position':
                return { text: positionIn(view, number(raw.m_Space)), type };
            case 'Normal':
                return { text: directionIn(view, 'normal', number(raw.m_Space)), type };
            case 'Tangent':
                return { text: directionIn(view, 'tangent', number(raw.m_Space)), type };
            case 'Bitangent':
                return { text: directionIn(view, 'bitangent', number(raw.m_Space)), type };
            case 'ViewDirection':
                return { text: directionIn(view, 'viewDirection', number(raw.m_Space)), type };
            case 'ScreenPosition':
                return { text: screenPosition(view, number(raw.m_ScreenSpaceType)), type };
            case 'VertexColor':
                return { text: 'float4(1.0, 1.0, 1.0, 1.0)', type };
            case 'ColorRGB': {
                const color = vectorText(values.slice(0, 3));
                const plain = number(raw.m_ColorMode) === 1 || values.slice(0, 3).every((value) => value === 0 || value === 1);
                return { text: plain ? color : `SRGBToLinear(${color})`, type };
            }
            case 'Texture2DInput':
            case 'Texture2DArrayInput': {
                const guid = assetGuid(raw.m_Texture ?? raw.m_TextureArray);
                return guid ? this.texture({ label: slot.name, guid, fallback: this.fallback(raw.m_DefaultType) }, type) : { text: '', type };
            }
            case 'CubemapInput':
            case 'Texture3DInput':
                return this.absent(type);
            case 'SamplerState':
                return { text: '', type };
            case 'GradientInput': {
                return { text: this.gradient(scope, isRecord(raw.m_Value) ? raw.m_Value : {}), type };
            }
            case 'PropertyConnectionState':
                return { text: 'false', type: 'bool' };
            case 'Boolean':
                return { text: String(raw.m_Value === true), type };
        }
        if (matrixSize(type)) return { text: matrixText(raw.m_Value, matrixSize(type)), type };
        if (kind === 'DynamicMatrix') return { text: matrixText(null, 2), type: 'float2x2' };
        const size = isDynamic(slot) ? 4 : sizeOf(type);
        const padded = Array.from({ length: size }, (_, i) => values[i] ?? (values.length === 1 ? values[0] : 0));
        return { text: vectorText(padded), type: size === 1 ? 'float' : `float${size}` };
    }

    private gradient(scope: Scope, value: Json): string {
        const read = (keys: unknown, names: string[]) => list(keys).filter(isRecord).map((key) => names.map((name) => float(name.includes('.') ? (isRecord(key.color) ? key.color[name.slice(6)] : 0) : key[name])));
        const colors = value.serializedVersion ? [] : read(value.colorKeys, ['color.r', 'color.g', 'color.b', 'time']);
        const alphas = value.serializedVersion ? [] : read(value.alphaKeys, ['alpha', 'time']);
        const name = this.local(scope, 'gradient');
        // As it is kept by Unity: key0 to key7 and ctime0 to ctime7, from 0 to 65535
        if (value.serializedVersion) {
            for (let i = 0; i < number(value.m_NumColorKeys); i++) colors.push([...numbers(value[`key${i}`]).slice(0, 3).map(float), float(number(value[`ctime${i}`]) / 65535)]);
            for (let i = 0; i < number(value.m_NumAlphaKeys); i++) alphas.push([float(numbers(value[`key${i}`])[3]), float(number(value[`atime${i}`]) / 65535)]);
        }
        const mode = value.serializedVersion ? number(value.m_Mode) : number(value.mode);
        scope.lines.push(`    Gradient ${name} = ${gradientValue(mode, colors.length ? colors : [['1.0', '1.0', '1.0', '0.0']], alphas.length ? alphas : [['1.0', '0.0']])};`);
        return name;
    }

    /** A cubemap or a 3D texture: they are functions here, so any value will do. */
    private absent(type: string): Source {
        const name = type === 'UnityTextureCube' ? 'skyCubemap' : 'noiseVolume';
        if (!this.globals.has(name)) {
            this.program.translator.addExternal(name, { text: '', type: { kind: 'texture', dimension: type === 'UnityTextureCube' ? 'cube' : '3d', paired: true } });
            this.globals.set(name, { text: name, type });
            this.notice('note', type === 'UnityTextureCube' ? 'Cubemaps are replaced with a sky' : '3D textures are replaced with noise');
        }
        return { text: name, type };
    }

    private fallback(type: unknown): TextureUse['fallback'] {
        return (['white', 'black', 'grey', 'normal', 'grey', 'red'] as const)[number(type)] ?? 'white';
    }

    /** The name to read a texture with. In GLSL each sampler needs a channel of its own. */
    private texture(property: TextureProperty, type: string, sampler: Source['sampler'] = { filter: 'mipmap', wrap: 'repeat' }, normal = false): Source {
        const key = [property.label, property.guid, ...(this.language === 'glsl' ? [sampler.filter, sampler.wrap] : [])].join('|');
        const samplerName = `${{ linear: 'bilinear', nearest: 'nearest', mipmap: 'trilinear' }[sampler.filter]}${sampler.wrap === 'repeat' ? 'Repeat' : ''}Sampler`;
        let texture = this.textures.find((texture) => texture.key === key);
        if (!texture && this.textures.length >= MAX_CHANNELS - 1) {
            // The last channel is for what is behind
            texture = this.textures.at(-1)!;
            this.notice('note', `It has more images than the ${MAX_CHANNELS - 1} that a pass can read`);
        }
        if (!texture) {
            const name = this.imageNames.get(property.label) ?? this.global(codeName(property.label, 'image'));
            this.imageNames.delete(property.label);
            texture = { ...property, ...sampler, key, name, normal };
            this.textures.push(texture);
        }
        texture.normal ||= normal;
        // The same picture with another sampler, for WGSL
        const variant = `${texture.name}|${samplerName}|${type}`;
        let source = this.globals.get(variant);
        if (!source) {
            const name = this.globals.has(texture.name) ? `${texture.name}With${samplerName[0].toUpperCase()}${samplerName.slice(1)}${type.length}` : texture.name;
            this.program.translator.addExternal(name, { text: texture.name, sampler: samplerName, type: { kind: 'texture', dimension: type.endsWith('Array') ? 'array' : '2d', paired: true } });
            source = { text: name, type, global: property };
            this.globals.set(variant, source);
            this.globals.set(name, source);
        }
        return source;
    }

    // Properties

    private uniform(name: string, type: UniformType, value: number[], range?: Partial<Uniform>): string {
        const final = this.global(name);
        const biggest = Math.max(...value.map(Math.abs));
        const limit = biggest > 1 ? Number((biggest * 2).toPrecision(2)) : 1;
        this.uniforms.push({ name: final, type, value: value.map((number) => Number(number.toPrecision(6))), min: value.some((number) => number < 0) ? -limit : 0, max: limit, ...range });
        this.program.translator.addExternal(final, { text: final, type: { kind: 'vector', scalar: 'float', size: UNIFORM_SIZES[type] } });
        return final;
    }

    private property(scope: Scope, property: Property): Source {
        const received = scope.parameters?.get(property.id);
        if (received) return received;
        const key = `property ${property.reference} ${property.kind}`;
        let source = this.globals.get(key);
        if (!source) {
            source = this.createProperty(property);
            this.globals.set(key, source);
        }
        return source;
    }

    private createProperty({ name: label, reference, kind, raw }: Property): Source {
        const name = codeName(label, 'value');
        const value = raw.m_Value;
        const known = UNITY_VALUES[reference];
        if (known && /^(Vector|Color)/.test(kind)) {
            const type = kind === 'Color' ? 'float4' : TYPES[kind];
            return { text: adapt({ text: known, type: 'float4' }, type), type };
        }
        switch (kind) {
            case 'Vector1': {
                const range = isRecord(raw.m_RangeValues) ? raw.m_RangeValues : {};
                const mode = number(raw.m_FloatType);
                const slider = mode === 1 && number(range.y, 1) > number(range.x) ? { min: number(range.x), max: number(range.y, 1) } : {};
                const whole = mode === 2 || mode === 3;
                return { text: this.uniform(name, 'float', [number(value)], { ...slider, ...(whole && { step: 1, max: Math.max(10, number(value) * 2) }) }), type: 'float' };
            }
            case 'Vector2':
            case 'Vector3':
            case 'Vector4': {
                const size = Number(kind.at(-1)) as 2 | 3 | 4;
                return { text: this.uniform(name, `vec${size}`, numbers(value).slice(0, size)), type: `float${size}` };
            }
            case 'Boolean':
                return { text: `(${this.uniform(name, 'float', [Number(value === true)], { min: 0, max: 1, step: 1 })} > 0.5)`, type: 'bool' };
            case 'Color': {
                const [r = 0, g = 0, b = 0, a = 1] = numbers(value);
                const bright = Math.max(r, g, b);
                const high = number(raw.m_ColorMode) === 1;
                const alpha = a === 1 || a === 0 ? float(a) : this.uniform(`${name}Alpha`, 'float', [a]);
                if (!high || bright <= 1) {
                    const color = this.uniform(name, 'color', [r, g, b].map((channel) => (high ? toScreen(channel) : channel)));
                    return { text: `float4(SRGBToLinear(${color}), ${alpha})`, type: 'float4' };
                }
                // Brighter than the screen: a color, and how much of it
                const color = this.uniform(name, 'color', [r, g, b].map((channel) => toScreen(channel / bright)));
                const intensity = this.uniform(`${name}Intensity`, 'float', [bright]);
                return { text: `float4(SRGBToLinear(${color}) * ${intensity}, ${alpha})`, type: 'float4' };
            }
            case 'Texture2D':
            case 'Texture2DArray': {
                const property = { label: label || reference, guid: assetGuid(value), fallback: this.fallback(raw.m_DefaultType) };
                if (!property.guid && this.filtersCamera && CAMERA_IMAGE.test(reference)) {
                    this.useScene();
                    return { text: 'sceneImage', type: 'UnityTexture2D' };
                }
                return this.texture(property, kind === 'Texture2D' ? 'UnityTexture2D' : 'UnityTexture2DArray');
            }
            case 'Cubemap':
                return this.absent('UnityTextureCube');
            case 'Texture3D':
                return this.absent('UnityTexture3D');
            case 'SamplerState': {
                const state = isRecord(value) ? value : {};
                return { text: '', type: 'UnitySamplerState', sampler: { filter: FILTERS[number(state.m_filter)] ?? 'linear', wrap: WRAPS[number(state.m_wrap)] ?? 'repeat' } };
            }
            case 'Matrix2':
            case 'Matrix3':
            case 'Matrix4': {
                const size = Number(kind.at(-1));
                return { text: matrixText(value, size), type: `float${size}x${size}` };
            }
            case 'Gradient':
                return { text: '', type: 'Gradient' };
            case 'VirtualTexture':
                return { text: '', type: 'virtual' };
        }
        this.notice('node', `${kind} property`);
        return { text: '0.0', type: 'float' };
    }

    /** Lets code written by hand say _BaseColor. */
    private defineProperties(graph: Graph) {
        const scope = this.createScope(graph, 'fragment');
        for (const property of graph.properties) {
            if (!/^[A-Za-z_]\w*$/.test(property.reference)) continue;
            const mentioned = [...graph.nodes.values()].some((node) => node.type === 'CustomFunction' && (text(node.raw.m_FunctionBody).includes(property.reference) || this.library.code(node, text(node.raw.m_FunctionName))?.text.includes(property.reference)));
            if (!mentioned) continue;
            const { text: value, type } = this.property(scope, property);
            if (!value) continue;
            this.program.define(`${property.reference} ${isTexture(type) ? value : `(${value})`}`);
            if (isTexture(type)) this.program.define(`sampler${property.reference} ${value}.samplerstate`, `${property.reference}_TexelSize ${value}.texelSize`, `${property.reference}_ST float4(1.0, 1.0, 0.0, 0.0)`);
        }
    }

    /** Which branch of a keyword to take, as a uniform to change it live. */
    private choice(scope: Scope, choice: Choice): string {
        const received = scope.parameters?.get(choice.id);
        if (received) return received.text;
        const key = `choice ${choice.reference}`;
        let source = this.globals.get(key);
        if (!source) {
            const last = choice.entries.length ? choice.entries.length - 1 : 1;
            source = { text: this.uniform(codeName(choice.name, 'option'), 'float', [Math.min(choice.value, last)], { min: 0, max: last, step: 1 }), type: 'float' };
            this.globals.set(key, source);
        }
        return source.text;
    }

    // Nodes

    private output(scope: Scope, node: GraphNode, slotId: number): Source | null {
        const key = `${node.id} ${slotId}`;
        const known = scope.values.get(key);
        if (known) return known;
        if (scope.open.has(node.id)) return null;
        scope.open.add(node.id);
        try {
            this.write(scope, node);
        } finally {
            scope.open.delete(node.id);
        }
        return scope.values.get(key) ?? null;
    }

    private set(scope: Scope, node: GraphNode, slotId: number, source: Source) {
        scope.values.set(`${node.id} ${slotId}`, source);
    }

    /** Gives a value a name, unless it already is one. */
    private keep(scope: Scope, name: string, value: string, type: string): Source {
        if (/^[A-Za-z_][\w.]*$/.test(value)) return { text: value, type };
        const final = this.local(scope, name);
        scope.lines.push(`    ${type} ${final} = ${value};`);
        return { text: final, type };
    }

    private write(scope: Scope, node: GraphNode) {
        const outputs = node.slots.filter(({ output }) => output);
        const inputs = node.slots.filter(({ output }) => !output);
        switch (node.type) {
            case 'Property': {
                const id = text(isRecord(node.raw.m_Property) ? node.raw.m_Property.m_Id : node.raw.m_PropertyGuidSerialized);
                const property = scope.graph.properties.find((property) => property.id === id || property.guid === id);
                if (!property) return;
                let source = this.property(scope, property);
                const shared = `property ${property.id}`;
                if (source.type === 'Gradient' && !source.text) source = scope.values.get(shared) ?? { text: this.gradient(scope, isRecord(property.raw.m_Value) ? property.raw.m_Value : {}), type: 'Gradient' };
                else if (source.text && (!atomic(source.text) || /^float4\(|^float\dx/.test(source.text))) source = scope.values.get(shared) ?? this.keep(scope, `${codeName(property.name)}${source.type === 'float4' ? 'Linear' : ''}`, source.text, source.type);
                scope.values.set(shared, source);
                return outputs.forEach(({ id: slot }) => this.set(scope, node, slot, source));
            }
            case 'Redirect':
            case 'Preview': {
                const [input] = inputs;
                const source = input && this.inputOf(scope, node, input);
                if (source) outputs.forEach(({ id }) => this.set(scope, node, id, source));
                return;
            }
            case 'Keyword':
            case 'Dropdown':
                return this.writeChoice(scope, node, inputs, outputs);
            case 'SubGraph':
                return this.writeSubgraph(scope, node, inputs, outputs);
            case 'CustomFunction':
                return this.writeFunction(scope, node, inputs, outputs);
            case 'CustomInterpolator':
                return this.writeInterpolator(scope, node, outputs);
            case 'SamplerState': {
                const sampler = { filter: FILTERS[number(node.raw.m_filter)] ?? 'linear', wrap: WRAPS[number(node.raw.m_wrap)] ?? 'repeat' };
                return outputs.forEach(({ id }) => this.set(scope, node, id, { text: '', type: 'UnitySamplerState', sampler }));
            }
            case 'Texture2DAsset':
            case 'Texture2DArrayAsset': {
                const array = node.type === 'Texture2DArrayAsset';
                const property: TextureProperty = { label: node.name.replace(/ Asset$/, ''), guid: assetGuid(node.raw.m_Texture), fallback: 'white' };
                return outputs.forEach(({ id }) => this.set(scope, node, id, this.texture(property, array ? 'UnityTexture2DArray' : 'UnityTexture2D')));
            }
            case 'CubemapAsset':
            case 'Texture3DAsset':
                return outputs.forEach(({ id }) => this.set(scope, node, id, this.absent(node.type === 'CubemapAsset' ? 'UnityTextureCube' : 'UnityTexture3D')));
            case 'SplitTextureTransform': {
                const texture = this.inputOf(scope, node, inputs[0]);
                this.set(scope, node, 1, { text: 'float2(1.0, 1.0)', type: 'float2' });
                this.set(scope, node, 2, { text: 'float2(0.0, 0.0)', type: 'float2' });
                return this.set(scope, node, 3, texture);
            }
            case 'SampleVirtualTexture':
                return this.writeVirtualTexture(scope, node, outputs);
            case 'CustomTextureSelf':
                this.useScene();
                return outputs.forEach((slot) => this.set(scope, node, slot.id, slot.kind === 'Texture2D' ? { text: 'sceneImage', type: 'UnityTexture2D' } : this.absent(slotType(slot))));
        }
        if (node.type === 'UV') {
            // Every UV node gives the same
            let source = scope.values.get('uv');
            if (!source) scope.values.set('uv', (source = this.keep(scope, 'uv4', `float4(${this.need(scope, 'uv')}, 0.0, 0.0)`, 'float4')));
            for (const { id } of outputs) this.set(scope, node, id, source);
            return;
        }
        const spec = findSpec(node.type);
        if (spec) return this.writeSpec(scope, node, spec, inputs, outputs);
        this.notice('node', node.name || node.type);
        this.writeUnknown(scope, node, inputs, outputs);
    }

    /** Lets through what arrives, or what the model has, so that the rest of the graph still shows. */
    private writeUnknown(scope: Scope, node: GraphNode, inputs: Slot[], outputs: Slot[]) {
        const numeric = inputs.filter((input) => sizeOf(slotType(input)));
        const connected = numeric.filter((input) => this.edgeTo(scope.graph, node, input));
        for (const output of outputs) {
            const type = isDynamic(output) ? 'float4' : slotType(output);
            if (isTexture(type) || type === 'UnitySamplerState') {
                this.set(scope, node, output.id, /2D$|State$/.test(type) ? { text: '', type } : this.absent(type));
                continue;
            }
            const size = sizeOf(type);
            const label = output.name.toLowerCase();
            const alike = (input: Slot) => input.name.toLowerCase() === label;
            const fits = (input: Slot) => sizeOf(this.inputOf(scope, node, input).type) === size;
            const input = connected.find(alike) ?? connected.find(fits) ?? numeric.find((input) => alike(input) && fits(input));
            let source: Source | undefined;
            if (input) source = this.inputOf(scope, node, input);
            else if (size === 3 && /position|vertex|offset/.test(label + node.name.toLowerCase())) source = { text: this.need(scope, 'position'), type };
            else if (size === 3 && /normal/.test(label)) source = { text: this.need(scope, 'normal'), type };
            else if (size === 3 && /tangent/.test(label)) source = { text: this.need(scope, 'tangent'), type };
            else if (size === 1 && /alpha|mask|opacity|fade/.test(label + node.name.toLowerCase())) source = { text: '1.0', type };
            else if (size && connected[0] && size > 1) source = this.inputOf(scope, node, connected[0]);
            const empty = matrixSize(type) ? matrixText(null, matrixSize(type)) : adapt({ text: '0.5', type: 'float' }, type);
            this.set(scope, node, output.id, source && size ? this.keep(scope, codeName(node.name, 'node'), adapt(source, type), type) : { text: empty, type });
        }
    }

    /** The size that the vectors of a node take: the smallest of what is connected, without counting single numbers. */
    private dynamicSize(sources: Source[]): number {
        const sizes = sources.map(({ type }) => (type === 'bool' ? 1 : sizeOf(type))).filter((size) => size > 1);
        return sizes.length ? Math.min(...sizes) : 1;
    }

    private writeSpec(scope: Scope, node: GraphNode, spec: NodeSpec, inputs: Slot[], outputs: Slot[]) {
        const sources = new Map<number, Source>();
        const sourceOf = (slot: Slot): Source => {
            let source = sources.get(slot.id);
            if (!source) sources.set(slot.id, (source = this.inputOf(scope, node, slot)));
            return source;
        };
        const find = (id: number) => inputs.find((slot) => slot.id === id);
        const dynamic = inputs.filter(isDynamic);
        const connected = dynamic.filter((slot) => this.edgeTo(scope.graph, node, slot)).map(sourceOf);
        const matrices = connected.map(({ type }) => matrixSize(type)).filter(Boolean);
        const size = matrices.length ? Math.min(...matrices) : dynamic.some(({ kind }) => kind === 'DynamicMatrix') ? 2 : this.dynamicSize(connected);

        /** The type an input ends up with. */
        const typeOf = (slot: Slot, source: Source): string => {
            if (!isDynamic(slot)) return slotType(slot);
            if (matrixSize(source.type)) return `float${size}x${size}`;
            return size === 1 ? 'float' : `float${size}`;
        };
        const names = codeName(node.name || node.type, 'node');
        const view: NodeView = {
            size,
            version: node.version,
            raw: node.raw,
            need: (need) => this.need(scope, need),
            connected: (id) => Boolean(find(id) && this.edgeTo(scope.graph, node, find(id)!)),
            source: (id) => {
                const slot = find(id) ?? node.slots.find((slot) => slot.id === id);
                if (!slot) return { text: '', type: 'float' };
                if (slot.output) return { text: '', type: isDynamic(slot) ? `float${size === 1 ? '' : size}` : slotType(slot) };
                const source = sourceOf(slot);
                // Without a connection it has the size of the others
                const own = isDynamic(slot) && !this.edgeTo(scope.graph, node, slot) && slot.kind !== 'DynamicMatrix';
                const type = own ? typeOf(slot, source) : source.type;
                return { text: wrap(own ? adapt(source, type) : source.text), type };
            },
            input: (id) => {
                const slot = find(id);
                if (!slot) return '0.0';
                const source = sourceOf(slot);
                const type = typeOf(slot, source);
                const value = adapt(source, type);
                if (!isDynamic(slot) || MEASURED.test(node.type)) return wrap(value);
                // A single number goes with any vector, and says more than a vector made of it
                if (sizeOf(source.type) === 1) return wrap(source.text);
                return /^float[2-4]\((-?[\d.e+-]+)(?:, \1)+\)$/.exec(value)?.[1] ?? wrap(value);
            },
            texture: (id, samplerId) => {
                const slot = find(id);
                if (!slot) return null;
                let source = sourceOf(slot);
                if (!source.text || !isTexture(source.type)) return null;
                const sampler = samplerId === undefined ? undefined : find(samplerId);
                const state = sampler && this.edgeTo(scope.graph, node, sampler) ? sourceOf(sampler) : undefined;
                const normal = node.raw.m_TextureType === 1;
                if (source.global) source = this.texture(source.global, source.type, state?.sampler, normal);
                return { image: source.text, sampler: state?.text ? state.text : source.text };
            },
            blank: (id) => {
                const type = this.fallback(find(id)?.raw.m_DefaultType);
                return { white: 'float4(1.0, 1.0, 1.0, 1.0)', black: 'float4(0.0, 0.0, 0.0, 0.0)', grey: 'float4(0.5, 0.5, 0.5, 0.5)', normal: 'float4(0.5, 0.5, 1.0, 1.0)', red: 'float4(1.0, 0.0, 0.0, 0.0)' }[type];
            },
            scene: () => this.useScene(),
            report: (message) => this.notice('note', message)
        };
        let shared = '';
        const fill = (value: string) =>
            value.replace(/\$(\d+|D|s)(\.[xyzwrgba]+)?/g, (_, name: string, letters = '') => {
                if (name === 'D') return (size === 1 ? '' : String(size)) + letters;
                if (name === 's') return shared + letters;
                return view.input(Number(name)) + letters;
            });
        const read = (value: NodeSpec['outputs'][number]) => fill(typeof value === 'string' ? value : value(view));
        const used = outputs.filter(({ id }) => scope.graph.edges.some(({ from }) => from.node === node.id && from.slot === id));

        const matrixResult = size > 1 && matrices.length > 0;
        const finalType = (slot: Slot): string => {
            const forced = spec.size?.(view);
            if (forced) return forced === 1 ? 'float' : `float${forced}`;
            if (!isDynamic(slot)) return slotType(slot);
            if (!matrixResult) return size === 1 ? 'float' : `float${size}`;
            // Only a matrix by a matrix gives another one
            const vectors = connected.some(({ type }) => sizeOf(type) > 1) || slot.kind === 'DynamicVector';
            return vectors ? `float${size}` : `float${size}x${size}`;
        };
        if (spec.shared && used.length) {
            const type = fill(typeof spec.shared.type === 'string' ? spec.shared.type : spec.shared.type(view));
            shared = this.keep(scope, this.sharedName(names, node, inputs, sources), read(spec.shared.value), type).text;
        }
        for (const slot of used) {
            const output = spec.outputs[slot.id] ?? (used.length === 1 ? Object.values(spec.outputs)[0] : undefined);
            if (output === undefined) {
                this.set(scope, node, slot.id, { text: adapt({ text: '0.0', type: 'float' }, finalType(slot)), type: finalType(slot) });
                continue;
            }
            const type = finalType(slot);
            const several = Object.keys(spec.outputs).length > 1 && !spec.shared;
            this.set(scope, node, slot.id, this.keep(scope, several ? `${names}${this.outputName(slot)}` : names, read(output), type));
        }
    }

    /** What a texture gives is named after it. */
    private sharedName(name: string, node: GraphNode, inputs: Slot[], sources: Map<number, Source>): string {
        const image = inputs.map(({ id }) => sources.get(id)).find((source) => source && isTexture(source.type) && source.text)?.text;
        return image && /Texture/.test(node.type) ? `${image.replace(/With\w+Sampler\d+$/, '')}Texel` : name;
    }

    private outputName({ name }: Slot): string {
        const clean = codeName(name, 'out').replace(/Value$/, '');
        return clean === 'out' ? '' : clean[0].toUpperCase() + clean.slice(1);
    }

    private useScene() {
        if (!this.globals.has('sceneImage')) {
            this.program.translator.addExternal('sceneImage', { text: 'sceneImage', sampler: 'bilinearSampler', type: { kind: 'texture', dimension: '2d', paired: true } });
            this.globals.set('sceneImage', { text: 'sceneImage', type: 'UnityTexture2D' });
        }
        this.scene = true;
    }

    private writeChoice(scope: Scope, node: GraphNode, inputs: Slot[], outputs: Slot[]) {
        const reference = isRecord(node.raw.m_Keyword) ? node.raw.m_Keyword.m_Id : isRecord(node.raw.m_Dropdown) ? node.raw.m_Dropdown.m_Id : node.raw.m_KeywordGuidSerialized;
        const id = text(reference);
        const choice = [...scope.graph.keywords, ...scope.graph.dropdowns].find((choice) => choice.id === id || choice.guid === id);
        const type = ((size) => (size === 1 ? 'float' : `float${size}`))(this.dynamicSize(inputs.filter((slot) => this.edgeTo(scope.graph, node, slot)).map((slot) => this.inputOf(scope, node, slot))));
        const value = (slot: Slot | undefined) => (slot ? adapt(this.inputOf(scope, node, slot), type) : adapt({ text: '0.0', type: 'float' }, type));
        const name = codeName(node.name || 'option', 'option');
        let result: string;
        if (!choice) result = value(inputs[0]);
        else if (!choice.entries.length) result = `${this.choice(scope, choice)} > 0.5 ? ${value(inputs.find(({ id }) => id === 1))} : ${value(inputs.find(({ id }) => id === 2))}`;
        else {
            const selected = this.choice(scope, choice);
            const branches = choice.entries.map((entry, i) => value(inputs.find(({ id }) => id === entry.id) ?? inputs[i]));
            result = branches.reduceRight((rest, branch, i) => (i === branches.length - 1 ? branch : `${selected} < ${i}.5 ? ${branch} : ${rest}`));
        }
        const source = this.keep(scope, `${name}Choice`, result, type);
        outputs.forEach(({ id }) => this.set(scope, node, id, source));
    }

    private writeInterpolator(scope: Scope, node: GraphNode, outputs: Slot[]) {
        const wanted = text(node.raw.customBlockNodeName);
        const block = this.graph.outputs.find(({ raw }) => new RegExp(`^VertexDescription\\.${wanted.replace(/\W/g, '\\$&')}(#\\d)?$`).test(text(raw.m_SerializedDescriptor)));
        if (!block) return this.writeUnknown(scope, node, [], outputs);
        const size = Number(/#(\d)$/.exec(text(block.raw.m_SerializedDescriptor))?.[1] ?? sizeOf(slotType(outputs[0])));
        const type = size === 1 ? 'float' : `float${size}`;
        let passed = this.interpolators.get(wanted);
        if (!passed) {
            passed = { node: block, name: this.global(codeName(wanted, 'passed')), type };
            this.interpolators.set(wanted, passed);
        }
        for (const { id } of outputs) this.set(scope, node, id, scope.stage === 'fragment' && !scope.parameters ? { text: `v.${passed.name}`, type } : { text: adapt({ text: '0.0', type: 'float' }, type), type });
    }

    private writeVirtualTexture(scope: Scope, node: GraphNode, outputs: Slot[]) {
        const edge = scope.graph.edges.find(({ to }) => to.node === node.id && to.slot === 1);
        const from = edge && scope.graph.nodes.get(edge.from.node);
        const id = text(isRecord(from?.raw.m_Property) ? from.raw.m_Property.m_Id : from?.raw.m_PropertyGuidSerialized);
        const property = scope.graph.properties.find((property) => property.id === id || property.guid === id);
        const value = isRecord(property?.raw.m_Value) ? property.raw.m_Value : isRecord(from?.raw.vtProperty) && isRecord(from.raw.vtProperty.m_Value) ? from.raw.vtProperty.m_Value : {};
        const layers = list(value.layers).filter(isRecord);
        const uvSlot = node.slots.find((slot) => slot.id === 0 && !slot.output);
        const uv = uvSlot ? adapt(this.inputOf(scope, node, uvSlot), 'float2') : this.need(scope, 'uv');
        const types = list(node.raw.m_TextureTypes);
        outputs.forEach((slot, i) => {
            const layer = layers[i] ?? {};
            const normal = types[i] === 1;
            const { text: image } = this.texture({ label: text(layer.layerName) || slot.name, guid: assetGuid(layer.layerTexture), fallback: normal ? 'normal' : 'white' }, 'UnityTexture2D', undefined, normal);
            const sample = `${image}.Sample(${image}, ${uv})`;
            this.set(scope, node, slot.id, this.keep(scope, `${image}Texel`, normal ? `float4(UnpackNormal(${sample}), 1.0)` : sample, 'float4'));
        });
    }

    // Functions

    private writeFunction(scope: Scope, node: GraphNode, inputs: Slot[], outputs: Slot[]) {
        const original = text(node.raw.m_FunctionName);
        const inside = number(node.raw.m_SourceType) === 1;
        const label = original || node.name;
        const fail = () => {
            this.notice('function', label);
            this.writeUnknown(scope, node, inputs, outputs);
        };
        if (!outputs.length) return;
        if (outputs.some((slot) => isTexture(slotType(slot)))) return fail();
        const code = inside ? null : this.library.code(node, original);
        const key = inside ? `node ${node.id}` : `file ${code?.key ?? ''}`;
        const mode = this.modes.get(key) ?? 'whole';
        if ((!inside && !code) || mode === 'none' || !/^[A-Za-z_]\w*$/.test(original)) return fail();
        const macros = mode === 'preview' ? ['SHADERGRAPH_PREVIEW 1'] : [];

        // How each one is called inside, which is the name of its slot
        const nameOf = (slot: Slot) => slot.reference.replace(/\W+/g, '') || `value${slot.id}`;
        const typeOf = (slot: Slot) => (isDynamic(slot) ? 'float4' : slotType(slot));
        let name = original;
        if (inside) {
            name = this.functionNames.get(node.id) ?? this.global(`${original}_float`);
            if (!this.functionNames.has(node.id)) {
                this.functionNames.set(node.id, name);
                const parameters = [...inputs.map((slot) => `${typeOf(slot)} ${nameOf(slot)}`), ...outputs.map((slot) => `out ${typeOf(slot)} ${nameOf(slot)}`)];
                // $precision is what Unity replaces with float or half
                const body = text(node.raw.m_FunctionBody).replace(/\$precision/g, 'float');
                this.program.add(`void ${name}(${parameters.join(', ')}) {\n${body}\n}`, { section: 'graph', source: key, macros });
            }
        } else if (code && !this.files.has(key)) {
            this.files.add(key);
            this.program.add(code.text, { section: 'graph', source: key, include: this.library.include, macros });
        }
        const { translator } = this.program;
        const called = [`${name}_float`, `${name}_half`, name].find((option) => translator.hasFunction(option));
        if (!called) {
            // It could not be read: another try with less of it
            if (mode === 'whole') throw Object.assign(new HlslError(`${original} could not be read`, 1), { source: key });
            return fail();
        }
        const args = inputs.map((slot) => {
            const source = this.inputOf(scope, node, slot);
            const type = typeOf(slot);
            if (type === 'UnitySamplerState') {
                // Any texture brings the sampler to use
                if (source.text) return source.text;
                const state = source.sampler ?? { filter: 'mipmap', wrap: 'repeat' };
                return this.samplerName(state);
            }
            if (isTexture(type)) return source.text || this.texture({ label: slot.name, guid: '', fallback: 'white' }, type).text;
            return adapt(source, type);
        });
        const names = outputs.map((slot) => {
            const base = codeName(slot.name, 'result').replace(/Value$/, '');
            const final = this.local(scope, base === 'out' || base === 'result' || base === 'output' ? codeName(original.replace(/_(float|half)$/, ''), 'result') : base);
            scope.lines.push(`    ${typeOf(slot)} ${final};`);
            this.set(scope, node, slot.id, { text: final, type: typeOf(slot) });
            return final;
        });
        scope.lines.push(`    ${called}(${[...args, ...names].join(', ')});`);
    }

    private readonly functionNames = new Map<string, string>();

    private samplerName({ filter, wrap: edge }: NonNullable<Source['sampler']>): string {
        const name = `${{ linear: 'bilinear', nearest: 'nearest', mipmap: 'trilinear' }[filter]}${edge === 'repeat' ? 'Repeat' : ''}Sampler`;
        if (!this.globals.has(name)) {
            this.program.translator.addExternal(name, { text: name, type: { kind: 'sampler' } });
            this.globals.set(name, { text: name, type: 'UnitySamplerState' });
        }
        return name;
    }

    private writeSubgraph(scope: Scope, node: GraphNode, inputs: Slot[], outputs: Slot[]) {
        const found = this.depth < MAX_DEPTH ? this.library.subgraph(node) : null;
        if (!found) {
            this.notice('subgraph', node.name && node.name !== 'Sub-graph' && node.name !== 'Sub Graph' ? node.name : 'A subgraph without a name');
            return this.writeUnknown(scope, node, inputs, outputs);
        }
        const fn = this.subgraphFunction(found, scope.stage);
        const ids = list(node.raw.m_PropertyIds).map((id) => number(id));
        const guids = list(node.raw.m_PropertyGuids).map(text);
        const slotOf = (property: Property) => {
            const known = guids.indexOf(property.guid);
            return (known >= 0 ? inputs.find(({ id }) => id === ids[known]) : undefined) ?? inputs.find(({ reference }) => reference === property.reference) ?? inputs.find(({ name }) => name === property.name);
        };
        const args = fn.inputs.flatMap(({ property, type, connectable }) => {
            const slot = slotOf(property);
            const edge = slot && this.edgeTo(scope.graph, node, slot);
            const source = slot ? this.inputOf(scope, node, slot) : null;
            const state = connectable ? [String(Boolean(edge))] : [];
            if (isTexture(type)) return [source?.text || (type === 'UnityTexture2D' ? this.texture({ label: property.name, guid: assetGuid(property.raw.m_Value), fallback: this.fallback(property.raw.m_DefaultType) }, type).text : this.absent(type).text), ...state];
            if (type === 'UnitySamplerState') return [source?.text || this.samplerName(source?.sampler ?? { filter: 'mipmap', wrap: 'repeat' }), ...state];
            if (type === 'Gradient') return [source?.text || this.gradient(scope, isRecord(property.raw.m_Value) ? property.raw.m_Value : {}), ...state];
            return [source ? adapt(source, type) : this.propertyDefault(property, type), ...state];
        });
        const dropdowns = list(node.raw.m_Dropdowns).map(text);
        const selected = list(node.raw.m_DropdownSelectedEntries).map(text);
        for (const choice of fn.choices) {
            const at = dropdowns.indexOf(choice.reference);
            const entry = choice.entries.findIndex(({ name }) => name === selected[at]);
            args.push(`${entry >= 0 ? entry : choice.value}.0`);
        }
        for (const need of fn.needs) args.push(this.need(scope, need));

        for (const [id, from] of fn.passed) {
            const property = typeof from === 'string' ? fn.inputs.find(({ property }) => property.id === from)?.property : undefined;
            const slot = property && slotOf(property);
            const source = typeof from !== 'string' ? from : slot && this.inputOf(scope, node, slot);
            if (source) this.set(scope, node, id, source);
        }
        const single = fn.outputs.size === 1;
        const names = [...fn.outputs].map(([id, type]) => {
            const slot = outputs.find((slot) => slot.id === id);
            const own = slot && codeName(slot.name, 'result').replace(/Value$/, '');
            const final = this.local(scope, !own || single || /^(out|output|result)\d*$/.test(own) ? `${codeName(found.name, 'subgraph')}Result` : own);
            scope.lines.push(`    ${type} ${final};`);
            this.set(scope, node, id, { text: final, type });
            return final;
        });
        if (names.length) scope.lines.push(`    ${fn.name}(${[...args, ...names].join(', ')});`);
    }

    private propertyDefault(property: Property, type: string): string {
        if (type === 'bool') return String(property.raw.m_Value === true);
        if (matrixSize(type)) return matrixText(property.raw.m_Value, matrixSize(type));
        return vectorText(numbers(property.raw.m_Value).slice(0, sizeOf(type)));
    }

    /** Each subgraph is one function, no matter how many nodes use it. */
    private subgraphFunction({ key, name, graph }: { key: string; name: string; graph: Graph }, stage: Stage): SubgraphFunction {
        const id = `${key} ${stage}`;
        const existing = this.subgraphs.get(id);
        if (existing) return existing;
        const parameters = new Map<string, Source>();
        const scope = this.createScope(graph, stage, parameters);
        const inputs = graph.properties.filter(({ kind }) => kind !== 'VirtualTexture').map((property) => {
            const type = property.kind === 'Color' ? 'float4' : (TYPES[property.kind] ?? 'float');
            const parameter = this.local(scope, codeName(property.name, 'input'));
            const connectable = property.raw.m_UseCustomSlotLabel === true;
            parameters.set(property.id, { text: parameter, type });
            if (connectable) parameters.set(`${property.id} connected`, { text: `${parameter}Connected`, type: 'bool' });
            return { property, type, connectable, parameter };
        });
        const choices = graph.dropdowns.map((choice) => {
            const parameter = this.local(scope, codeName(choice.name, 'option'));
            parameters.set(choice.id, { text: parameter, type: 'float' });
            return { choice, parameter };
        });
        this.depth++;
        const [output] = graph.outputs;
        const slots = output?.slots.filter(({ output }) => !output) ?? [];
        const passed: SubgraphFunction['passed'] = new Map();
        const numeric = slots.filter((slot) => {
            const type = slotType(slot);
            if (!isTexture(type) && type !== 'UnitySamplerState') return true;
            const source = this.inputOf(scope, output, slot);
            passed.set(slot.id, graph.properties.find(({ id }) => source.text && parameters.get(id)?.text === source.text)?.id ?? source);
            return false;
        });
        const results = numeric.map((slot) => {
            const type = isDynamic(slot) ? 'float4' : slotType(slot);
            return { slot, type, value: adapt(this.inputOf(scope, output, slot), type), name: this.local(scope, numeric.length === 1 ? 'result' : `${codeName(slot.name, 'result')}Result`) };
        });
        this.depth--;
        const needs = NEED_ORDER.filter((need) => scope.needs.has(need) && !this.onlyDerived(scope, need));
        const fn: SubgraphFunction = {
            name: this.global(`Graph${codeName(name, 'subgraph').replace(/^./, (letter) => letter.toUpperCase())}`),
            inputs,
            choices: choices.map(({ choice }) => choice),
            needs,
            passed,
            outputs: new Map(results.map(({ slot, type }) => [slot.id, type]))
        };
        const list = [
            ...inputs.flatMap(({ type, parameter, connectable }) => [`${type} ${parameter}`, ...(connectable ? [`bool ${parameter}Connected`] : [])]),
            ...choices.map(({ parameter }) => `float ${parameter}`),
            ...needs.map((need) => `${NEEDS[need].type} ${NEEDS[need].name}`),
            ...results.map((result) => `out ${result.type} ${result.name}`)
        ];
        this.functions.push([`// Subgraph: ${name.replace(/\s+/g, ' ')}`, `void ${fn.name}(${list.join(', ')}) {`, ...scope.lines, ...results.map((result) => `    ${result.name} = ${result.value};`), '}'].join('\n'));
        this.subgraphs.set(id, fn);
        return fn;
    }

    /** Asked for by another value, and not by any node: the function does not need to receive it. */
    private onlyDerived(scope: Scope, need: Need): boolean {
        const { name } = NEEDS[need];
        const word = new RegExp(`\\b${name}\\b`);
        return !scope.lines.some((line) => word.test(line)) && ![...scope.values.values()].some(({ text }) => word.test(text));
    }
}

const toScreen = (value: number) => Number((value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055).toFixed(4));

import { gzipSync } from 'node:zlib';
import { describe, expect, test } from 'vitest';
import type { Language } from '../project';
import { createLibrary, importGraph, mainGraphs, matchImages, noFiles, readFiles, type UnityFiles } from '.';
import { readGraph } from './graph';

// Graphs written for these tests, in the two formats of Unity

interface TestSlot {
    id: number;
    kind: string;
    name: string;
    output?: boolean;
    more?: object;
}
interface TestNode {
    id: string;
    type: string;
    name?: string;
    slots?: TestSlot[];
    more?: object;
}
interface TestGraph {
    nodes: TestNode[];
    /** "from:slot to:slot" */
    edges?: string[];
    properties?: { id: string; kind: string; name: string; value: unknown; more?: object }[];
    /** Ids of nodes that are blocks. */
    blocks?: string[];
    target?: object;
}

const NAMESPACE = 'UnityEditor.ShaderGraph.';
const input = (id: number, kind: string, name: string, value?: unknown): TestSlot => ({ id, kind, name, more: { m_Value: value } });
const output = (id: number, kind: string, name: string): TestSlot => ({ id, kind, name, output: true });
const slotJson = ({ id, name, output, more }: TestSlot) => ({ m_Id: id, m_DisplayName: name, m_SlotType: output ? 1 : 0, m_ShaderOutputName: name.replace(/\W/g, ''), ...more });
const splitEdge = (edge: string) => edge.split(' ').map((end) => end.split(':')).map(([node, slot]) => ({ node, slot: Number(slot) }));

function current({ nodes, edges = [], properties = [], blocks = [], target }: TestGraph): string {
    const objects: object[] = [
        {
            m_SGVersion: 3,
            m_Type: `${NAMESPACE}GraphData`,
            m_ObjectId: 'root',
            m_Properties: properties.map(({ id }) => ({ m_Id: id })),
            m_Nodes: nodes.map(({ id }) => ({ m_Id: id })),
            m_Edges: edges.map(splitEdge).map(([from, to]) => ({ m_OutputSlot: { m_Node: { m_Id: from.node }, m_SlotId: from.slot }, m_InputSlot: { m_Node: { m_Id: to.node }, m_SlotId: to.slot } })),
            m_FragmentContext: { m_Blocks: blocks.map((id) => ({ m_Id: id })) },
            ...(target && { m_ActiveTargets: [{ m_Id: 'target' }] })
        },
        ...(target ? [{ m_Type: 'UnityEditor.Rendering.Universal.ShaderGraph.UniversalTarget', m_ObjectId: 'target', ...target }] : []),
        ...properties.map(({ id, kind, name, value, more }) => ({ m_Type: `${NAMESPACE}Internal.${kind}ShaderProperty`, m_ObjectId: id, m_Guid: { m_GuidSerialized: `guid-${id}` }, m_Name: name, m_DefaultReferenceName: `_${name.replace(/\W/g, '')}`, m_Value: value, ...more }))
    ];
    for (const { id, type, name = type.replace(/Node$/, ''), slots = [], more } of nodes) {
        objects.push({ m_SGVersion: 1, m_Type: `${NAMESPACE}${type}`, m_ObjectId: id, m_Name: name, m_Slots: slots.map((slot) => ({ m_Id: `${id}-${slot.id}-${slot.output ? 'out' : 'in'}` })), ...more });
        objects.push(...slots.map((slot) => ({ m_Type: `${NAMESPACE}${slot.kind}MaterialSlot`, m_ObjectId: `${id}-${slot.id}-${slot.output ? 'out' : 'in'}`, ...slotJson(slot) })));
    }
    return objects.map((object) => JSON.stringify(object, null, 4)).join('\n\n');
}

function legacy({ nodes, edges = [], properties = [] }: TestGraph): string {
    const wrap = (type: string, json: object) => ({ typeInfo: { fullName: type }, JSONnodeData: JSON.stringify(json) });
    return JSON.stringify({
        m_SerializedProperties: properties.map(({ id, kind, name, value, more }) => wrap(`${NAMESPACE}${kind}ShaderProperty`, { m_Guid: { m_GuidSerialized: id }, m_Name: name, m_Value: value, ...more })),
        m_SerializableNodes: nodes.map(({ id, type, name = type.replace(/Node$/, ''), slots = [], more }) => wrap(`${NAMESPACE}${type}`, { m_GuidSerialized: id, m_Name: name, m_SerializableSlots: slots.map((slot) => wrap(`${NAMESPACE}${slot.kind}MaterialSlot`, slotJson(slot))), ...more })),
        m_SerializableEdges: edges.map(splitEdge).map(([from, to]) => wrap('UnityEditor.Graphing.Edge', { m_OutputSlot: { m_SlotId: from.slot, m_NodeGUIDSerialized: from.node }, m_InputSlot: { m_SlotId: to.slot, m_NodeGUIDSerialized: to.node } }))
    });
}

const block = (id: string, name: string, kind: string, value: unknown): TestNode => ({ id, type: 'BlockNode', slots: [input(0, kind, name, value)], more: { m_SerializedDescriptor: `SurfaceDescription.${name.replace(/\W/g, '')}` } });
const propertyNode = (id: string, property: string, kind: string): TestNode => ({ id, type: 'PropertyNode', slots: [output(0, kind, 'Out')], more: { m_Property: { m_Id: property }, m_PropertyGuidSerialized: property } });

const load = (name: string, text: string, files: UnityFiles = noFiles(), language: Language = 'glsl') => importGraph({ graph: readGraph(text), name, language, library: createLibrary(files), picture: () => null });
const main = ({ project }: ReturnType<typeof load>) => project.passes.find(({ type }) => type === 'mesh' || type === 'image')!;
const fragment = (code: string) => /mainFragment[^]*?\n}/.exec(code)![0];
const file = (path: string, text: string | Uint8Array<ArrayBuffer>) => ({ path, data: new Blob([text]) });

/** color * uv.x */
const nodes: TestNode[] = [
    propertyNode('color', 'tint', 'Vector4'),
    { id: 'uv', type: 'UVNode', slots: [output(0, 'Vector4', 'Out')], more: { m_OutputChannel: 0 } },
    { id: 'split', type: 'SplitNode', slots: [input(0, 'DynamicVector', 'In'), output(1, 'Vector1', 'R'), output(2, 'Vector1', 'G')] },
    { id: 'multiply', type: 'MultiplyNode', slots: [input(0, 'DynamicValue', 'A'), input(1, 'DynamicValue', 'B', { e00: 2, e01: 2, e02: 2, e03: 2 }), output(2, 'DynamicValue', 'Out')] }
];
const edges = ['uv:0 split:0', 'split:1 multiply:1', 'color:0 multiply:0'];
const properties = [{ id: 'tint', kind: 'Color', name: 'Tint', value: { r: 1, g: 0.5, b: 0, a: 1 } }];

describe('the two formats of Unity', () => {
    const newer = current({ nodes: [...nodes, block('base', 'BaseColor', 'ColorRGB', { x: 1, y: 1, z: 1 })], edges: [...edges, 'multiply:2 base:0'], properties, blocks: ['base'] });
    const older = legacy({ nodes: [...nodes, { id: 'master', type: 'UnlitMasterNode', slots: [input(0, 'ColorRGB', 'Color', { x: 1, y: 1, z: 1 })] }], edges: [...edges, 'multiply:2 master:0'], properties });

    test.each([['current', newer], ['legacy', older]] as const)('%s', (format, text) => {
        expect(readGraph(text).format).toBe(format);
        const result = load('Test', text);
        expect(result.notices).toEqual([]);
        const pass = main(result);
        expect(pass.uniforms).toEqual([{ name: 'tint', type: 'color', value: [1, 0.5, 0], min: 0, max: 1 }]);
        expect(fragment(pass.code)).toBe(`mainFragment(Varyings v) {
    vec2 uv = v.texcoord;
    vec4 tintLinear = vec4(srgbToLinear(tint), 1.0);
    vec4 uv4 = vec4(uv, 0.0, 0.0);
    vec4 multiply = tintLinear * uv4.r;

    // What the graph gives
    vec3 baseColor = multiply.xyz;
    return vec4(linearToSRGB(baseColor), 1.0);
}`);
        expect(result.project.passes.map(({ type }) => type)).toEqual(['common', 'mesh']);
    });

    test('files that are not a graph', () => {
        expect(() => readGraph('version https://git-lfs.github.com/spec/v1\noid sha256:0')).toThrow(/Git LFS/);
        expect(() => readGraph('{ "a": 1 }')).toThrow(/not a Shader Graph/);
        expect(() => readGraph('{ "a": ')).toThrow();
        expect(() => readGraph(current({ nodes: [] }))).toThrow(/empty/);
    });
});

test('a lit graph that clips and mixes', () => {
    const text = current({
        nodes: [block('base', 'BaseColor', 'ColorRGB', { x: 0.5, y: 0.5, z: 0.5 }), block('alpha', 'Alpha', 'Vector1', 1), block('smooth', 'Smoothness', 'Vector1', 0.5), propertyNode('value', 'fade', 'Vector1')],
        edges: ['value:0 alpha:0'],
        properties: [{ id: 'fade', kind: 'Vector1', name: 'Fade', value: 0.25, more: { m_FloatType: 1, m_RangeValues: { x: 0, y: 2 } } }],
        blocks: ['base', 'alpha', 'smooth'],
        target: { m_SurfaceType: 1, m_AlphaClip: true }
    });
    for (const language of ['glsl', 'wgsl'] as const) {
        const result = load('Lit', text, noFiles(), language);
        expect(result.project.passes.map(({ type }) => type)).toEqual(['common', 'mesh', 'image']);
        const [, mesh, image] = result.project.passes;
        expect(mesh.uniforms).toEqual([{ name: 'fade', type: 'float', value: [0.25], min: 0, max: 2 }]);
        expect(mesh.code).toContain('fade - 0.5 < 0.0');
        expect(mesh.code).toContain('shadeMetallic(');
        expect(image.channels[0]).toEqual({ kind: 'pass', passId: mesh.id });
        expect(image.code).toContain('#define modelImage iChannel0');
    }
});

test('a graph over the whole screen reads what the camera sees', () => {
    const graph = (kind: string) =>
        [
            current({
                nodes: [
                    propertyNode('screen', 'image', 'Texture2D'),
                    { id: 'sample', type: 'SampleTexture2DNode', slots: [input(1, 'Texture2DInput', 'Texture'), output(0, 'Vector4', 'RGBA')] },
                    block('base', 'BaseColor', 'ColorRGB', { x: 0, y: 0, z: 0 })
                ],
                edges: ['screen:0 sample:1', 'sample:0 base:0'],
                properties: [{ id: 'image', kind: 'Texture2D', name: 'Main Texture', value: {}, more: { m_OverrideReferenceName: '_MainTex' } }],
                blocks: ['base'],
                target: { m_ActiveSubTarget: { m_Id: 'sub' } }
            }),
            JSON.stringify({ m_Type: `UnityEditor.Rendering.Universal.ShaderGraph.${kind}`, m_ObjectId: 'sub' })
        ].join('\n\n');
    const screen = load('Filter', graph('UniversalFullscreenSubTarget'));
    expect(screen.textures).toEqual([]);
    expect(screen.project.passes.map(({ name }) => name)).toEqual(['Common', 'Scene', 'Image']);
    expect(screen.project.passes[2].channels[0]).toEqual({ kind: 'pass', passId: screen.project.passes[1].id });
    // On a model it is an image like any other
    expect(load('Model', graph('UniversalUnlitSubTarget')).textures.map(({ label }) => label)).toEqual(['Main Texture']);
});

test('colors brighter than the screen are a color and an intensity', () => {
    const text = current({
        nodes: [propertyNode('shine', 'glow', 'Vector4'), block('base', 'BaseColor', 'ColorRGB', { x: 0, y: 0, z: 0 })],
        edges: ['shine:0 base:0'],
        properties: [{ id: 'glow', kind: 'Color', name: 'Glow', value: { r: 4, g: 4, b: 0, a: 1 }, more: { m_ColorMode: 1 } }],
        blocks: ['base']
    });
    expect(main(load('Glow', text)).uniforms?.map(({ name, value }) => [name, value])).toEqual([['glow', [1, 1, 0]], ['glowIntensity', [4]]]);
});

describe('what comes in other files', () => {
    const subgraph = current({
        nodes: [propertyNode('in', 'amount', 'Vector1'), { id: 'one', type: 'OneMinusNode', slots: [input(0, 'DynamicVector', 'In'), output(1, 'DynamicVector', 'Out')] }, { id: 'out', type: 'SubGraphOutputNode', slots: [input(1, 'Vector1', 'Result')] }],
        edges: ['in:0 one:0', 'one:1 out:1'],
        properties: [{ id: 'amount', kind: 'Vector1', name: 'Amount', value: 0 }]
    });
    const graph = current({
        nodes: [
            { id: 'sub', type: 'SubGraphNode', name: 'Invert', slots: [input(77, 'Vector1', 'Amount', 0.2), output(1, 'Vector1', 'Result')], more: { m_SerializedSubGraph: '{"subGraph":{"guid":"abc123"}}', m_PropertyGuids: ['guid-amount'], m_PropertyIds: [77] } },
            { id: 'code', type: 'CustomFunctionNode', slots: [input(0, 'Vector1', 'A'), output(1, 'Vector3', 'Out')], more: { m_SourceType: 0, m_FunctionName: 'Tint', m_FunctionSource: 'def456' } },
            { id: 'image', type: 'SampleTexture2DNode', slots: [output(0, 'Vector4', 'RGBA'), { id: 1, kind: 'Texture2DInput', name: 'Texture' }, input(2, 'UV', 'UV'), input(3, 'SamplerState', 'Sampler')] },
            propertyNode('texture', 'main', 'Texture2D'),
            { id: 'multiply', type: 'MultiplyNode', slots: [input(0, 'DynamicValue', 'A'), input(1, 'DynamicValue', 'B'), output(2, 'DynamicValue', 'Out')] },
            block('base', 'BaseColor', 'ColorRGB', { x: 0, y: 0, z: 0 })
        ],
        edges: ['sub:1 code:0', 'code:1 multiply:0', 'texture:0 image:1', 'image:0 multiply:1', 'multiply:2 base:0'],
        properties: [{ id: 'main', kind: 'Texture2D', name: 'Main Texture', value: { m_SerializedTexture: '{"texture":{"guid":"fed789"}}' } }],
        blocks: ['base']
    });
    const code = 'void Tint_float(float A, out float3 Out) { Out = float3(A, _Unknown, 0); }\nfloat _Unknown;';
    const meta = (guid: string, more = '') => `fileFormatVersion: 2\nguid: ${guid}\n${more}`;

    test('missing', async () => {
        const files = await readFiles([file('Main.shadergraph', graph)]);
        const result = load('Main', graph, files);
        expect(result.notices).toEqual([{ kind: 'function', name: 'Tint' }, { kind: 'subgraph', name: 'Invert' }]);
        expect(main(result).channels[0]).toEqual({ kind: 'texture', asset: 'builtin:grid', filter: 'mipmap', wrap: 'repeat', linear: true });
    });

    test('found by their GUID', async () => {
        const settings = 'TextureImporter:\n  mipmaps:\n    enableMipMap: 1\n    sRGBTexture: 0\n  textureSettings:\n    filterMode: 0\n    wrapU: 1\n  textureType: 0\n';
        const files = await readFiles([
            file('Assets/Main.shadergraph', graph), file('Assets/Sub/Other.shadersubgraph', subgraph), file('Assets/Sub/Other.shadersubgraph.meta', meta('abc123')),
            file('Assets/Code.hlsl', code), file('Assets/Code.hlsl.meta', meta('def456')), file('Assets/a.png', 'x'), file('Assets/a.png.meta', meta('fed789', settings)), file('Assets/b.png', 'y')
        ]);
        const [found] = mainGraphs(files);
        expect(found.name).toBe('Main');
        const result = load('Main', graph, files);
        expect(result.notices).toEqual([]);
        expect(main(result).code).toContain('// Subgraph: Other\nfloat other(float amount) {\n    float oneMinus = 1.0 - amount;');
        const image = matchImages(result.textures, files.images).get(result.textures[0]);
        expect(image?.path).toBe('Assets/a.png');
        expect(image?.settings).toEqual({ normal: false, colors: false, wrap: 'clamp', filter: 'nearest' });
    });

    test('found without it, in files that come one after another', async () => {
        const first = await readFiles([file('Main.shadergraph', graph)]);
        const files = await readFiles([file('Whatever.shadersubgraph', subgraph), file('Lib.hlsl', code), file('main_texture.png', 'x'), file('photo.tga', 'x')], first);
        const result = load('Main', graph, files);
        expect(result.notices).toEqual([]);
        expect(matchImages(result.textures, files.images).size).toBe(1);
        expect(files.problems).toEqual([{ name: 'photo.tga', message: expect.stringContaining('PNG') }]);
    });

    test('inside of a .unitypackage', async () => {
        const encoder = new TextEncoder();
        const entry = (name: string, content: string) => {
            const data = encoder.encode(content);
            const block = new Uint8Array(512 + Math.ceil(data.length / 512) * 512);
            block.set(encoder.encode(name));
            block.set(encoder.encode(data.length.toString(8).padStart(11, '0')), 124);
            block.set(data, 512);
            return block;
        };
        const asset = (guid: string, path: string, content: string) => [entry(`${guid}/`, ''), entry(`${guid}/asset`, content), entry(`${guid}/asset.meta`, meta(guid)), entry(`${guid}/pathname`, `${path}\n00`)];
        const tar = Buffer.concat([...asset('aaa', 'Assets/Main.shadergraph', graph), ...asset('abc123', 'Assets/Invert.shadersubgraph', subgraph), ...asset('def456', 'Assets/Code.hlsl', code), new Uint8Array(1024)]);
        const files = await readFiles([file('Pack.unitypackage', new Uint8Array(gzipSync(tar)))]);
        expect(files.graphs.map(({ path, guid }) => [path, guid])).toEqual([['Assets/Main.shadergraph', 'aaa']]);
        expect(load('Main', graph, files).notices).toEqual([]);
        expect((await readFiles([file('Bad.unitypackage', 'nothing')])).problems).toHaveLength(1);
    });
});

test('a subgraph on its own shows its first output', () => {
    const text = current({ nodes: [{ id: 'uv', type: 'UVNode', slots: [output(0, 'Vector4', 'Out')] }, { id: 'out', type: 'SubGraphOutputNode', slots: [input(1, 'Vector2', 'Coordinates')] }], edges: ['uv:0 out:1'] });
    const result = load('Coordinates', text);
    expect(main(result).code).toContain('vec3(uv4.xy, 0.0)');
    expect(main(result).model).toBe('plane');
});

test('a node nobody knows lets its value through', () => {
    const text = current({
        nodes: [{ id: 'uv', type: 'UVNode', slots: [output(0, 'Vector4', 'Out')] }, { id: 'odd', type: 'SomethingNewNode', name: 'Something New', slots: [input(0, 'Vector4', 'In'), output(1, 'Vector4', 'Out')] }, block('base', 'BaseColor', 'ColorRGB', { x: 0, y: 0, z: 0 })],
        edges: ['uv:0 odd:0', 'odd:1 base:0'],
        blocks: ['base']
    });
    const result = load('Odd', text);
    expect(result.notices).toEqual([{ kind: 'node', name: 'Something New' }]);
    expect(main(result).code).toContain('vec3 baseColor = uv4.xyz;');
});

/**
 * Reads the files of Unity Shader Graph: .shadergraph and .shadersubgraph. There are two formats, and both end up as
 * the same Graph:
 * - Until 2020.1, one JSON whose nodes are more JSON written inside of strings, joined by GUID.
 * - Since 2020.2, one JSON after another, joined by object id. The outputs are blocks instead of a master node.
 */

export type Json = Record<string, unknown>;

export interface Slot {
    id: number;
    name: string;
    /** Its name in the code. */
    reference: string;
    output: boolean;
    /** The class of the slot without the last part: Vector3, DynamicVector, UV, Texture2DInput... */
    kind: string;
    raw: Json;
}

export interface GraphNode {
    id: string;
    /** The class of the node, without its namespace or the word Node. */
    type: string;
    name: string;
    /** Unity raises it when a node changes what it does. */
    version: number;
    slots: Slot[];
    raw: Json;
}

export interface Property {
    id: string;
    guid: string;
    name: string;
    /** Its name in the code. */
    reference: string;
    /** Vector1, Color, Texture2D, Boolean... */
    kind: string;
    raw: Json;
}

/** A keyword, or the dropdown of a subgraph: a value that chooses between branches. */
export interface Choice extends Property {
    /** Empty when it is only on or off. */
    entries: { id: number; name: string; reference: string }[];
    value: number;
}

export interface Edge {
    from: { node: string; slot: number };
    to: { node: string; slot: number };
}

export interface Graph {
    /** Which of the two formats it was in. */
    format: 'legacy' | 'current';
    nodes: Map<string, GraphNode>;
    edges: Edge[];
    properties: Property[];
    keywords: Choice[];
    dropdowns: Choice[];
    /** What it gives: a master node, the output of a subgraph, or blocks. */
    outputs: GraphNode[];
    subgraph: boolean;
    /** Settings of each render pipeline. */
    targets: { type: string; raw: Json; parts: { type: string; raw: Json }[] }[];
    /** The built-in mesh Unity showed it with. */
    previewMesh: string | null;
}

export class GraphError extends Error {}

export const isRecord = (value: unknown): value is Json => typeof value === 'object' && value !== null && !Array.isArray(value);
export const text = (value: unknown): string => (typeof value === 'string' ? value : '');
export const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
export const number = (value: unknown, fallback = 0): number => (typeof value === 'number' && Number.isFinite(value) ? value : fallback);
const records = (value: unknown): Json[] => list(value).filter(isRecord);

/** Unity writes some numbers that JSON does not have. */
const parseJson = (source: string): unknown => JSON.parse(source.replace(/([:[,]\s*)(-?)(NaN|Infinity)(?=\s*[,}\]])/g, (_, before: string, sign: string, word: string) => `${before}${word === 'NaN' ? 0 : `${sign}1e30`}`));

/** One JSON after another. */
function splitObjects(source: string): Json[] {
    const found: Json[] = [];
    let depth = 0;
    let start = 0;
    for (let i = 0; i < source.length; i++) {
        const char = source[i];
        if (char === '"') {
            while (++i < source.length && source[i] !== '"') if (source[i] === '\\') i++;
        } else if (char === '{') {
            if (depth++ === 0) start = i;
        } else if (char === '}' && --depth === 0) {
            const value = parseJson(source.slice(start, i + 1));
            if (isRecord(value)) found.push(value);
        }
    }
    return found;
}

/** "UnityEditor.ShaderGraph.Internal.Vector1ShaderProperty" is "Vector1". */
const shortType = (type: string, ending: RegExp) => (type.split(/[.+]/).at(-1) ?? '').replace(ending, '');

export function readGraph(source: string): Graph {
    if (source.startsWith('version https://git-lfs')) throw new GraphError('This is a link to a file in Git LFS, not the graph itself. Download the real file and try again.');
    let objects: Json[];
    try {
        objects = splitObjects(source);
    } catch {
        throw new GraphError('This file is damaged: it is not valid JSON.');
    }
    if (objects.length === 1 && Array.isArray(objects[0].m_SerializableNodes)) return complete(readLegacy(objects[0]));
    const root = objects.find(({ m_Type }) => text(m_Type).endsWith('.GraphData'));
    if (!root) throw new GraphError('This is not a Shader Graph.');
    return complete(readCurrent(root, objects));
}

function complete(graph: Graph): Graph {
    // Also what is left of files that look like a graph, but that Unity did not write
    if (!graph.outputs.some(({ slots }) => slots.length)) throw new GraphError('This graph is empty: nothing in it goes to a result.');
    return graph;
}

const isMaster = ({ type }: GraphNode) => /Master$/.test(type) || type === 'VfxMaster';

/** { typeInfo: { fullName }, JSONnodeData: "{...}" } */
function unwrap(value: unknown): { type: string; raw: Json } | null {
    if (!isRecord(value)) return null;
    const type = text(isRecord(value.typeInfo) ? value.typeInfo.fullName : '');
    try {
        const raw = typeof value.JSONnodeData === 'string' ? parseJson(value.JSONnodeData) : value.JSONnodeData;
        return isRecord(raw) ? { type, raw } : null;
    } catch {
        return null;
    }
}

const guidOf = (raw: Json) => text(isRecord(raw.m_Guid) ? raw.m_Guid.m_GuidSerialized : raw.m_GuidSerialized);

function readSlot(type: string, raw: Json): Slot {
    return { id: number(raw.m_Id), name: text(raw.m_DisplayName), reference: text(raw.m_ShaderOutputName) || text(raw.m_DisplayName), output: raw.m_SlotType === 1, kind: shortType(type, /MaterialSlot$/), raw };
}

function readProperty(type: string, raw: Json, id: string): Property {
    const name = text(raw.m_Name) || 'Property';
    const reference = text(raw.m_OverrideReferenceName).trim() || text(raw.m_DefaultReferenceName) || name;
    return { id, guid: guidOf(raw), name, reference, kind: shortType(type, /(Shader)?Property$/).replace(/^(Texture|Float)$/, (old) => (old === 'Texture' ? 'Texture2D' : 'Vector1')), raw };
}

function readChoice(type: string, raw: Json, id: string): Choice {
    return {
        ...readProperty(type, raw, id),
        entries: raw.m_KeywordType === 0 ? [] : records(raw.m_Entries).map((entry) => ({ id: number(entry.id), name: text(entry.displayName), reference: text(entry.referenceName) })),
        value: number(raw.m_Value)
    };
}

const readNode = (type: string, raw: Json, id: string, version: number, slots: Slot[]): GraphNode => ({ id, type: shortType(type, /(Abstract)?(Material)?Node(Data)?$/) || 'Unknown', name: text(raw.m_Name), version, slots, raw });

const previewMesh = (root: Json): string | null => /"?fileID\\*"?\s*:\s*(\d+)/.exec(JSON.stringify(root.m_PreviewData ?? ''))?.[1] ?? null;

function readLegacy(root: Json): Graph {
    const all = (key: string) => list(root[key]).map(unwrap).filter((item) => item !== null);
    const nodes = new Map<string, GraphNode>();
    for (const { type, raw } of all('m_SerializableNodes')) {
        const id = guidOf(raw);
        const slots = list(raw.m_SerializableSlots).map(unwrap).filter((slot) => slot !== null).map((slot) => readSlot(slot.type, slot.raw));
        nodes.set(id, readNode(type, raw, id, 0, slots));
    }
    const end = (value: unknown) => (isRecord(value) ? { node: text(value.m_NodeGUIDSerialized), slot: number(value.m_SlotId) } : { node: '', slot: 0 });
    const edges = all('m_SerializableEdges').map(({ raw }): Edge => ({ from: end(raw.m_OutputSlot), to: end(raw.m_InputSlot) }));

    const every = [...nodes.values()];
    const subgraph = every.some(({ type }) => type === 'SubGraphOutput');
    const active = nodes.get(text(root.m_ActiveOutputNodeGuidSerialized));
    const output = subgraph ? every.find(({ type }) => type === 'SubGraphOutput') : active && isMaster(active) ? active : every.find(isMaster);
    return {
        format: 'legacy',
        nodes,
        edges,
        properties: all('m_SerializedProperties').map(({ type, raw }) => readProperty(type, raw, guidOf(raw))),
        keywords: all('m_SerializedKeywords').map(({ type, raw }) => readChoice(type, raw, guidOf(raw))),
        dropdowns: [],
        outputs: output ? [output] : [],
        subgraph,
        targets: [],
        previewMesh: previewMesh(root)
    };
}

function readCurrent(root: Json, objects: Json[]): Graph {
    const byId = new Map(objects.map((object) => [text(object.m_ObjectId), object]));
    const find = (reference: unknown) => (isRecord(reference) ? byId.get(text(reference.m_Id)) : undefined);
    const all = (references: unknown) => list(references).map(find).filter((object) => object !== undefined);
    const typeOf = (raw: Json) => text(raw.m_Type);
    const idOf = (raw: Json) => text(raw.m_ObjectId);

    const nodes = new Map<string, GraphNode>();
    for (const raw of all(root.m_Nodes)) nodes.set(idOf(raw), readNode(typeOf(raw), raw, idOf(raw), number(raw.m_SGVersion), all(raw.m_Slots).map((slot) => readSlot(typeOf(slot), slot))));
    const end = (value: unknown) => (isRecord(value) ? { node: text(isRecord(value.m_Node) ? value.m_Node.m_Id : ''), slot: number(value.m_SlotId) } : { node: '', slot: 0 });

    const blocks = (context: unknown) => (isRecord(context) ? list(context.m_Blocks) : []).map((block) => nodes.get(text(isRecord(block) ? block.m_Id : ''))).filter((node) => node !== undefined);
    const every = [...nodes.values()];
    const output = nodes.get(text(isRecord(root.m_OutputNode) ? root.m_OutputNode.m_Id : '')) ?? every.find(({ type }) => type === 'SubGraphOutput');
    const placed = [...blocks(root.m_VertexContext), ...blocks(root.m_FragmentContext)];
    const master = placed.length ? undefined : every.find(isMaster);
    const subgraph = output?.type === 'SubGraphOutput';
    return {
        format: 'current',
        nodes,
        edges: records(root.m_Edges).map((edge) => ({ from: end(edge.m_OutputSlot), to: end(edge.m_InputSlot) })),
        properties: all(root.m_Properties).map((raw) => readProperty(typeOf(raw), raw, idOf(raw))),
        keywords: all(root.m_Keywords).map((raw) => readChoice(typeOf(raw), raw, idOf(raw))),
        dropdowns: all(root.m_Dropdowns).map((raw) => readChoice(typeOf(raw), raw, idOf(raw))),
        outputs: subgraph ? [output] : master ? [master] : placed,
        subgraph,
        targets: all(root.m_ActiveTargets).map((raw) => ({
            type: shortType(typeOf(raw), /$/),
            raw,
            // The settings of a target are spread over other objects
            parts: [...all([raw.m_ActiveSubTarget]), ...all(raw.m_Datas)].map((part) => ({ type: shortType(typeOf(part), /$/), raw: part }))
        })),
        previewMesh: previewMesh(root)
    };
}

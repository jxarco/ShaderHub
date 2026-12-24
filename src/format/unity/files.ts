import { CODE, GRAPH, IMAGE, OTHER_IMAGE, PACKAGE, SUBGRAPH, type UnityFile } from './accepted';
import type { Library, TextureUse } from './compile';
import { GraphError, list, readGraph, text, type Graph, type GraphNode } from './graph';

/**
 * The files someone brings with a graph. Unity joins them with GUIDs that it keeps in a .meta file next to each one.
 * When those did not come, names and contents are enough to find most of them.
 */

export interface GraphFile {
    path: string;
    name: string;
    guid: string | null;
    graph: Graph;
}

interface CodeFile {
    path: string;
    guid: string | null;
    text: string;
}

export interface ImageFile {
    path: string;
    name: string;
    guid: string | null;
    data: Blob;
    /** How Unity imports it. Only known with its .meta. */
    settings: { colors: boolean; normal: boolean; wrap: TextureUse['wrap']; filter: TextureUse['filter'] } | null;
}

export interface UnityFiles {
    graphs: GraphFile[];
    subgraphs: GraphFile[];
    code: CodeFile[];
    images: ImageFile[];
    /** Files that look right but could not be read. */
    problems: { name: string; message: string }[];
}

export const noFiles = (): UnityFiles => ({ graphs: [], subgraphs: [], code: [], images: [], problems: [] });

const baseName = (path: string) => (path.split('/').pop() ?? path).replace(/\.\w+$/, '');
const plain = (name: string) => name.toLowerCase().replace(/[^a-z\d]/g, '');

function readMeta(meta: string): { guid: string | null; settings: ImageFile['settings'] } {
    const value = (name: string) => new RegExp(`^\\s*${name}:\\s*(-?\\d+)`, 'm').exec(meta)?.[1];
    const guid = /^guid:\s*(\w+)/m.exec(meta)?.[1] ?? null;
    if (!/^TextureImporter:/m.test(meta)) return { guid, settings: null };
    const normal = value('textureType') === '1';
    return {
        guid,
        settings: {
            normal,
            colors: !normal && value('sRGBTexture') !== '0' && value('linearTexture') !== '1',
            wrap: (value('wrapU') ?? value('wrapMode')) === '1' ? 'clamp' : 'repeat',
            filter: value('filterMode') === '0' ? 'nearest' : value('enableMipMap') === '0' ? 'linear' : 'mipmap'
        }
    };
}

/** Adds files to the ones there were. A file with the same path takes the place of the old one. */
export async function readFiles(files: UnityFile[], before: UnityFiles = noFiles()): Promise<UnityFiles> {
    const result: UnityFiles = { graphs: [...before.graphs], subgraphs: [...before.subgraphs], code: [...before.code], images: [...before.images], problems: [] };
    const all: UnityFile[] = [];
    for (const file of files) {
        if (!PACKAGE.test(file.path)) all.push(file);
        else {
            try {
                all.push(...(await readPackage(file.data)));
            } catch {
                result.problems.push({ name: file.path, message: 'This package is damaged' });
            }
        }
    }
    const metas = new Map<string, ReturnType<typeof readMeta>>();
    for (const { path, data } of all) if (/\.meta$/i.test(path)) metas.set(path.slice(0, -5), readMeta(await data.text()));

    const put = <T extends { path: string }>(items: T[], item: T) => {
        const at = items.findIndex(({ path }) => path === item.path);
        if (at < 0) items.push(item);
        else items[at] = item;
    };
    for (const { path, data } of all) {
        const { guid = null, settings = null } = metas.get(path) ?? {};
        const name = baseName(path);
        if (GRAPH.test(path) || SUBGRAPH.test(path)) {
            try {
                const graph = readGraph(await data.text());
                put(graph.subgraph ? result.subgraphs : result.graphs, { path, name, guid, graph });
            } catch (error) {
                result.problems.push({ name: path, message: error instanceof GraphError ? error.message : 'This graph could not be read.' });
            }
        } else if (CODE.test(path)) put(result.code, { path, guid, text: await data.text() });
        else if (IMAGE.test(path)) put(result.images, { path, name, guid, data, settings });
        else if (OTHER_IMAGE.test(path)) result.problems.push({ name: path, message: 'Browsers cannot open this kind of image. Save it as PNG and add it again.' });
    }
    // The .meta can also come later
    for (const [path, { guid, settings }] of metas) {
        for (const file of [...result.graphs, ...result.subgraphs, ...result.code, ...result.images]) if (file.path === path) file.guid = guid;
        const image = result.images.find((image) => image.path === path);
        if (image) image.settings = settings;
    }
    return result;
}

/** A .unitypackage: a compressed tar with one folder per file, named after its GUID. */
async function readPackage(data: Blob): Promise<UnityFile[]> {
    const bytes = new Uint8Array(await new Response(data.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    const decoder = new TextDecoder();
    const string = (from: number, length: number) => decoder.decode(bytes.subarray(from, from + length)).replace(/\0[^]*$/, '');
    const folders = new Map<string, { path?: string; asset?: Uint8Array<ArrayBuffer>; meta?: Uint8Array<ArrayBuffer> }>();
    for (let at = 0; at + 512 <= bytes.length; ) {
        const name = string(at, 100);
        const size = parseInt(string(at + 124, 12).trim() || '0', 8);
        if (!name || !Number.isFinite(size)) break;
        const content = bytes.slice(at + 512, at + 512 + size);
        const [guid, file] = name.replace(/^\.\//, '').split('/');
        const folder = folders.get(guid) ?? {};
        folders.set(guid, folder);
        if (file === 'pathname') folder.path = decoder.decode(content).split('\n')[0].trim();
        if (file === 'asset') folder.asset = content;
        if (file === 'asset.meta') folder.meta = content;
        at += 512 + Math.ceil(size / 512) * 512;
    }
    return [...folders.values()].flatMap(({ path, asset, meta }) => (path && asset ? [{ path, data: new Blob([asset]) }, ...(meta ? [{ path: `${path}.meta`, data: new Blob([meta]) }] : [])] : []));
}

const guidIn = (value: unknown) => /"guid"\s*:\s*"(\w+)"/.exec(text(value))?.[1] ?? null;

/** How to find what a graph asks for among the files. */
export function createLibrary(files: UnityFiles): Library {
    const functionIn = (name: string) => new RegExp(`\\bvoid\\s+${name}(_float|_half)?\\s*\\(`);
    return {
        subgraph: (node) => {
            const found = findSubgraph(node, files.subgraphs);
            return found && { key: found.path, name: found.name, graph: found.graph };
        },
        code: (node, name) => {
            const guid = text(node.raw.m_FunctionSource);
            const contains = files.code.filter((file) => functionIn(name).test(file.text));
            const found = files.code.find((file) => file.guid === guid || (guid.includes('/') && file.path.endsWith(guid))) ?? contains.find(({ guid }) => !guid) ?? contains[0];
            return found ? { key: found.path, text: found.text } : null;
        },
        include: (path) => files.code.find((file) => baseName(file.path) === baseName(path))?.text ?? null
    };
}

function findSubgraph(node: GraphNode, subgraphs: GraphFile[]): GraphFile | null {
    const guid = guidIn(node.raw.m_SerializedSubGraph);
    const known = subgraphs.find((file) => file.guid && file.guid === guid);
    if (known) return known;
    // The node remembers which properties it had
    const properties = list(node.raw.m_PropertyGuids).map(text);
    const inputs = node.slots.filter(({ output }) => !output).map(({ reference }) => reference);
    const outputs = node.slots.filter(({ output }) => output).map(({ name }) => name);
    const score = ({ name, graph }: GraphFile) => {
        const own = graph.properties.map((property) => property.guid);
        const shared = properties.filter((property) => own.includes(property)).length;
        const names = graph.properties.filter(({ reference }) => inputs.includes(reference)).length;
        const results = (graph.outputs[0]?.slots ?? []).filter((slot) => outputs.includes(slot.name)).length;
        const sameName = plain(name) === plain(node.name);
        // Outputs are often just "Out", so they only help to decide
        return sameName || shared > 0 || (inputs.length > 0 && names === inputs.length) ? shared * 4 + names * 2 + results + (sameName ? 20 : 0) : 0;
    };
    const [best] = subgraphs.filter((file) => !file.guid || !guid).map((file) => ({ file, points: score(file) })).sort((a, b) => b.points - a.points);
    return best && best.points > 0 ? best.file : null;
}

/** The image of each texture. Every image goes to the texture whose name is closest. */
export function matchImages(textures: TextureUse[], images: ImageFile[]): Map<TextureUse, ImageFile> {
    const matches = new Map<TextureUse, ImageFile>();
    for (const texture of textures) {
        const found = texture.guid && images.find(({ guid }) => guid === texture.guid);
        if (found) matches.set(texture, found);
    }
    const left = () => images.filter((image) => ![...matches.values()].includes(image));
    const waiting = () => textures.filter((texture) => !matches.has(texture));
    for (const texture of waiting()) {
        const label = plain(texture.label);
        const word = /normal|bump/.test(label) ? /normal|bump|_n$/i : /noise/.test(label) ? /noise/i : /mask/.test(label) ? /mask/i : /emiss/.test(label) ? /emiss/i : /(main|base|albedo|color|diffuse)/.test(label) ? /(main|base|albedo|color|diffuse|_d$|_a$)/i : null;
        const found = left().find(({ name }) => plain(name) === label) ?? left().find(({ name }) => label.length > 2 && (plain(name).includes(label) || label.includes(plain(name)))) ?? (word && left().find(({ name }) => word.test(name)));
        if (found) matches.set(texture, found);
    }
    const [texture, ...more] = waiting();
    if (texture && !more.length && left().length === 1) matches.set(texture, left()[0]);
    return matches;
}

/** The graph to open among several: the only one that others do not need. */
export const mainGraphs = ({ graphs, subgraphs }: UnityFiles): GraphFile[] => (graphs.length ? graphs : subgraphs.filter(({ graph }) => ![...subgraphs].some((other) => other.graph !== graph && [...other.graph.nodes.values()].some((node) => node.type === 'SubGraph' && findSubgraph(node, subgraphs)?.graph === graph))));

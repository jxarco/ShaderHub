import { builtinAsset, createId, emptyChannels, MAX_CHANNELS, MAX_UNIFORMS, type BuiltinImage, type Channel, type Language, type ModelName, type Pass, type Project } from '../project';
import { compileGraph, compilePass, type Compiled, type Library, type TextureUse } from './compile';
import type { Graph } from './graph';
import { mix, SCENE } from './library';

/**
 * What to show instead of an image that did not come with the graph. Unity shows white, which hides what the graph
 * does, so its name helps to choose something better.
 */
export function standIn({ label, fallback, normal }: TextureUse): BuiltinImage {
    if (normal || fallback === 'normal') return 'normal';
    if (fallback !== 'white') return fallback;
    if (/normal|bump/i.test(label)) return 'normal';
    if (/noise|dissolve|cloud|distort|perlin|voronoi|height|displace|flow|smoke|fire|caustic|foam|ripple|wave/i.test(label)) return 'noise';
    if (/emiss|glow/i.test(label)) return 'black';
    if (/ramp|gradient|falloff|lut\b/i.test(label)) return 'ramp';
    if (/mask|metal|smooth|rough|occlusion|\bao\b|specular|gloss|detail|orm|maos/i.test(label)) return 'white';
    return 'grid';
}

/** Images with numbers and not colors. Unity can tell from their settings, and here only the name is left. */
const isData = ({ label, normal, fallback }: TextureUse) => normal || fallback === 'normal' || /normal|bump|noise|mask|metal|smooth|rough|occlusion|\bao\b|height|displace|flow|orm|maos/i.test(label);

const PREVIEW_MODELS: Record<string, ModelName> = { 10202: 'cube', 10209: 'plane', 10210: 'plane' };

export interface Picture {
    asset: string;
    /** Whether its numbers are colors, or data to read as it is. */
    colors: boolean;
    filter?: TextureUse['filter'];
    wrap?: TextureUse['wrap'];
}

export interface ImportOptions {
    graph: Graph;
    name: string;
    language: Language;
    library: Library;
    /** The image of a texture, or null when it is missing. */
    picture: (texture: TextureUse) => Picture | null;
}

export interface Imported extends Pick<Compiled, 'notices' | 'textures'> {
    project: Project;
}

export function importGraph({ graph, name, language, library, picture }: ImportOptions): Imported {
    const compiled = compileGraph(graph, name, language, library);
    const { surface, textures, scene, mixed, uniforms } = compiled;
    const channels = textures.map((texture): Channel => {
        const found = picture(texture);
        const colors = found ? found.colors && !texture.normal : !isData(texture);
        return { kind: 'texture', asset: found?.asset ?? builtinAsset(standIn(texture)), filter: found?.filter ?? texture.filter, wrap: found?.wrap ?? texture.wrap, ...(colors && { linear: true }) };
    });

    const common = [...compiled.common];
    // Every pass has the code of Common, so a helper that several of them use is there only once
    const share = ({ common: helpers, code }: Pick<Compiled, 'common' | 'code'>) => {
        common.push(...helpers.filter((helper) => !common.includes(helper)));
        return code;
    };
    const create = (type: Pass['type'], title: string, code: string, reads: Channel[] = []): Pass => {
        const all = emptyChannels();
        reads.slice(0, MAX_CHANNELS).forEach((channel, i) => (all[i] = channel));
        return { id: createId(), type, name: title, code, channels: all };
    };
    const from = (pass: Pass): Channel => ({ kind: 'pass', passId: pass.id });

    const passes: Pass[] = [];
    const background = scene ? create('buffer', 'Scene', share(compilePass(SCENE, language))) : null;
    if (background) passes.push(background);
    const main = create(surface.kind === 'fullscreen' ? 'image' : 'mesh', surface.kind === 'fullscreen' ? 'Image' : 'Mesh', compiled.code, [...channels, ...(background ? [from(background)] : [])]);
    if (main.type === 'mesh') main.model = PREVIEW_MODELS[graph.previewMesh ?? ''] ?? (surface.flat ? 'plane' : 'sphere');
    if (uniforms.length) main.uniforms = uniforms.slice(0, MAX_UNIFORMS);
    passes.push(main);
    if (mixed) passes.push(create('image', 'Image', share(compilePass(mix(scene, surface.blending), language, ['modelImage', ...(scene ? ['sceneImage'] : [])])), [from(main), ...(background ? [from(background)] : [])]));
    if (common.length) passes.unshift(create('common', 'Common', `// Helpers of the graph\n${common.join('\n\n')}\n`));

    return {
        project: { version: 2, id: createId(), name: name.slice(0, 64), language, passes, updatedAt: Date.now() },
        textures,
notices: [...compiled.notices, ...(uniforms.length > MAX_UNIFORMS ? [{ kind: 'note', name: `Only the first ${MAX_UNIFORMS} properties can be changed` } as const] : [])]
    };
}

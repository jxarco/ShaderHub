import type { BuiltinImage, ModelName } from '@/format/project';
import hologram from './hologram.webp';
import retroCrt from './retro-crt.webp';
import ripple from './ripple.webp';
import water from './water.webp';

export interface Example {
    name: string;
    author: string;
    /** The one its license asks to keep with the code. All of them have the MIT license. */
    copyright: string;
    /** Where it was published. */
    repository: string;
    picture: string;
    load: () => Promise<{ default: string }>;
    /** What a material says in Unity: the values of the graph alone are not always the best ones. */
    look: {
        model?: ModelName;
        /** For its textures, which are not in the graph. */
        image?: BuiltinImage;
        uniforms?: Record<string, number[]>;
    };
}

/** Each graph is only downloaded when somebody wants to see it. */
export const EXAMPLES: Example[] = [
    {
        name: 'Hologram',
        author: 'Andy Duboc',
        copyright: 'Copyright (c) 2018 Andy Duboc',
        repository: 'andydbc/unity-shadergraph-sandbox',
        picture: hologram,
        load: () => import('./hologram.shadergraph?raw'),
        look: { model: 'torus', uniforms: { mainColor: [0, 0.75, 0.85] } }
    },
    {
        name: 'Water',
        author: 'Marco Zakaria',
        copyright: 'Copyright (c) 2019 Marco Zakaria',
        repository: 'marcozakaria/URP-LWRP-Shaders',
        picture: water,
        load: () => import('./water.shadergraph?raw'),
        look: { model: 'sphere', image: 'white', uniforms: { tilingDisplacment: [0.15], displacmentGradientNoiseScale: [8], slimnes: [2.5] } }
    },
    {
        name: 'Retro CRT',
        author: 'Cyanilux',
        copyright: 'Copyright (c) 2020 Cyanilux',
        repository: 'Cyanilux/URP_RetroCRTShader',
        picture: retroCrt,
        load: () => import('./retro-crt.shadergraph?raw'),
        look: { uniforms: { imageBrightness: [1.3], rgbStripes: [1], scrollingStatic: [1], staticValue: [1], staticStrength: [0.08], imageDistortion: [1], distortionStrength: [0.2] } }
    },
    {
        name: 'Ripple',
        author: 'Sivabalan M',
        copyright: 'Copyright (c) 2023 Sivabalan M',
        repository: 'knowercoder/UsefulShaders',
        picture: ripple,
        load: () => import('./ripple.shadergraph?raw'),
        look: { model: 'cube', image: 'grid' }
    }
];

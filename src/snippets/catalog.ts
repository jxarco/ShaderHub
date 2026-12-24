import type { Language } from '@/format/project';
import { readDefinitions, type Library } from './definitions';

/** Every function that comes with ShaderHub, from the files in code/. */

const FILES = import.meta.glob<string>('./code/*.{wgsl,glsl}', { eager: true, query: '?raw', import: 'default' });

const read = (language: Language): Library =>
    new Map(
        Object.entries(FILES)
            .filter(([path]) => path.endsWith(`.${language}`))
            .flatMap(([, code]) => readDefinitions(code, language))
            .map((definition) => [definition.name, definition])
    );

const catalogs: Partial<Record<Language, Library>> = {};

export const catalog = (language: Language): Library => (catalogs[language] ??= read(language));

/** Names worth suggesting although they have no card. */
export const CONSTANTS = ['PI', 'TAU', 'HALF_PI', 'PHI', 'GOLDEN_ANGLE', 'E', 'SQRT2', 'SQRT3'];

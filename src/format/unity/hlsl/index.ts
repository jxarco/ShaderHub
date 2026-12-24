import type { Language } from '@/format/project';
import { parse } from './syntax';
import { define, preprocess, type Macros } from './tokens';
import { Translator, type Section } from './translate';

export { HlslError } from './tokens';
export type { External, Stage } from './translate';

interface SourceOptions {
    section: Section;
    /** A name to tell it from the others when something fails. */
    source?: string;
    include?: (path: string) => string | null;
    /** Only while reading this one. */
    macros?: string[];
}

/** Several pieces of HLSL that see each other, in the order they are added. */
export class HlslProgram {
    readonly translator: Translator;
    private readonly macros: Macros = new Map();

    constructor(language: Language) {
        this.translator = new Translator(language);
    }

    define(...definitions: string[]) {
        definitions.forEach((definition) => define(this.macros, definition));
    }

    /** Gives the functions that could not be read. */
    add(text: string, { section, source, include, macros = [] }: SourceOptions) {
        const own = macros.map((definition) => /^\w+/.exec(definition)![0]);
        this.define(...macros);
        const { declarations, broken } = parse(preprocess(text, { macros: this.macros, include }), this.translator.structs);
        own.forEach((name) => this.macros.delete(name));
        this.translator.add(declarations, section, source);
        return broken;
    }
}

import type { Language, Project } from '@/format/project';
import { Engine, type Size } from './engine';
import type { TextureUrl } from './textures';
import { maskComments, type Range, type ValueType } from './inspect';

/** Follows one pixel through its code: what every line gives there. */

export interface Statement extends Range {
    /** 1-based. */
    line: number;
}

const DECLARATION = /^(\s*(?:let|var|const|float|int|bool|[iub]?vec[234])\s+)(\w+)\s*(?::[^=;]+)?=(?!=)/;
const ASSIGNMENT = /^(\s*)(\w+)(?:\.\w+)?\s*[-+*/]?=(?!=)/;
const RETURN = /^(\s*return\s+)(.+);\s*$/;

/** What each line sets, or returns. Only lines with one statement, which is how lessons are written. */
export function statementsIn(code: string): Statement[] {
    let at = 0;
    return maskComments(code).split('\n').flatMap((text, i) => {
        const start = at;
        at += text.length + 1;
        const match = DECLARATION.exec(text) ?? RETURN.exec(text) ?? ASSIGNMENT.exec(text);
        if (!match) return [];
        const from = start + match[1].length;
        return [{ line: i + 1, from, to: from + match[2].length }];
    });
}

export interface Traced {
    line: number;
    /** The name of the variable, or the expression that the line returns. */
    expression: string;
    type: ValueType;
    values: number[];
}

/** Has an engine of its own, so nobody sees it going from one value to the next. */
export class Tracer {
    static async create(language: Language, size: Size, textureUrl?: TextureUrl): Promise<Tracer> {
        return new Tracer(await Engine.create(document.createElement('canvas'), language, {}, { size, samples: 0, textureUrl }));
    }

    private constructor(private readonly engine: Engine) {}

    /**
     * What `source` has in each statement, at a pixel that goes from 0 to 1 from the top left.
     * Null when the code does not compile, or when something newer asked to stop.
     */
    async trace(project: Project, passId: string, statements: Statement[], source: Engine, pixel: { x: number; y: number }, signal: AbortSignal): Promise<Traced[] | null> {
        const { engine } = this;
        const { width, height } = engine.size;
        const errors = await engine.setProject(project);
        if (signal.aborted || errors.length) return null;
        engine.follow(source);
        const traced: Traced[] = [];
        for (const { line, from, to } of statements) {
            const outcome = await engine.inspect(project, { passId, from, to });
            if (signal.aborted) return null;
            if (outcome?.status !== 'shown') continue;
            engine.drawAt(source.moment, 1 / 60, 0);
            const values = await engine.valueAt({ x: Math.floor(pixel.x * width), y: Math.floor(pixel.y * height) });
            if (signal.aborted) return null;
            // Nothing runs outside of the model
            if (values) traced.push({ line, expression: outcome.expression, type: outcome.type, values: values.slice(0, outcome.type.components) });
        }
        return traced;
    }

    dispose() {
        this.engine.dispose();
    }
}

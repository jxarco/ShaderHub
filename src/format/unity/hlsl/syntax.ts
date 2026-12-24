import { HlslError, type Token } from './tokens';

/** Reads the part of HLSL that shader functions use. Effects, classes and templates are out. */

export type AssignOperator = '=' | '+=' | '-=' | '*=' | '/=' | '%=' | '&=' | '|=' | '^=' | '<<=' | '>>=';

export type Expr = { line: number } & (
    | { kind: 'number'; text: string }
    | { kind: 'bool'; value: boolean }
    | { kind: 'name'; name: string }
    | { kind: 'unary'; operator: '-' | '!' | '~'; value: Expr }
    /** ++ and --. Before or after, it only matters when someone reads the result. */
    | { kind: 'step'; operator: '++' | '--'; target: Expr; after: boolean }
    | { kind: 'binary'; operator: string; left: Expr; right: Expr }
    | { kind: 'assign'; operator: AssignOperator; target: Expr; value: Expr }
    | { kind: 'choose'; test: Expr; yes: Expr; no: Expr }
    /** A function, or a constructor when the name is a type. */
    | { kind: 'call'; name: string; args: Expr[] }
    | { kind: 'method'; object: Expr; name: string; args: Expr[] }
    | { kind: 'member'; object: Expr; name: string }
    | { kind: 'index'; object: Expr; index: Expr }
    | { kind: 'cast'; type: string; value: Expr }
    | { kind: 'list'; items: Expr[] }
);

export interface Variable {
    name: string;
    /** Sizes of an array, outermost first. A null size comes from its value. */
    sizes: (Expr | null)[];
    value?: Expr;
}

export type Statement = { line: number; comments?: string[] } & (
    | { kind: 'declare'; type: string; constant: boolean; variables: Variable[] }
    | { kind: 'expression'; value: Expr }
    | { kind: 'if'; test: Expr; yes: Statement[]; no: Statement[] | null }
    | { kind: 'for'; start: Statement[]; test: Expr | null; steps: Expr[]; body: Statement[] }
    | { kind: 'while'; test: Expr; body: Statement[]; after: boolean }
    | { kind: 'switch'; value: Expr; cases: { labels: (Expr | null)[]; body: Statement[] }[] }
    | { kind: 'return'; value: Expr | null }
    | { kind: 'break' | 'continue' | 'discard' }
    | { kind: 'block'; body: Statement[] }
);

export interface Parameter {
    name: string;
    type: string;
    sizes: (Expr | null)[];
    mode: 'in' | 'out' | 'inout';
    value?: Expr;
}

export interface FunctionDeclaration {
    kind: 'function';
    name: string;
    returns: string;
    parameters: Parameter[];
    body: Statement[];
    comments?: string[];
    line: number;
}

export interface StructDeclaration {
    kind: 'struct';
    name: string;
    fields: { name: string; type: string; sizes: (Expr | null)[] }[];
    comments?: string[];
}

export interface GlobalDeclaration extends Variable {
    kind: 'global';
    type: string;
    /** Has a value that never changes. Without it, it is a value that the engine sets: a uniform. */
    constant: boolean;
    /** Belongs to the shader and can change while it runs. */
    own: boolean;
    comments?: string[];
}

export type Declaration = FunctionDeclaration | StructDeclaration | GlobalDeclaration;

const NUMERIC = /^(float|half|real|fixed|double|min16float|min10float|int|uint|min16int|min16uint|min12int|bool|dword)([1-4])?(x([1-4]))?$/;
const OBJECTS = /^(void|vector|matrix|string|texture2D|(RW)?(Texture(1D|2D|3D|Cube|2DArray|CubeArray|2DMS)|(Structured|ByteAddress)?Buffer)(_float|_half)?|sampler(1D|2D|3D|CUBE)?|SamplerState|SamplerComparisonState|sampler_state|UnityTexture2D|UnityTexture2DArray|UnityTexture3D|UnityTextureCube|UnitySamplerState)$/;
const QUALIFIERS = new Set(['const', 'static', 'inline', 'uniform', 'extern', 'precise', 'nointerpolation', 'linear', 'centroid', 'noperspective', 'row_major', 'column_major', 'groupshared', 'volatile', 'shared', 'globallycoherent', 'snorm', 'unorm', 'export']);

export const isBuiltinType = (name: string) => NUMERIC.test(name) || OBJECTS.test(name);

const LEVELS = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '>', '<=', '>='], ['<<', '>>'], ['+', '-'], ['*', '/', '%']];
const ASSIGNMENTS = new Set(['=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>=']);

export interface ParseResult {
    declarations: Declaration[];
    /** Functions that could not be read. The rest of the file is still good. */
    broken: Map<string, HlslError>;
}

/** `types` has the names of the structs of other files, and gets the ones of this file. */
export function parse(tokens: Token[], types: Set<string>): ParseResult {
    let at = 0;
    const end: Token = { kind: 'end', text: '', line: tokens.at(-1)?.line ?? 1 };
    const peek = (ahead = 0) => tokens[at + ahead] ?? end;
    const next = () => tokens[at++] ?? end;
    const is = (text: string) => peek().text === text && peek().kind !== 'end';
    const accept = (text: string) => is(text) && Boolean(next());
    const fail = (message: string): never => {
        throw new HlslError(message, peek().line);
    };
    const expect = (text: string) => {
        if (!accept(text)) fail(peek().kind === 'end' ? `Missing ${text} at the end` : `Expected ${text} and found ${peek().text}`);
    };
    const name = () => (peek().kind === 'name' ? next().text : fail(`Expected a name and found ${peek().text || 'the end'}`));
    const isType = (token: Token) => token.kind === 'name' && (isBuiltinType(token.text) || types.has(token.text));

    function type(): string {
        accept('struct');
        const text = name();
        if (!isBuiltinType(text) && !types.has(text)) {
            at--;
            fail(`${text} is not a known type`);
        }
        if (!is('<')) return text;
        // vector<float, 3>, matrix<float, 4, 4> and Texture2D<float4>
        next();
        const parts: string[] = [];
        while (!is('>')) {
            if (peek().kind === 'end') fail('Missing >');
            if (!is(',')) parts.push(peek().text);
            next();
        }
        next();
        if (text === 'vector') return `${parts[0]}${parts[1] ?? 4}`;
        return text === 'matrix' ? `${parts[0]}${parts[1] ?? 4}x${parts[2] ?? 4}` : text;
    }

    function qualifiers(): Set<string> {
        const found = new Set<string>();
        while (QUALIFIERS.has(peek().text) || is('in') || is('out') || is('inout')) found.add(next().text);
        return found;
    }

    function sizes(): (Expr | null)[] {
        const found: (Expr | null)[] = [];
        while (accept('[')) {
            found.push(is(']') ? null : expression());
            expect(']');
        }
        return found;
    }

    /** ": SV_Target", ": register(t0)" and the like. */
    function semantic() {
        while (accept(':')) {
            next();
            if (accept('(')) while (!accept(')')) if (next().kind === 'end') fail('Missing )');
        }
    }

    function variables(first: string): Variable[] {
        const found: Variable[] = [];
        let variable = first;
        for (;;) {
            const dimensions = sizes();
            semantic();
            found.push({ name: variable, sizes: dimensions, ...(accept('=') && { value: is('{') ? list() : assignment() }) });
            if (!accept(',')) return found;
            variable = name();
        }
    }

    function list(): Expr {
        const { line } = peek();
        expect('{');
        const items: Expr[] = [];
        while (!accept('}')) {
            items.push(is('{') ? list() : assignment());
            if (!is('}')) expect(',');
        }
        return { kind: 'list', items, line };
    }

    function expression(): Expr {
        const value = assignment();
        if (is(',')) fail('Several expressions in one are not supported');
        return value;
    }

    function assignment(): Expr {
        const { line } = peek();
        const target = ternary();
        if (!ASSIGNMENTS.has(peek().text)) return target;
        const operator = next().text as AssignOperator;
        return { kind: 'assign', operator, target, value: is('{') ? list() : assignment(), line };
    }

    function ternary(): Expr {
        const { line } = peek();
        const test = binary(0);
        if (!accept('?')) return test;
        const yes = assignment();
        expect(':');
        return { kind: 'choose', test, yes, no: assignment(), line };
    }

    function binary(level: number): Expr {
        if (level === LEVELS.length) return unary();
        let left = binary(level + 1);
        while (LEVELS[level].includes(peek().text)) {
            const { text: operator, line } = next();
            left = { kind: 'binary', operator, left, right: binary(level + 1), line };
        }
        return left;
    }

    function unary(): Expr {
        const { line, text } = peek();
        if (text === '+') {
            next();
            return unary();
        }
        if (text === '-' || text === '!' || text === '~') {
            next();
            return { kind: 'unary', operator: text, value: unary(), line };
        }
        if (text === '++' || text === '--') {
            next();
            return { kind: 'step', operator: text, target: unary(), after: false, line };
        }
        if (text === '(' && isType(peek(1)) && peek(2).text === ')') {
            next();
            const target = next().text;
            next();
            return { kind: 'cast', type: target, value: unary(), line };
        }
        return postfix();
    }

    function args(): Expr[] {
        expect('(');
        const found: Expr[] = [];
        while (!accept(')')) {
            found.push(assignment());
            if (!is(')')) expect(',');
        }
        return found;
    }

    function postfix(): Expr {
        let value = primary();
        for (;;) {
            const { line } = peek();
            if (accept('.')) {
                const member = name();
                value = is('(') ? { kind: 'method', object: value, name: member, args: args(), line } : { kind: 'member', object: value, name: member, line };
            } else if (accept('[')) {
                value = { kind: 'index', object: value, index: expression(), line };
                expect(']');
            } else if (is('++') || is('--')) {
                value = { kind: 'step', operator: next().text as '++' | '--', target: value, after: true, line };
            } else {
                return value;
            }
        }
    }

    function primary(): Expr {
        const token = next();
        const { line, text } = token;
        if (token.kind === 'number') return { kind: 'number', text, line };
        if (text === '(') {
            const value = expression();
            expect(')');
            return value;
        }
        if (text === 'true' || text === 'false') return { kind: 'bool', value: text === 'true', line };
        if (token.kind === 'name') {
            if (is('<') && (text === 'vector' || text === 'matrix')) {
                at--;
                return { kind: 'call', name: type(), args: args(), line };
            }
            return is('(') ? { kind: 'call', name: text, args: args(), line } : { kind: 'name', name: text, line };
        }
        at--;
        return fail(token.kind === 'end' ? 'The code ends too soon' : `Unexpected ${text}`);
    }

    /** One statement, or the ones between braces. */
    function body(): Statement[] {
        if (!is('{')) return statement();
        next();
        const found: Statement[] = [];
        while (!accept('}')) {
            if (peek().kind === 'end') fail('Missing } at the end');
            found.push(...statement());
        }
        return found;
    }

    function declaration(): Statement[] | null {
        const start = at;
        const { line } = peek();
        const found = qualifiers();
        if (!isType(peek()) || (peek(1).kind !== 'name' && peek(1).text !== '<')) {
            at = start;
            return null;
        }
        const declared = type();
        return [{ kind: 'declare', type: declared, constant: found.has('const'), variables: variables(name()), line }];
    }

    function statement(): Statement[] {
        while (is('[')) {
            // [unroll], [branch], [loop]...
            while (!accept(']')) if (next().kind === 'end') fail('Missing ]');
        }
        const { line, comments, text } = peek();
        const base = { line, ...(comments && { comments }) };
        switch (text) {
            case ';':
                next();
                return [];
            case '{':
                return [{ ...base, kind: 'block', body: body() }];
            case 'if': {
                next();
                expect('(');
                const test = expression();
                expect(')');
                const yes = body();
                return [{ ...base, kind: 'if', test, yes, no: accept('else') ? body() : null }];
            }
            case 'for': {
                next();
                expect('(');
                let start: Statement[] = [];
                if (!accept(';')) {
                    start = declaration() ?? expressions();
                    expect(';');
                }
                const test = is(';') ? null : expression();
                expect(';');
                const steps = is(')') ? [] : expressions().map((step) => (step as Extract<Statement, { kind: 'expression' }>).value);
                expect(')');
                return [{ ...base, kind: 'for', start, test, steps, body: body() }];
            }
            case 'while': {
                next();
                expect('(');
                const test = expression();
                expect(')');
                return [{ ...base, kind: 'while', test, body: body(), after: false }];
            }
            case 'do': {
                next();
                const inside = body();
                expect('while');
                expect('(');
                const test = expression();
                expect(')');
                expect(';');
                return [{ ...base, kind: 'while', test, body: inside, after: true }];
            }
            case 'switch': {
                next();
                expect('(');
                const value = expression();
                expect(')');
                expect('{');
                const cases: { labels: (Expr | null)[]; body: Statement[] }[] = [];
                while (!accept('}')) {
                    const labels: (Expr | null)[] = [];
                    while (is('case') || is('default')) {
                        labels.push(next().text === 'case' ? ternary() : null);
                        expect(':');
                    }
                    if (!labels.length) fail(`Unexpected ${peek().text} in a switch`);
                    const inside: Statement[] = [];
                    while (!is('case') && !is('default') && !is('}')) inside.push(...statement());
                    cases.push({ labels, body: inside });
                }
                return [{ ...base, kind: 'switch', value, cases }];
            }
            case 'return': {
                next();
                const value = is(';') ? null : expression();
                expect(';');
                return [{ ...base, kind: 'return', value }];
            }
            case 'break':
            case 'continue':
            case 'discard':
                next();
                expect(';');
                return [{ ...base, kind: text }];
        }
        const found = declaration() ?? expressions();
        expect(';');
        return found.map((item, i) => (i ? item : { ...item, ...base }));
    }

    /** "a = 1, b = 2" */
    function expressions(): Statement[] {
        const found: Statement[] = [];
        do found.push({ kind: 'expression', line: peek().line, value: assignment() });
        while (accept(','));
        return found;
    }

    function structure(comments: string[] | undefined): Declaration[] {
        expect('struct');
        const struct: StructDeclaration = { kind: 'struct', name: name(), fields: [], ...(comments && { comments }) };
        types.add(struct.name);
        expect('{');
        while (!accept('}')) {
            qualifiers();
            const field = type();
            struct.fields.push(...variables(name()).map((variable) => ({ name: variable.name, type: field, sizes: variable.sizes })));
            if (is('(')) fail('Structs with functions are not supported');
            expect(';');
        }
        const instances: Declaration[] = is(';') ? [] : variables(name()).map((variable) => ({ ...variable, kind: 'global', type: struct.name, constant: false, own: true }));
        expect(';');
        return [struct, ...instances];
    }

    function topLevel(): Declaration[] {
        while (is('[')) while (!accept(']')) if (next().kind === 'end') fail('Missing ]');
        const { comments, line } = peek();
        if (accept(';')) return [];
        if (is('struct') && peek(2).text === '{') return structure(comments);
        if (accept('typedef')) {
            fail('typedef is not supported');
        }
        if (is('cbuffer') || is('CBUFFER_START')) {
            while (!is('{')) if (next().kind === 'end') fail('Missing {');
            next();
            const found: Declaration[] = [];
            while (!accept('}')) found.push(...topLevel());
            accept(';');
            return found;
        }
        const found = qualifiers();
        const declared = type();
        const first = name();
        if (is('(')) {
            next();
            const parameters: Parameter[] = [];
            while (!accept(')')) {
                if (accept('void')) continue;
                const modes = qualifiers();
                const kind = type();
                const parameter: Parameter = { type: kind, name: peek().kind === 'name' ? name() : `unused${parameters.length}`, sizes: sizes(), mode: modes.has('inout') || (modes.has('in') && modes.has('out')) ? 'inout' : modes.has('out') ? 'out' : 'in' };
                semantic();
                if (accept('=')) parameter.value = assignment();
                parameters.push(parameter);
                if (!is(')')) expect(',');
            }
            semantic();
            if (accept(';')) return [];
            if (!is('{')) fail(`Expected { and found ${peek().text}`);
            return [{ kind: 'function', name: first, returns: declared, parameters, body: body(), line, ...(comments && { comments }) }];
        }
        const constant = found.has('const');
        const globals = variables(first).map((variable): Declaration => ({ ...variable, kind: 'global', type: declared, constant: constant && Boolean(variable.value), own: found.has('static') || Boolean(variable.value), ...(comments && { comments }) }));
        expect(';');
        return globals;
    }

    const declarations: Declaration[] = [];
    const broken = new Map<string, HlslError>();
    while (peek().kind !== 'end') {
        const start = at;
        try {
            declarations.push(...topLevel());
        } catch (error) {
            if (!(error instanceof HlslError)) throw error;
            // Skip what could not be read: up to a loose ; or the end of its braces
            at = start;
            let depth = 0;
            let called = '';
            while (peek().kind !== 'end') {
                const token = next();
                if (!depth && !called && token.kind === 'name' && is('(')) called = token.text;
                if (token.text === '{') depth++;
                if ((token.text === '}' && --depth <= 0) || (token.text === ';' && !depth)) break;
            }
            accept(';');
            broken.set(called || `line ${error.line}`, error);
        }
    }
    return { declarations, broken };
}

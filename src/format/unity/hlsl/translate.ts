import type { Language } from '@/format/project';
import { DERIVATIVES, ELEMENTWISE, REWRITTEN, type Elementwise } from './intrinsics';
import { isBuiltinType, parse, type AssignOperator, type Declaration, type Expr, type FunctionDeclaration, type GlobalDeclaration, type Parameter, type Statement, type StructDeclaration } from './syntax';
import { HlslError, tokenize } from './tokens';
import { FLOAT, printNumber, printType, readType, RESERVED, sameType, vector, VOID, type Scalar, type Type } from './types';
import { countName, mapReturns, rootName, walk } from './walk';

/**
 * Turns HLSL into GLSL or WGSL. It follows the types of everything, because HLSL converts between them on its own
 * and the other two languages do not. Only what the entry functions reach is written.
 */

export type Stage = 'vertex' | 'fragment';

/** Where a declaration goes: the helpers of ShaderHub apart from the code of the graph. */
export type Section = 'library' | 'graph';

/** Something that exists outside of the HLSL: a uniform, or a channel. */
export interface External {
    text: string;
    type: Type;
    /** The sampler that goes with a texture. Only WGSL uses it. */
    sampler?: string;
}

interface Value {
    text: string;
    type: Type;
    /** How tightly it holds together, to know when it needs parentheses. */
    level: number;
    /** A plain number, which still can become any type. */
    literal?: boolean;
    /** Its numbers, when they are known now. */
    constant?: number[];
    sampler?: string;
}

interface Local extends External {
    /** In WGSL, a parameter that gives a value back is a pointer. */
    pointer?: boolean;
    constant?: number[];
    /** When it stands for a whole expression. */
    level?: number;
}

interface Overload {
    declaration: FunctionDeclaration;
    section: Section;
    /** The file it comes from. */
    source?: string;
    name: string;
    returns: Type;
    parameters: { declaration: Parameter; type: Type }[];
    /** The only parameter that gives a value back, in a function that returns nothing. It is returned instead. */
    result: Parameter | null;
    written: Partial<Record<Stage, Written>>;
}

interface Written {
    name: string;
    /** Its result depends on the pixels around, which vertices do not have. */
    fragmentOnly: boolean;
}

const ATOM = 20;
const UNARY = 18;
const LEVELS: Record<string, number> = { '*': 17, '/': 17, '%': 17, '+': 16, '-': 16, '<<': 15, '>>': 15, '<': 14, '>': 14, '<=': 14, '>=': 14, '==': 13, '!=': 13, '&': 12, '^': 11, '|': 10, '&&': 9, '||': 8 };
const RANK: Record<Scalar, number> = { bool: 0, int: 1, uint: 2, float: 3 };
const SWIZZLE = /^([xyzw]{1,4}|[rgba]{1,4})$/;
const AXES = 'xyzwrgba';
const MATRIX_MEMBER = /^(_m[0-3][0-3]|_[1-4][1-4])+$/;
/** The biggest number that fits in 32 bits, for what in HLSL would be infinite. */
const HUGE = 3.4e38;

const isVector = (type: Type) => type.kind === 'vector';
const sizeOf = (type: Type) => (type.kind === 'vector' ? type.size : 0);
const scalarOf = (type: Type): Scalar => (type.kind === 'vector' ? type.scalar : 'float');
const axis = (letter: string) => AXES.indexOf(letter) % 4;
const fieldName = (name: string) => (RESERVED.has(name) ? `${name}Value` : name);
const wrap = ({ text, level }: Value, least: number) => (level < least ? `(${text})` : text);

/** "Unity_GradientNoise_float" is "unityGradientNoise". */
function prettyName(name: string): string {
    const words = name.replace(/_(float|half)$/, '').replace(/^(Unity_|Graph)(?=[A-Z])/, '').split('_').filter(Boolean);
    const joined = words.map((word, i) => (i ? word[0].toUpperCase() + word.slice(1) : word)).join('') || 'graphFunction';
    const start = /^[A-Z]+(?![a-z])/.exec(joined)?.[0] ?? joined[0];
    return /^\d/.test(joined) ? `f${joined}` : start.toLowerCase() + joined.slice(start.length);
}

export class Translator {
    /** What is written so far. Each piece only uses the ones before it. */
    readonly output: Record<Section, string[]> = { library: [], graph: [] };
    readonly structs = new Set<string>();
    private readonly functions = new Map<string, Overload[]>();
    private readonly structures = new Map<string, { declaration: StructDeclaration; section: Section; written?: boolean; external?: boolean }>();
    private readonly globals = new Map<string, { declaration: GlobalDeclaration; section: Section; value?: Value }>();
    private readonly externals = new Map<string, External>();
    private readonly names = new Set<string>();
    private readonly glsl: boolean;

    private stage: Stage = 'fragment';
    private section: Section = 'graph';
    private lines: string[] = [];
    private indent = 0;
    private scopes: Map<string, Local>[] = [];
    /** Names that change after they are declared in the function being written. */
    private changing = new Set<string>();
    private returns: Type = VOID;
    private fragmentOnly = false;
    /** Lines that go before and after the current statement. */
    private before: string[] = [];
    private after: string[] = [];
    private readonly writing: string[] = [];

    constructor(private readonly language: Language) {
        this.glsl = language === 'glsl';
    }

    add(declarations: Declaration[], section: Section, source?: string) {
        for (const declaration of declarations) {
            if (declaration.kind === 'struct') {
                this.structs.add(declaration.name);
                if (!this.structures.has(declaration.name)) this.structures.set(declaration.name, { declaration, section });
            } else if (declaration.kind === 'global') {
                if (!this.globals.has(declaration.name)) this.globals.set(declaration.name, { declaration, section });
            } else {
                this.addFunction(declaration, section, source);
            }
        }
    }

    private addFunction(declaration: FunctionDeclaration, section: Section, source?: string) {
        const overloads = this.functions.get(declaration.name) ?? [];
        this.functions.set(declaration.name, overloads);
        const gives = declaration.parameters.filter(({ mode }) => mode !== 'in');
        const result = declaration.returns === 'void' && gives.length === 1 && gives[0].mode === 'out' ? gives[0] : null;
        const parameters = declaration.parameters.map((parameter) => ({ declaration: parameter, type: this.arrayOf(this.type(parameter.type, declaration.line), parameter.sizes, null, declaration.line) }));
        // The same function twice, or once per precision: the first one stays
        if (overloads.some((other) => other.parameters.length === parameters.length && other.parameters.every(({ type }, i) => sameType(type, parameters[i].type)))) return;
        const name = this.entries.has(declaration.name) ? declaration.name : this.unique(prettyName(declaration.name));
        overloads.push({ declaration, section, source, name, parameters, result, returns: this.type(declaration.returns, declaration.line), written: {} });
    }

    /** Functions that the engine calls, so they keep their names. */
    private readonly entries = new Set(['mainVertex', 'mainFragment', 'mainImage']);

    /** A struct that the engine declares. */
    addExternalStruct(name: string, fields: Record<string, string>) {
        this.structs.add(name);
        this.structures.set(name, { external: true, section: 'library', declaration: { kind: 'struct', name, fields: Object.entries(fields).map(([field, type]) => ({ name: field, type, sizes: [] })) } });
    }

    addExternal(name: string, external: External) {
        this.externals.set(name, external);
    }

    /** A name that nothing at the top level has. */
    unique(base: string): string {
        let name = base;
        for (let i = 2; this.isTaken(name); i++) name = `${base}${i}`;
        this.names.add(name);
        return name;
    }

    isTaken(name: string) {
        return this.names.has(name) || RESERVED.has(name) || this.externalTexts.has(name);
    }

    hasFunction(name: string) {
        return this.functions.has(name);
    }

    /** Writes a function and everything it needs. */
    entry(name: string, stage: Stage) {
        const overload = this.functions.get(name)?.[0];
        if (!overload) throw new HlslError(`There is no ${name}`, 1);
        this.write(overload, stage);
    }

    private fail(message: string, line: number): never {
        throw new HlslError(message, line);
    }

    // Types

    private type(name: string, line: number): Type {
        const type = readType(name);
        if (!type || (type.kind === 'struct' && !this.structs.has(name))) return this.fail(`${name} is not supported`, line);
        return type;
    }

    private arrayOf(type: Type, sizes: (Expr | null)[], value: Expr | null | undefined, line: number): Type {
        return sizes.toReversed().reduce<Type>((of, size, i) => {
            const length = size ? this.expression(size).constant?.[0] : i === sizes.length - 1 && value?.kind === 'list' ? value.items.length : undefined;
            return length ? { kind: 'array', of, length } : this.fail('The size of this array is not known', line);
        }, type);
    }

    private print(type: Type): string {
        if (type.kind === 'struct') this.writeStruct(type.name);
        if (type.kind === 'array') this.print(type.of);
        return printType(type, this.language);
    }

    private writeStruct(name: string) {
        const struct = this.structures.get(name);
        if (!struct || struct.written || struct.external) return;
        struct.written = true;
        const { fields, comments = [] } = struct.declaration;
        let location = 0;
        const rows = fields.map((field) => {
            const type = this.arrayOf(this.type(field.type, 1), field.sizes, null, 1);
            if (type.kind === 'texture' || type.kind === 'sampler') this.fail(`${name} has textures inside`, 1);
            const place = name !== 'Varyings' || this.glsl ? '' : field.name === 'position' ? '@builtin(position) ' : `@location(${location++}) `;
            const label = fieldName(field.name);
            return this.glsl ? `    ${this.print(type)} ${label};` : `    ${place}${label} : ${this.print(type)},`;
        });
        this.output[struct.section].push([...comments.map((comment) => `// ${comment}`), `struct ${name} {`, ...rows, this.glsl ? '};' : '}'].join('\n'));
    }

    private zero(type: Type): string {
        switch (type.kind) {
            case 'vector':
                if (type.scalar === 'bool') return type.size === 1 ? 'false' : `${this.print(type)}(false)`;
                return type.size === 1 ? { float: '0.0', int: '0', uint: '0u' }[type.scalar] : `${this.print(type)}(${{ float: '0.0', int: '0', uint: '0u' }[type.scalar]})`;
            case 'matrix':
                return this.glsl ? `${this.print(type)}(0.0)` : `${this.print(type)}()`;
            case 'array':
                return this.glsl ? `${this.print(type)}(${Array.from({ length: type.length }, () => this.zero(type.of)).join(', ')})` : `${this.print(type)}()`;
            case 'struct': {
                const name = this.print(type);
                const { fields } = this.structures.get(type.name)!.declaration;
                return this.glsl ? `${name}(${fields.map((field) => this.zero(this.arrayOf(this.type(field.type, 1), field.sizes, null, 1))).join(', ')})` : `${name}()`;
            }
            default:
                return this.fail('Textures always need a value', 1);
        }
    }

    // Functions

    private write(overload: Overload, stage: Stage): Written {
        const existing = overload.written[stage];
        if (existing) return existing;
        const other = overload.written[stage === 'vertex' ? 'fragment' : 'vertex'];
        if (other && !other.fragmentOnly) return (overload.written[stage] = other);

        const { declaration, section, source } = overload;
        if (this.writing.includes(overload.name)) this.fail(`${declaration.name} calls itself`, declaration.line);
        const saved = { section: this.section, stage: this.stage, lines: this.lines, indent: this.indent, scopes: this.scopes, changing: this.changing, returns: this.returns, fragmentOnly: this.fragmentOnly, before: this.before, after: this.after };
        Object.assign(this, { section, stage, lines: [], indent: 1, scopes: [new Map()], returns: overload.result ? this.type(overload.result.type, declaration.line) : overload.returns, fragmentOnly: false, before: [], after: [] });
        this.writing.push(overload.name);
        try {
            const header = this.header(overload);
            const body = this.lines;
            const written: Written = { name: other ? this.unique(`${overload.name}InVertex`) : overload.name, fragmentOnly: this.fragmentOnly };
            overload.written[stage] = written;
            this.output[section].push([...(declaration.comments ?? []).map((comment) => `// ${comment}`), header(written.name), ...body, '}'].join('\n'));
            return written;
        } catch (error) {
            if (error instanceof HlslError && !error.source) {
                error.source = source;
                error.functionName = declaration.name;
            }
            throw error;
        } finally {
            this.writing.pop();
            Object.assign(this, saved, { fragmentOnly: saved.fragmentOnly || (overload.written[stage]?.fragmentOnly ?? false) });
        }
    }

    /** Writes the body, and gives the first line once the name is known. */
    private header({ declaration, parameters, result }: Overload): (name: string) => string {
        let body = this.join(declaration.body);
        if (result) body = this.returnResult(body, result);
        this.changing = this.findChanging(body);

        const list: string[] = [];
        for (const { declaration: parameter, type } of parameters) {
            if (parameter === result) continue;
            const { mode } = parameter;
            const name = this.localName(parameter.name);
            if (type.kind === 'texture' || type.kind === 'sampler') {
                if (this.isAbsent(type)) {
                    this.scopes[0].set(parameter.name, { text: '', type });
                    continue;
                }
                const sampler = type.kind === 'texture' && type.paired ? this.localName(`${parameter.name}Sampler`) : undefined;
                this.scopes[0].set(parameter.name, { text: name, type, sampler });
                list.push(this.glsl ? `${this.print(type)} ${name}` : `${name} : ${this.print(type)}`);
                if (sampler && !this.glsl) list.push(`${sampler} : sampler`);
                continue;
            }
            const printed = this.print(type);
            if (this.glsl) {
                list.push(`${mode === 'in' ? '' : `${mode} `}${this.glslVariable(type, name)}`);
                this.scopes[0].set(parameter.name, { text: name, type });
            } else if (mode === 'in') {
                // Parameters cannot change in WGSL, so the ones that do get copied
                const changes = this.changing.has(parameter.name);
                const received = changes ? this.localName(`${parameter.name}In`) : name;
                list.push(`${received} : ${printed}`);
                if (changes) this.line(`var ${name} = ${received};`);
                this.scopes[0].set(parameter.name, { text: name, type });
            } else {
                list.push(`${name} : ptr<function, ${printed}>`);
                this.scopes[0].set(parameter.name, { text: name, type, pointer: true });
            }
        }
        const given = this.returns;
        const printed = given.kind === 'void' ? '' : this.print(given);
        this.block(body);
        return (name) => (this.glsl ? `${printed || 'void'} ${name}(${list.join(', ')}) {` : `fn ${name}(${list.join(', ')})${printed && ` -> ${printed}`} {`);
    }

    /** "Out = x;" at the end becomes "return x;". Anything less simple keeps the variable and returns it. */
    private returnResult(body: Statement[], { name, type, sizes }: Parameter): Statement[] {
        const last = body.at(-1);
        if (last?.kind === 'expression' && last.value.kind === 'assign' && last.value.operator === '=' && last.value.target.kind === 'name' && last.value.target.name === name && countName(body, name) === 1) {
            return [...body.slice(0, -1), { kind: 'return', value: last.value.value, line: last.line, comments: last.comments }];
        }
        const line = last?.line ?? 1;
        const value: Expr = { kind: 'name', name, line };
        return [
            { kind: 'declare', type, constant: false, variables: [{ name, sizes }], line },
            ...mapReturns(body, (statement) => ({ ...statement, value })),
            ...(last?.kind === 'return' ? [] : [{ kind: 'return', value, line } satisfies Statement])
        ];
    }

    private findChanging(body: Statement[]): Set<string> {
        const names = new Set<string>();
        const add = (value: Expr | undefined) => {
            const name = value && rootName(value);
            if (name) names.add(name);
        };
        walk(body, (value) => {
            if (value.kind === 'assign' || value.kind === 'step') add(value.target);
            else if (value.kind === 'method' && value.name === 'GetDimensions') value.args.forEach(add);
            else if (value.kind === 'call') {
                if (value.name === 'modf') add(value.args[1]);
                for (const { parameters } of this.functions.get(value.name) ?? []) parameters.forEach(({ declaration: { mode } }, i) => mode !== 'in' && add(value.args[i]));
            }
        });
        return names;
    }

    // Names

    private localName(name: string): string {
        const clean = name.replace(/__+/g, '_').replace(/^gl_/, 'gl').replace(/(?<=\w)_+$/, '');
        // Hiding a name from outside is fine, but only for the same name
        const renamed = (text: string) => this.scopes.some((scope) => [...scope].some(([other, local]) => local.text === text && other !== name && !other.startsWith('#')));
        const taken = (text: string) => RESERVED.has(text) || this.names.has(text) || text === '_' || (this.section === 'graph' && this.externalTexts.has(text)) || renamed(text);
        if (!taken(clean)) return clean;
        for (let i = 2; ; i++) if (!taken(`${clean}${i}`)) return `${clean}${i}`;
    }

    private get externalTexts() {
        return new Set([...this.externals.values()].map(({ text }) => text));
    }

    private find(name: string): Local | undefined {
        return this.scopes.findLast((scope) => scope.has(name))?.get(name);
    }

    private name(name: string, line: number): Value {
        const local: Local | undefined = this.find(name) ?? this.externals.get(name);
        if (local) return { text: local.pointer ? `(*${local.text})` : local.text, type: local.type, level: local.level ?? ATOM, sampler: local.sampler, constant: local.constant };
        // sampler_LinearClamp and the like, which Unity reads from the name
        const sampler = /^sampler(?:State)?_?(linear|point|trilinear)_?(clamp|repeat|mirror)$/i.exec(name);
        if (sampler) return { text: this.glsl ? '' : `${{ linear: 'bilinear', point: 'nearest', trilinear: 'trilinear' }[sampler[1].toLowerCase()]}${/clamp/i.test(sampler[2]) ? '' : 'Repeat'}Sampler`, type: { kind: 'sampler' }, level: ATOM };
        const global = this.globals.get(name);
        if (!global) return this.fail(`${name} is not defined`, line);
        return (global.value ??= this.writeGlobal(global.declaration, global.section));
    }

    private writeGlobal({ name, type: typeName, sizes, value, constant, own, line = 1 }: GlobalDeclaration & { line?: number }, section: Section): Value {
        const type = this.arrayOf(this.type(typeName, line), sizes, value, line);
        // Set from outside in Unity, by a script or the render pipeline. Nobody does it here
        if (!own) return type.kind === 'texture' || type.kind === 'sampler' ? this.fail(`${name} is a texture that only Unity has`, line) : { text: name.endsWith('_ST') ? `${this.print(type)}(1.0, 1.0, 0.0, 0.0)` : this.zero(type), type, level: ATOM };
        const saved = this.scopes;
        this.scopes = [];
        const initial = value ? this.coerce(value, type) : null;
        this.scopes = saved;
        const text = this.unique(this.localName(name.replace(/^_+/, '') || 'value'));
        const start = this.glsl ? `${constant ? 'const ' : ''}${this.glslVariable(type, text)}` : constant ? `const ${text}` : `var<private> ${text} : ${this.print(type)}`;
        this.output[section].push(`${start}${initial ? ` = ${initial.text}` : ''};`);
        return { text, type, level: ATOM };
    }

    /** "float values[4]" */
    private glslVariable(type: Type, name: string): string {
        const sizes: number[] = [];
        while (type.kind === 'array') {
            sizes.push(type.length);
            type = type.of;
        }
        return `${this.print(type)} ${name}${sizes.map((size) => `[${size}]`).join('')}`;
    }

    // Statements

    private line(text: string) {
        this.lines.push('    '.repeat(this.indent) + text);
    }

    private block(statements: Statement[]) {
        this.scopes.push(new Map());
        for (const statement of statements) {
            if (this.lines.length && statement.comments) this.lines.push('');
            for (const comment of statement.comments ?? []) this.line(`// ${comment}`);
            const outer = [this.before, this.after];
            this.before = [];
            this.after = [];
            const at = this.lines.length;
            this.statement(statement);
            this.lines.splice(at, 0, ...this.before.map((text) => '    '.repeat(this.indent) + text));
            this.after.forEach((text) => this.line(text));
            [this.before, this.after] = outer;
        }
        this.scopes.pop();
    }

    /** Joins "float x; x = f(y);" in one, and turns "f(y, x);" into "x = f(y);" when that is all f gives back. */
    private join(statements: Statement[]): Statement[] {
        const joined: Statement[] = [];
        // "float a, b;" one by one, so that each one can find its value
        const separate = statements.flatMap((statement): Statement[] => (statement.kind === 'declare' ? statement.variables.map((variable, i) => ({ ...statement, variables: [variable], comments: i ? undefined : statement.comments })) : this.splitSincos(statement)));
        for (const original of separate) {
            const statement = this.assignResult(this.joinInside(original));
            const assigned = statement.kind === 'expression' && statement.value.kind === 'assign' && statement.value.operator === '=' ? statement.value : null;
            const name = assigned?.target.kind === 'name' ? assigned.target.name : null;
            let at = -1;
            // Only through other declarations that are still waiting for their value
            for (let i = joined.length - 1; name && i >= 0; i--) {
                const before = joined[i];
                if (before.kind !== 'declare') break;
                const [variable] = before.variables;
                if (variable.name === name && !variable.value && !variable.sizes.length) at = i;
                else if (countName([before], name)) break;
            }
            const declared = at >= 0 && countName([statement], name!) === 1 ? joined[at] : null;
            if (declared?.kind !== 'declare') {
                joined.push(statement);
                continue;
            }
            joined.splice(at, 1);
            joined.push({ ...declared, variables: [{ ...declared.variables[0], value: assigned!.value }], comments: declared.comments ?? statement.comments });
        }
        return joined;
    }

    private splitSincos(statement: Statement): Statement[] {
        if (statement.kind !== 'expression' || statement.value.kind !== 'call' || statement.value.name !== 'sincos') return [statement];
        const { args: [angle, sine, cosine], line } = statement.value;
        const set = (name: string, target: Expr): Statement => ({ kind: 'expression', line, value: { kind: 'assign', operator: '=', target, value: { kind: 'call', name, args: [angle], line }, line } });
        return [{ ...set('sin', sine), comments: statement.comments }, set('cos', cosine)];
    }

    private joinInside(statement: Statement): Statement {
        const join = (body: Statement[]) => this.join(body);
        switch (statement.kind) {
            case 'if':
                return { ...statement, yes: join(statement.yes), no: statement.no && join(statement.no) };
            case 'for':
            case 'while':
            case 'block':
                return { ...statement, body: join(statement.body) };
            case 'switch':
                return { ...statement, cases: statement.cases.map(({ labels, body }) => ({ labels, body: join(body) })) };
            default:
                return statement;
        }
    }

    private assignResult(statement: Statement): Statement {
        if (statement.kind !== 'expression' || statement.value.kind !== 'call') return statement;
        const { name, args, line } = statement.value;
        const overloads = this.functions.get(name)?.filter(({ parameters }) => parameters.length === args.length);
        if (!overloads?.length || !overloads.every(({ result }) => result)) return statement;
        const at = overloads[0].declaration.parameters.indexOf(overloads[0].result!);
        return { ...statement, value: { kind: 'assign', operator: '=', target: args[at], value: { kind: 'call', name, args: args.toSpliced(at, 1), line }, line } };
    }

    private statement(statement: Statement) {
        switch (statement.kind) {
            case 'declare':
                return statement.variables.forEach((variable) => {
                    const type = this.arrayOf(this.type(statement.type, statement.line), variable.sizes, variable.value, statement.line);
                    if (type.kind === 'texture' || type.kind === 'sampler') {
                        // Only another name for the same one
                        if (!variable.value) return this.fail('A texture needs a value', statement.line);
                        const { text, sampler } = this.expression(variable.value);
                        return void this.scopes.at(-1)!.set(variable.name, { text, sampler, type });
                    }
                    const value = variable.value && this.coerce(variable.value, type);
                    const name = this.localName(variable.name);
                    this.declare(name, type, value?.text, this.changing.has(variable.name) || !value);
                    this.scopes.at(-1)!.set(variable.name, { text: name, type });
                });
            case 'expression':
                return this.effect(statement.value);
            case 'if': {
                this.line(`if (${this.coerce(statement.test, vector(1, 'bool')).text}) {`);
                this.inside(statement.yes);
                let rest = statement.no;
                while (rest?.length === 1 && rest[0].kind === 'if' && !rest[0].comments) {
                    const [next] = rest;
                    const count = this.before.length;
                    const test = this.coerce(next.test, vector(1, 'bool')).text;
                    if (this.before.length > count) this.fail('This else if is too complex', next.line);
                    this.line(`} else if (${test}) {`);
                    this.inside(next.yes);
                    rest = next.no;
                }
                if (rest?.length) {
                    this.line('} else {');
                    this.inside(rest);
                }
                return this.line('}');
            }
            case 'for':
                return this.loop(statement);
            case 'while': {
                const test = () => {
                    const count = this.before.length;
                    const value = this.coerce(statement.test, vector(1, 'bool'));
                    return this.before.length > count ? this.fail('This loop is too complex', statement.line) : value;
                };
                if (!statement.after) {
                    this.line(`while (${test().text}) {`);
                    this.inside(statement.body);
                    return this.line('}');
                }
                this.line(this.glsl ? 'do {' : 'loop {');
                this.inside(statement.body);
                if (this.glsl) return this.line(`} while (${test().text});`);
                this.indent++;
                this.line(`if (!${wrap(test(), ATOM)}) { break; }`);
                this.indent--;
                return this.line('}');
            }
            case 'switch': {
                const value = this.expression(statement.value);
                const scalar = scalarOf(value.type) === 'uint' ? 'uint' : 'int';
                this.line(this.glsl ? `switch (${this.convert(value, vector(1, scalar), statement.line).text}) {` : `switch ${wrap(this.convert(value, vector(1, scalar), statement.line), ATOM)} {`);
                this.indent++;
                for (const { labels, body } of statement.cases) {
                    const names = labels.map((label) => (label ? this.coerce(label, vector(1, scalar)).text : 'default'));
                    if (this.glsl) this.line(`${names.map((label) => (label === 'default' ? 'default:' : `case ${label}:`)).join(' ')} {`);
                    else this.line(`${names.length === 1 && names[0] === 'default' ? 'default' : `case ${names.join(', ')}`}: {`);
                    this.inside(this.glsl || body.at(-1)?.kind !== 'break' ? body : body.slice(0, -1));
                    this.line('}');
                }
                if (!this.glsl && !statement.cases.some(({ labels }) => labels.includes(null))) this.line('default: {}');
                this.indent--;
                return this.line('}');
            }
            case 'return':
                if (!statement.value) return this.line('return;');
                return this.line(`return ${this.coerce(statement.value, this.returns).text};`);
            case 'discard':
                this.fragmentOnly = true;
                return this.stage === 'fragment' ? this.line('discard;') : undefined;
            case 'break':
            case 'continue':
                return this.line(`${statement.kind};`);
            case 'block':
                this.line('{');
                this.inside(statement.body);
                return this.line('}');
        }
    }

    private inside(body: Statement[]) {
        this.indent++;
        this.block(body);
        this.indent--;
    }

    private declare(name: string, type: Type, value: string | undefined, changes: boolean) {
        if (this.glsl) return this.line(`${this.glslVariable(type, name)}${value ? ` = ${value}` : ''};`);
        if (!value) return this.line(`var ${name} : ${this.print(type)};`);
        this.line(`${changes ? 'var' : 'let'} ${name} = ${value};`);
    }

    private loop({ start, test, steps, body, line }: Extract<Statement, { kind: 'for' }>) {
        this.scopes.push(new Map());
        // Only one thing fits before and after each turn, so the rest goes around the loop
        const [only, ...others] = start.flatMap((statement): Statement[] => (statement.kind === 'declare' ? statement.variables.map((variable) => ({ ...statement, variables: [variable] })) : [statement]));
        const outside = others.length > 0;
        if (outside) {
            this.line('{');
            this.indent++;
            [only, ...others].forEach((statement) => this.statement(statement));
        }
        const capture = (work: () => void): string => {
            const saved = this.lines;
            const count = this.before.length;
            this.lines = [];
            work();
            const [text = '', ...more] = this.lines;
            this.lines = saved;
            if (more.length || this.before.length > count) this.fail('This loop is too complex', line);
            return text.trim().replace(/;$/, '');
        };
        const first = outside || !only ? '' : capture(() => this.statement(only));
        const condition = test ? capture(() => this.line(this.coerce(test, vector(1, 'bool')).text)) : '';
        const single = steps.length === 1;
        if (steps.length > 1) {
            if (JSON.stringify(body).includes('"kind":"continue"')) this.fail('This loop is too complex', line);
        }
        this.line(`for (${first}; ${condition}; ${single ? capture(() => this.effect(steps[0])) : ''}) {`);
        this.inside(single ? body : [...body, ...steps.map((value): Statement => ({ kind: 'expression', value, line }))]);
        this.line('}');
        if (outside) {
            this.indent--;
            this.line('}');
        }
        this.scopes.pop();
    }

    /** An expression written for what it does, not for its value. */
    private effect(value: Expr) {
        switch (value.kind) {
            case 'assign':
                return this.assign(value);
            case 'step': {
                const target = this.expression(value.target);
                if (scalarOf(target.type) !== 'float' && sizeOf(target.type) === 1) return this.line(`${target.text}${value.operator};`);
                return this.assign({ kind: 'assign', operator: value.operator === '++' ? '+=' : '-=', target: value.target, value: { kind: 'number', text: '1', line: value.line }, line: value.line });
            }
            case 'call':
                if (value.name === 'clip') {
                    this.fragmentOnly = true;
                    const x = this.expression(value.args[0]);
                    const test = this.compare('<', this.convert(x, vector(sizeOf(x.type)), value.line), this.number(0));
                    if (this.stage === 'fragment') this.line(`if (${sizeOf(test.type) > 1 ? `any(${test.text})` : test.text}) { discard; }`);
                    return;
                }
                if (/^(UNITY_|Unity)?(BRANCH|FLATTEN|UNROLL|LOOP)$/i.test(value.name)) return;
                break;
            case 'method':
                if (value.name === 'GetDimensions') {
                    const texture = this.expression(value.object);
                    // With a level first, when it asks for the size of that one
                    const targets = value.args.length > 3 ? value.args.slice(1, 3) : value.args.slice(0, 2);
                    targets.forEach((target, i) => this.store('=', target, { text: `${this.textureSize(texture).text}.${'xy'[i]}`, type: FLOAT, level: ATOM }, value.line));
                    return;
                }
                break;
            case 'number':
            case 'name':
                return;
        }
        const { text, type } = this.expression(value);
        if (text) this.line(`${this.glsl || type.kind === 'void' ? '' : '_ = '}${text};`);
    }

    private assign({ operator, target, value, line }: Extract<Expr, { kind: 'assign' }>): void {
        if (value.kind === 'assign') {
            this.assign(value);
            return this.assign({ kind: 'assign', operator, target, value: value.target, line });
        }
        const { type } = this.expression(target);
        if (type.kind === 'texture' || type.kind === 'sampler') {
            const { text, sampler } = this.expression(value);
            const name = rootName(target);
            const scope = this.scopes.findLast((scope) => scope.has(name ?? ''));
            if (!scope || !name) return this.fail('A texture cannot change', line);
            return void scope.set(name, { text, sampler, type });
        }
        this.store(operator, target, operator === '=' ? this.coerce(value, type) : this.expression(value), line);
    }

    private store(operator: AssignOperator, target: Expr, value: Value, line: number): void {
        const place = this.expression(target);
        const matches = (size: number) => (sizeOf(value.type) === 1 ? this.convert(value, vector(1, scalarOf(place.type)), line) : this.convert(value, vector(size, scalarOf(place.type)), line));
        if (operator !== '=') {
            const simple = isVector(place.type) && scalarOf(place.type) === 'float' && '+-*/'.includes(operator[0]) && operator.length === 2;
            const next = this.binary(operator.slice(0, -1), place, simple ? matches(sizeOf(place.type)) : value, line);
            if (!simple || (!this.glsl && this.isMask(target))) return this.store('=', target, next, line);
            return this.line(`${place.text} ${operator} ${matches(sizeOf(place.type)).text};`);
        }
        const final = this.convert(value, place.type, line);
        if (!this.isMask(target) || this.glsl) return this.line(`${place.text} = ${final.text};`);

        // WGSL only sets one component, or all of them
        const { object, name } = target as Extract<Expr, { kind: 'member' }>;
        const whole = this.expression(object);
        const size = sizeOf(whole.type);
        const letters = 'xyzw'.slice(0, size).split('');
        const mask = [...name].map(axis);
        const straight = mask.every((at, i) => i === 0 || at === mask[i - 1] + 1);
        if (straight && mask.length === size) return this.line(`${whole.text} = ${final.text};`);
        let source = final.text;
        if (!straight && final.level < ATOM) {
            source = this.temporary(final);
        }
        const parts = straight
            ? [...letters.slice(0, mask[0]).map((letter) => `${whole.text}.${letter}`), source, ...letters.slice(mask.at(-1)! + 1).map((letter) => `${whole.text}.${letter}`)]
            : letters.map((letter, i) => (mask.includes(i) ? `${source}.${'xyzw'[mask.indexOf(i)]}` : `${whole.text}.${letter}`));
        this.line(`${whole.text} = ${this.print(whole.type)}(${parts.join(', ')});`);
    }

    /** Several components of a vector: "v.xy". */
    private isMask(target: Expr): boolean {
        return target.kind === 'member' && target.name.length > 1 && SWIZZLE.test(target.name) && isVector(this.expression(target.object).type);
    }

    private temporary({ text, type }: Value): string {
        const name = this.localName(`value${this.lines.length + this.before.length}`);
        this.before.push(this.glsl ? `${this.glslVariable(type, name)} = ${text};` : `let ${name} = ${text};`);
        return name;
    }

    // Conversions

    private number(value: number, scalar: Scalar = 'float'): Value {
        const finite = Number.isNaN(value) ? 0 : Math.min(Math.max(value, -HUGE), HUGE);
        const text = scalar === 'float' ? printNumber(finite) : scalar === 'bool' ? String(finite !== 0) : `${Math.trunc(finite)}${scalar === 'uint' ? 'u' : ''}`;
        return { text, type: vector(1, scalar), level: text.startsWith('-') ? UNARY : ATOM, literal: true, constant: [finite] };
    }

    private constants(values: number[], type: Type): Value {
        const [first, ...rest] = values;
        const scalar = scalarOf(type);
        if (sizeOf(type) === 1) return this.number(first, scalar);
        const parts = rest.every((value) => Object.is(value, first)) ? [first] : values;
        return { text: `${this.print(type)}(${parts.map((value) => this.number(value, scalar).text).join(', ')})`, type, level: ATOM, constant: values };
    }

    /** Reads an expression knowing which type it has to be. */
    private coerce(value: Expr, type: Type): Value {
        if (value.kind === 'choose' && isVector(type)) return this.convert(this.choose(value, type), type, value.line);
        if (value.kind === 'list') return this.list(value.items, type, value.line);
        if (value.kind === 'cast' && type.kind === 'struct') return { text: this.zero(type), type, level: ATOM };
        return this.convert(this.expression(value), type, value.line);
    }

    private list(items: Expr[], type: Type, line: number): Value {
        if (items.length === 1 && items[0].kind === 'number' && Number(items[0].text) === 0) return { text: this.zero(type), type, level: ATOM };
        const flat = items.flatMap((item) => (item.kind === 'list' ? item.items : [item]));
        switch (type.kind) {
            case 'array': {
                const parts = items.length === type.length ? items : this.chunks(flat, flat.length / type.length).map((group): Expr => (group.length === 1 ? group[0] : { kind: 'list', items: group, line }));
                if (parts.length !== type.length) this.fail('This list does not have as many values as it needs', line);
                return { text: `${this.print(type)}(${parts.map((item) => this.coerce(item, type.of).text).join(', ')})`, type, level: ATOM };
            }
            case 'struct': {
                const name = this.print(type);
                const { fields } = this.structures.get(type.name)!.declaration;
                if (fields.length !== items.length) this.fail(`${type.name} needs ${fields.length} values`, line);
                return { text: `${name}(${fields.map((field, i) => this.coerce(items[i], this.arrayOf(this.type(field.type, line), field.sizes, null, line)).text).join(', ')})`, type, level: ATOM };
            }
            case 'vector':
            case 'matrix':
                return this.construct(type, flat, line);
            default:
                return this.fail('A list cannot go here', line);
        }
    }

    private chunks<T>(items: T[], size: number): T[][] {
        if (!Number.isInteger(size) || size < 1) return [];
        return Array.from({ length: items.length / size }, (_, i) => items.slice(i * size, (i + 1) * size));
    }

    private convert(value: Value, type: Type, line: number): Value {
        const from = value.type;
        if (sameType(from, type)) return value;
        if (type.kind === 'texture' && from.kind === 'texture') return value;
        if (type.kind === 'sampler' && from.kind === 'texture' && from.paired) return { ...value, text: value.sampler ?? '', type, sampler: undefined };
        if (type.kind === 'matrix' && from.kind === 'matrix') return this.shrink(value, from, type, line);
        if (type.kind !== 'vector') return this.fail(`Cannot use ${this.describe(from)} as ${this.describe(type)}`, line);
        if (from.kind === 'matrix') return this.fail(`Cannot use ${this.describe(from)} as ${this.describe(type)}`, line);
        if (from.kind !== 'vector') return this.fail(`Cannot use ${this.describe(from)} as ${this.describe(type)}`, line);

        if (value.constant && value.level >= UNARY) {
            const { constant } = value;
            const convert = (number: number) => (type.scalar === 'bool' ? Number(number !== 0) : type.scalar === 'float' ? number : Math.trunc(number));
            if (constant.length === 1 && type.size > 1) return this.constants(Array<number>(type.size).fill(convert(constant[0])), type);
            if (constant.length >= type.size) return { ...this.constants(constant.slice(0, type.size).map(convert), type), literal: value.literal && type.size === 1 };
        }
        if (from.size < type.size && from.size > 1) return this.fail(`Cannot use ${this.describe(from)} as ${this.describe(type)}`, line);
        let result = value;
        if (from.size > type.size) result = { text: `${wrap(result, ATOM)}.${'xyzw'.slice(0, type.size)}`, type: vector(type.size, from.scalar), level: ATOM };
        const { size } = result.type as Extract<Type, { kind: 'vector' }>;
        if (from.scalar !== type.scalar) {
            const target = vector(size, type.scalar);
            // GLSL converts and repeats at the same time
            if (this.glsl && type.size > size && type.scalar !== 'bool') return { text: `${this.print(type)}(${result.text})`, type, level: ATOM };
            result = { text: `${this.print(target)}(${result.text})`, type: target, level: ATOM };
        }
        if (type.size > size) result = { text: `${this.print(type)}(${result.text})`, type, level: ATOM };
        return result;
    }

    private describe(type: Type): string {
        return type.kind === 'struct' ? type.name : type.kind === 'vector' ? printType(type, 'glsl') : `a ${type.kind}`;
    }

    private shrink(value: Value, from: Extract<Type, { kind: 'matrix' }>, type: Extract<Type, { kind: 'matrix' }>, line: number): Value {
        if (type.rows > from.rows || type.columns > from.columns) return this.fail('This matrix is too small', line);
        if (this.glsl) return { text: `${this.print(type)}(${value.text})`, type, level: ATOM };
        const source = value.level < ATOM ? this.temporary(value) : value.text;
        const mask = type.columns < from.columns ? `.${'xyzw'.slice(0, type.columns)}` : '';
        return { text: `${this.print(type)}(${Array.from({ length: type.rows }, (_, i) => `${source}[${i}]${mask}`).join(', ')})`, type, level: ATOM };
    }

    private construct(type: Type, args: Expr[], line: number): Value {
        const values = args.map((arg) => this.expression(arg));
        if (type.kind === 'vector') {
            if (values.length === 1) return this.convert(values[0], type, line);
            const parts = values.map((value) => (isVector(value.type) ? this.convert(value, vector(sizeOf(value.type), type.scalar), line) : this.fail('A vector is made of numbers', line)));
            const total = parts.reduce((sum, part) => sum + sizeOf(part.type), 0);
            if (total !== type.size) this.fail(`This vector needs ${type.size} numbers and gets ${total}`, line);
            if (parts.every(({ constant }) => constant)) return this.constants(parts.flatMap(({ constant }) => constant!), type);
            // "vec3(x, x, x)" is "vec3(x)"
            const same = parts.every(({ text, type: part }) => text === parts[0].text && sizeOf(part) === 1 && /^[\w.]+$/.test(text));
            return { text: `${this.print(type)}(${(same ? parts.slice(0, 1) : parts).map(({ text }) => text).join(', ')})`, type, level: ATOM };
        }
        if (type.kind !== 'matrix') return this.fail('This type cannot be built', line);
        if (values.length === 1 && values[0].type.kind === 'matrix') return this.convert(values[0], type, line);
        const { rows, columns } = type;
        if (values.length === 1 && sizeOf(values[0].type) === 1) {
            const number = this.convert(values[0], FLOAT, line).text;
            return { text: `${this.print(type)}(${Array<string>(rows * columns).fill(number).join(', ')})`, type, level: ATOM };
        }
        const parts = values.map((value) => (isVector(value.type) ? this.convert(value, vector(sizeOf(value.type)), line) : this.fail('A matrix is made of numbers', line)));
        if (parts.reduce((sum, part) => sum + sizeOf(part.type), 0) !== rows * columns) this.fail(`This matrix needs ${rows * columns} numbers`, line);
        const whole = parts.every((part) => sizeOf(part.type) === columns) || parts.every((part) => sizeOf(part.type) === 1);
        const texts = whole || this.glsl ? parts.map(({ text }) => text) : parts.flatMap((part) => (sizeOf(part.type) === 1 ? [part.text] : 'xyzw'.slice(0, sizeOf(part.type)).split('').map((letter) => `${wrap(part, ATOM)}.${letter}`)));
        return { text: `${this.print(type)}(${texts.join(', ')})`, type, level: ATOM };
    }

    // Expressions

    private expression(value: Expr): Value {
        const { line } = value;
        switch (value.kind) {
            case 'number':
                return this.literal(value.text);
            case 'bool':
                return { text: String(value.value), type: vector(1, 'bool'), level: ATOM, constant: [Number(value.value)] };
            case 'name':
                return this.name(value.name, line);
            case 'unary':
                return this.unary(value.operator, value.value, line);
            case 'binary':
                return this.binary(value.operator, this.expression(value.left), this.expression(value.right), line);
            case 'choose':
                return this.choose(value, null);
            case 'call':
                return this.call(value.name, value.args, line);
            case 'method':
                return this.method(this.expression(value.object), value.name, value.args, line);
            case 'member':
                return this.member(this.expression(value.object), value.name, line);
            case 'index': {
                const object = this.expression(value.object);
                const index = this.expression(value.index);
                const whole = scalarOf(index.type) === 'float' && !index.literal ? this.convert(index, vector(1, 'int'), line) : index.literal ? this.convert(index, vector(1, 'int'), line) : index;
                const { type } = object;
                const inner = type.kind === 'array' ? type.of : type.kind === 'matrix' ? vector(type.columns) : type.kind === 'vector' ? vector(1, type.scalar) : this.fail('Only arrays, vectors and matrices have positions', line);
                if (type.kind === 'vector' && type.size === 1) return object;
                return { text: `${wrap(object, ATOM)}[${whole.text}]`, type: inner, level: ATOM };
            }
            case 'cast': {
                const type = this.type(value.type, line);
                if (type.kind === 'struct') return { text: this.zero(type), type, level: ATOM };
                return this.coerce(value.value, type);
            }
            case 'step':
                return this.fail(`${value.operator} is only supported on its own`, line);
            case 'assign': {
                const saved = this.lines;
                this.lines = [];
                this.assign(value);
                const lines = this.lines;
                this.lines = saved;
                this.before.push(...lines.map((text) => text.trim()));
                return this.expression(value.target);
            }
            case 'list':
                return this.fail('A list cannot go here', line);
        }
    }

    private literal(text: string): Value {
        if (/^0[xX]/.test(text)) {
            const unsigned = /[uU]/.test(text);
            const value = Number(text.replace(/[uUlL]+$/, ''));
            const type = vector(1, unsigned || value > 0x7fffffff ? 'uint' : 'int');
            return { text: `${text.replace(/[uUlL]+$/, '')}${scalarOf(type) === 'uint' ? 'u' : ''}`, type, level: ATOM, literal: true, constant: [value] };
        }
        const digits = text.replace(/[uUlLfFhH]+$/, '');
        if (/[.eE]/.test(digits) || /[fFhH]$/.test(text)) {
            // As it was written, only with a digit at both sides of the point
            const clean = digits.replace(/^\./, '0.').replace(/\.(?!\d)/, '.0');
            return { text: /[.]/.test(clean) ? clean : clean.replace(/(?=[eE]|$)/, '.0'), type: FLOAT, level: ATOM, literal: true, constant: [Number(digits)] };
        }
        return this.number(Number(digits), /[uU]/.test(text) || Number(digits) > 0x7fffffff ? 'uint' : 'int');
    }

    private unary(operator: '-' | '!' | '~', inner: Expr, line: number): Value {
        const value = this.expression(inner);
        if (operator === '!') {
            const test = this.convert(value, vector(sizeOf(value.type), 'bool'), line);
            if (this.glsl && sizeOf(test.type) > 1) return { text: `not(${test.text})`, type: test.type, level: ATOM };
            return { text: `!${wrap(test, UNARY)}`, type: test.type, level: UNARY };
        }
        const number = scalarOf(value.type) === 'bool' ? this.convert(value, vector(sizeOf(value.type), 'int'), line) : value;
        if (operator === '-' && number.constant && number.literal) {
            const text = number.text.startsWith('-') ? number.text.slice(1) : `-${number.text}`;
            return { ...number, text, level: text.startsWith('-') ? UNARY : ATOM, constant: [-number.constant[0]] };
        }
        const text = wrap(number, UNARY);
        return { text: `${operator}${text.startsWith('-') ? `(${text})` : text}`, type: number.type, level: UNARY, constant: operator === '-' ? number.constant?.map((n) => -n) : undefined };
    }

    private choose({ test, yes, no, line }: Extract<Expr, { kind: 'choose' }>, wanted: Type | null): Value {
        const condition = this.expression(test);
        let [a, b] = [yes, no].map((branch) => (branch.kind === 'choose' && wanted ? this.choose(branch, wanted) : this.expression(branch)));
        if (a.type.kind !== 'vector' || b.type.kind !== 'vector') {
            if (!sameType(a.type, b.type) || a.type.kind === 'texture') this.fail('Both sides of ? need the same type', line);
            if (!this.glsl && sizeOf(condition.type) !== 1) this.fail('This ? is not supported', line);
        } else {
            const tests = sizeOf(condition.type);
            const scalar = wanted?.kind === 'vector' ? wanted.scalar : RANK[a.type.scalar] > RANK[b.type.scalar] ? a.type.scalar : b.type.scalar;
            const sizes = [a.type.size, b.type.size].filter((size) => size > 1);
            const size = Math.max(sizes.length ? Math.min(...sizes) : 1, tests);
            a = this.convert(a, vector(size, scalar), line);
            b = this.convert(b, vector(size, scalar), line);
        }
        const size = sizeOf(a.type);
        const tests = sizeOf(condition.type) > 1 ? this.convert(condition, vector(size, 'bool'), line) : this.convert(condition, vector(1, 'bool'), line);
        if (!this.glsl) return { text: `select(${b.text}, ${a.text}, ${tests.text})`, type: a.type, level: ATOM };
        if (sizeOf(tests.type) === 1) return { text: `${wrap(tests, 8)} ? ${wrap(a, 8)} : ${wrap(b, 7)}`, type: a.type, level: 7 };
        if (scalarOf(a.type) === 'float') return { text: `mix(${b.text}, ${a.text}, ${tests.text})`, type: a.type, level: ATOM };
        const parts = 'xyzw'.slice(0, size).split('').map((letter) => `${wrap(tests, ATOM)}.${letter} ? ${wrap(a, ATOM)}.${letter} : ${wrap(b, ATOM)}.${letter}`);
        return { text: `${this.print(a.type)}(${parts.join(', ')})`, type: a.type, level: ATOM };
    }

    /** Both sides with the same kind of number, and the same size unless one is a single number. */
    private match(left: Value, right: Value, line: number, least: Scalar = 'int'): [Value, Value] {
        if (!isVector(left.type) || !isVector(right.type)) this.fail(`Cannot combine ${this.describe(left.type)} and ${this.describe(right.type)}`, line);
        const [a, b] = [scalarOf(left.type), scalarOf(right.type)];
        let scalar = RANK[a] > RANK[b] ? a : b;
        // A plain 1 follows the other side
        if (left.literal && !right.literal && !(a === 'float' && b !== 'float')) scalar = b;
        if (right.literal && !left.literal && !(b === 'float' && a !== 'float')) scalar = a;
        if (RANK[scalar] < RANK[least]) scalar = least;
        const sizes = [sizeOf(left.type), sizeOf(right.type)].filter((size) => size > 1);
        const size = sizes.length ? Math.min(...sizes) : 1;
        const fit = (value: Value) => this.convert(value, vector(sizeOf(value.type) > 1 ? size : 1, scalar), line);
        return [fit(left), fit(right)];
    }

    private binary(operator: string, left: Value, right: Value, line: number): Value {
        if (operator === '&&' || operator === '||') return this.logic(operator, left, right, line);
        if (LEVELS[operator] === 13 || LEVELS[operator] === 14) {
            const bothTests = scalarOf(left.type) === 'bool' && scalarOf(right.type) === 'bool' && LEVELS[operator] === 13;
            return this.compare(operator, ...this.match(left, right, line, bothTests ? 'bool' : 'int'));
        }
        if (left.type.kind === 'matrix' || right.type.kind === 'matrix') return this.matrixOperation(operator, left, right, line);
        const [a, b] = this.match(left, right, line);
        const size = Math.max(sizeOf(a.type), sizeOf(b.type));
        const type = vector(size, scalarOf(a.type));
        const float = scalarOf(type) === 'float';
        if (operator === '%' && float && this.glsl) return this.call('GraphFmod', [a, b].map((value) => this.known(value)), line);
        const bits = LEVELS[operator] <= 15 && LEVELS[operator] >= 10;
        if (bits && float) this.fail(`${operator} only works with whole numbers`, line);

        const constant = !bits && a.constant && b.constant && float
            ? Array.from({ length: size }, (_, i) => {
                  const [x, y] = [a.constant![a.constant!.length > 1 ? i : 0], b.constant![b.constant!.length > 1 ? i : 0]];
                  return { '+': x + y, '-': x - y, '*': x * y, '/': x / y, '%': x % y }[operator]!;
              })
            : undefined;
        // WGSL does not accept a constant that is not a number, such as 1 / 0
        if (constant && !constant.every(Number.isFinite)) return this.constants(constant.map((value) => (Number.isNaN(value) ? 0 : value)), type);

        const level = LEVELS[operator];
        const strict = bits && !this.glsl;
        const second = !this.glsl && (operator === '<<' || operator === '>>') ? this.convert(b, vector(size, 'uint'), line) : b;
        const least = strict ? UNARY : level;
        const text = `${wrap(a, least)} ${operator} ${wrap(second, strict ? UNARY : level + 1)}`;
        return { text, type, level, constant };
    }

    private matrixOperation(operator: string, left: Value, right: Value, line: number): Value {
        const type = left.type.kind === 'matrix' ? left.type : (right.type as Extract<Type, { kind: 'matrix' }>);
        const one = (value: Value) => (value.type.kind === 'matrix' ? value : this.convert(value, FLOAT, line));
        const [a, b] = [one(left), one(right)];
        const bothMatrices = a.type.kind === 'matrix' && b.type.kind === 'matrix';
        const level = LEVELS[operator];
        const direct = operator === '*' || (bothMatrices && (operator === '+' || operator === '-'));
        if (direct && !(operator === '*' && bothMatrices)) return { text: `${wrap(a, level)} ${operator} ${wrap(b, level + 1)}`, type, level };
        if (operator === '*' && this.glsl) return { text: `matrixCompMult(${a.text}, ${b.text})`, type, level: ATOM };
        const [x, y] = [a, b].map((value) => (value.level < ATOM ? this.temporary(value) : value.text));
        const row = (text: string, value: Value, i: number) => (value.type.kind === 'matrix' ? `${text}[${i}]` : text);
        return { text: `${this.print(type)}(${Array.from({ length: type.rows }, (_, i) => `${row(x, a, i)} ${operator} ${row(y, b, i)}`).join(', ')})`, type, level: ATOM };
    }

    private logic(operator: '&&' | '||', left: Value, right: Value, line: number): Value {
        const size = Math.max(sizeOf(left.type), sizeOf(right.type));
        const [a, b] = [left, right].map((value) => this.convert(value, vector(size, 'bool'), line));
        const type = vector(size, 'bool');
        const level = LEVELS[operator];
        if (size > 1) {
            if (!this.glsl) return { text: `${wrap(a, ATOM)} ${operator[0]} ${wrap(b, ATOM)}`, type, level: LEVELS[operator[0]] };
            const parts = 'xyzw'.slice(0, size).split('').map((letter) => `${wrap(a, ATOM)}.${letter} ${operator} ${wrap(b, ATOM)}.${letter}`);
            return { text: `${this.print(type)}(${parts.join(', ')})`, type, level: ATOM };
        }
        // WGSL wants to see which one goes first
        const least = (value: Value) => (value.level === level ? level : value.level < 13 ? ATOM : level);
        return { text: `${wrap(a, least(a))} ${operator} ${wrap(b, least(b))}`, type, level };
    }

    private compare(operator: string, left: Value, right: Value): Value {
        const size = Math.max(sizeOf(left.type), sizeOf(right.type));
        const type = vector(size, 'bool');
        const level = LEVELS[operator];
        if (size === 1) return { text: `${wrap(left, 15)} ${operator} ${wrap(right, 15)}`, type, level };
        const [a, b] = [left, right].map((value) => this.convert(value, vector(size, scalarOf(left.type)), 1));
        if (!this.glsl) return { text: `${wrap(a, 15)} ${operator} ${wrap(b, 15)}`, type, level };
        const name = { '<': 'lessThan', '>': 'greaterThan', '<=': 'lessThanEqual', '>=': 'greaterThanEqual', '==': 'equal', '!=': 'notEqual' }[operator]!;
        return { text: `${name}(${a.text}, ${b.text})`, type, level: ATOM };
    }

    private member(object: Value, name: string, line: number): Value {
        const { type } = object;
        if (type.kind === 'vector') {
            if (!SWIZZLE.test(name)) return this.fail(`There is no .${name} here`, line);
            const result = vector(name.length, type.scalar);
            if ([...name].some((letter) => axis(letter) >= type.size)) this.fail(`There is no .${name} in ${this.describe(type)}`, line);
            if (object.constant && object.level >= UNARY) return this.constants([...name].map((letter) => object.constant![axis(letter)]), result);
            if (type.size === 1) return this.convert(object, result, line);
            // "v.xyz.xy" is "v.xy"
            const inner = /^(.*\w|.*\))\.([xyzw]{2,4}|[rgba]{2,4})$/.exec(object.text);
            if (inner && object.level === ATOM && !inner[1].endsWith('.')) return { text: `${inner[1]}.${[...name].map((letter) => inner[2][axis(letter)]).join('')}`, type: result, level: ATOM };
            return { text: `${wrap(object, ATOM)}.${name}`, type: result, level: ATOM };
        }
        if (type.kind === 'matrix' && MATRIX_MEMBER.test(name)) {
            const source = object.level < ATOM ? this.temporary(object) : object.text;
            const parts = [...name.matchAll(/_(m?)(\d)(\d)/g)].map(([, zero, row, column]) => `${source}[${Number(row) - (zero ? 0 : 1)}][${Number(column) - (zero ? 0 : 1)}]`);
            return parts.length === 1 ? { text: parts[0], type: FLOAT, level: ATOM } : { text: `${this.print(vector(parts.length))}(${parts.join(', ')})`, type: vector(parts.length), level: ATOM };
        }
        if (type.kind === 'struct') {
            const field = this.structures.get(type.name)!.declaration.fields.find((field) => field.name === name);
            if (!field) return this.fail(`${type.name} has no .${name}`, line);
            return { text: `${wrap(object, ATOM)}.${fieldName(name)}`, type: this.arrayOf(this.type(field.type, line), field.sizes, null, line), level: ATOM };
        }
        if (type.kind === 'texture') {
            if (name === 'tex') return { ...object, type: { ...type, paired: false } };
            if (name === 'samplerstate') return { text: object.sampler ?? '', type: { kind: 'sampler' }, level: ATOM };
            if (name === 'texelSize') return this.call('GraphTexelSize', [this.known(object)], line);
            if (name === 'scaleTranslate') return this.constants([1, 1, 0, 0], vector(4));
            if (name === 'hdrDecode') return this.constants([0, 0, 0, 0], vector(4));
        }
        if (type.kind === 'sampler' && name === 'samplerstate') return object;
        return this.fail(`There is no .${name} here`, line);
    }

    // Calls

    /** An expression that is already translated, to use it as an argument. */
    private known(value: Value): Expr {
        const name = `#${this.scopes.length}:${value.text}`;
        this.scopes[0] ??= new Map();
        this.scopes[0].set(name, { text: value.text, type: value.type, level: value.level, sampler: value.sampler, constant: value.constant });
        return { kind: 'name', name, line: 1 };
    }

    private call(name: string, args: Expr[], line: number): Value {
        if (isBuiltinType(name)) return this.construct(this.type(name, line), args, line);
        if (this.functions.has(name)) return this.callFunction(name, args, line);
        const rewritten = REWRITTEN[name];
        if (rewritten?.body) {
            const scope = new Map(rewritten.parameters.map((parameter, i): [string, Local] => {
                const value = this.expression(args[i]);
                return [parameter, { text: value.text, type: value.type, level: value.level, constant: value.constant }];
            }));
            this.scopes.push(scope);
            const result = this.expression(readExpression(rewritten.body));
            this.scopes.pop();
            return result;
        }
        const elementwise = ELEMENTWISE[name];
        if (elementwise) return this.elementwise(name, elementwise, args.map((arg) => this.expression(arg)), line);
        if (DERIVATIVES[name]) {
            const value = this.expression(args[0]);
            const float = this.convert(value, vector(sizeOf(value.type)), line);
            this.fragmentOnly = true;
            if (this.stage === 'vertex') return this.constants(Array<number>(sizeOf(value.type)).fill(0), float.type);
            return { text: `${DERIVATIVES[name][this.language]}(${float.text})`, type: float.type, level: ATOM };
        }
        return this.special(name, args, line);
    }

    private elementwise(name: string, { names, loose, whole, evaluate }: Elementwise, args: Value[], line: number): Value {
        if (args.length !== evaluate.length && evaluate !== Math.max && evaluate !== Math.min) this.fail(`${name} needs ${evaluate.length} values`, line);
        if (args.some(({ type }) => !isVector(type))) this.fail(`${name} needs numbers`, line);
        const numbers = args.filter(({ literal }) => !literal);
        const kinds = (numbers.length ? numbers : args).map(({ type }) => scalarOf(type));
        const scalar: Scalar = whole && kinds.every((kind) => kind !== 'float') && !args.some(({ type, literal }) => literal && scalarOf(type) === 'float') ? (kinds.includes('uint') ? 'uint' : 'int') : 'float';
        const sizes = args.map(({ type }) => sizeOf(type)).filter((size) => size > 1);
        const size = sizes.length ? Math.min(...sizes) : 1;
        const type = vector(size, scalar);

        if (args.every(({ constant }) => constant) && scalar === 'float') {
            const values = Array.from({ length: size }, (_, i) => evaluate(...args.map(({ constant }) => constant![constant!.length > 1 ? i : 0])));
            if (!values.every(Number.isFinite)) return this.constants(values.map((value) => (Number.isNaN(value) ? 0 : value)), type);
        }
        // With its limits the wrong way round, only HLSL says what it gives
        const [low, high] = args.map((arg) => arg.constant);
        if (name === 'smoothstep' && !(low && high && Array.from({ length: Math.max(low.length, high.length) }).every((_, i) => (low[i] ?? low[0]) < (high[i] ?? high[0])))) return this.callFunction('GraphSmoothRange', args.map((arg) => this.known(this.convert(arg, type, line))), line);

        let allowed = loose?.[this.language] ?? [];
        if (name === 'clamp' || name === 'smoothstep') allowed = allowed.every((i) => sizeOf(args[i].type) === 1) ? allowed : [];
        const texts = args.map((arg, i) => this.convert(arg, allowed.includes(i) && sizeOf(arg.type) === 1 ? vector(1, scalar) : type, line).text);
        // The order does not matter in these two, and GLSL wants the single number last
        if (this.glsl && (name === 'min' || name === 'max') && size > 1 && sizeOf(args[0].type) === 1 && sizeOf(args[1].type) > 1) {
            texts[0] = this.convert(args[1], type, line).text;
            texts[1] = this.convert(args[0], vector(1, scalar), line).text;
        }
        const constant = args.every((arg) => arg.constant) ? Array.from({ length: size }, (_, i) => evaluate(...args.map((arg) => arg.constant![arg.constant!.length > 1 ? i : 0]))) : undefined;
        return { text: `${names[this.language]}(${texts.join(', ')})`, type, level: ATOM, constant };
    }

    private special(name: string, args: Expr[], line: number): Value {
        const values = () => args.map((arg) => this.expression(arg));
        const float = (value: Value, size = sizeOf(value.type)) => this.convert(value, vector(size), line);
        const atom = (text: string, type: Type): Value => ({ text, type, level: ATOM });
        /** Two vectors of the same size. */
        const pair = (): [Value, Value] => {
            const [a, b] = values();
            const sizes = [sizeOf(a.type), sizeOf(b.type)].filter((size) => size > 1);
            const size = sizes.length ? Math.min(...sizes) : 1;
            return [float(a, size), float(b, size)];
        };
        switch (name) {
            case 'saturate': {
                const value = float(values()[0]);
                if (value.constant) return this.constants(value.constant.map((number) => Math.min(Math.max(number, 0), 1)), value.type);
                return atom(this.glsl ? `clamp(${value.text}, 0.0, 1.0)` : `saturate(${value.text})`, value.type);
            }
            case 'fmod': {
                const [a, b] = values();
                return this.binary('%', float(a), float(b), line);
            }
            case 'dot': {
                const [a, b] = pair();
                return sizeOf(a.type) === 1 ? this.binary('*', a, b, line) : atom(`dot(${a.text}, ${b.text})`, FLOAT);
            }
            case 'cross': {
                const [a, b] = values();
                return atom(`cross(${float(a, 3).text}, ${float(b, 3).text})`, vector(3));
            }
            case 'length': {
                const value = float(values()[0]);
                return atom(`${sizeOf(value.type) === 1 ? 'abs' : 'length'}(${value.text})`, FLOAT);
            }
            case 'distance': {
                const [a, b] = pair();
                return atom(`distance(${a.text}, ${b.text})`, FLOAT);
            }
            case 'normalize': {
                const value = float(values()[0]);
                if (sizeOf(value.type) === 1) return atom(`sign(${value.text})`, FLOAT);
                if (value.constant && value.constant.every((number) => number === 0)) return value;
                return atom(`normalize(${value.text})`, value.type);
            }
            case 'reflect': {
                const [a, b] = pair();
                if (sizeOf(a.type) === 1) return this.binary('-', a, this.binary('*', this.number(2), this.binary('*', this.binary('*', b, b, line), a, line), line), line);
                return atom(`reflect(${a.text}, ${b.text})`, a.type);
            }
            case 'refract': {
                const [a, b, eta] = values();
                return atom(`refract(${float(a, 3).text}, ${float(b, 3).text}, ${float(eta, 1).text})`, vector(3));
            }
            case 'mul':
                return this.multiply(...(values() as [Value, Value]), line);
            case 'transpose': {
                const [matrix] = values();
                if (matrix.type.kind !== 'matrix') return this.fail('transpose needs a matrix', line);
                return atom(`transpose(${matrix.text})`, { kind: 'matrix', rows: matrix.type.columns, columns: matrix.type.rows });
            }
            case 'determinant':
                return atom(`determinant(${values()[0].text})`, FLOAT);
            case 'any':
            case 'all': {
                const [value] = values();
                const tests = this.convert(value, vector(sizeOf(value.type), 'bool'), line);
                return sizeOf(tests.type) === 1 ? tests : atom(`${name}(${tests.text})`, vector(1, 'bool'));
            }
            case 'asfloat':
            case 'asuint':
            case 'asint': {
                const [value] = values();
                const type = vector(sizeOf(value.type), name === 'asfloat' ? 'float' : name === 'asuint' ? 'uint' : 'int');
                if (sameType(value.type, type)) return value;
                if (!this.glsl) return atom(`bitcast<${this.print(type)}>(${value.text})`, type);
                if (name === 'asfloat') return atom(`${scalarOf(value.type) === 'uint' ? 'u' : ''}intBitsToFloat(${value.text})`, type);
                if (scalarOf(value.type) !== 'float') return this.convert(value, type, line);
                return atom(`${name === 'asuint' ? 'floatBitsToUint' : 'floatBitsToInt'}(${value.text})`, type);
            }
            case 'countbits':
            case 'reversebits': {
                if (this.glsl) return this.fail(`${name} does not exist in WebGL`, line);
                const [value] = values();
                return atom(`${name === 'countbits' ? 'countOneBits' : 'reverseBits'}(${value.text})`, value.type);
            }
            case 'modf': {
                const value = float(values()[0]);
                this.assign({ kind: 'assign', operator: '=', target: args[1], value: { kind: 'call', name: 'trunc', args: [args[0]], line }, line });
                return this.binary('-', value, this.elementwise('trunc', ELEMENTWISE.trunc, [value], line), line);
            }
            case 'tex2D': {
                const [texture, uv] = values();
                return this.sample(texture, 'plain', uv, [], line);
            }
            case 'tex2Dlod': {
                const [texture, uv] = values();
                return this.sample(texture, 'level', this.member(uv, 'xy', line), [this.member(uv, 'w', line)], line);
            }
            case 'texCUBE': {
                const [texture, direction] = values();
                return this.sample(texture, 'plain', direction, [], line);
            }
            case 'texCUBElod': {
                const [texture, direction] = values();
                return this.sample(texture, 'level', this.member(direction, 'xyz', line), [this.member(direction, 'w', line)], line);
            }
            case 'GraphTextureSize':
                return this.textureSize(values()[0]);
            default:
                return this.fail(`${name} is not defined`, line);
        }
    }

    private multiply(a: Value, b: Value, line: number): Value {
        const [left, right] = [a.type, b.type];
        if (left.kind === 'vector' && right.kind === 'vector') {
            if (left.size === 1 || right.size === 1) return this.binary('*', a, b, line);
            const size = Math.min(left.size, right.size);
            return { text: `dot(${this.convert(a, vector(size), line).text}, ${this.convert(b, vector(size), line).text})`, type: FLOAT, level: ATOM };
        }
        // Written the other way round, because of how matrices are kept. See `printType`
        const level = LEVELS['*'];
        const swapped = (x: Value, y: Value, type: Type): Value => ({ text: `${wrap(y, level)} * ${wrap(x, level + 1)}`, type, level });
        if (left.kind === 'matrix' && right.kind === 'vector') {
            if (right.size === 1) return this.matrixOperation('*', a, b, line);
            return swapped(a, this.convert(b, vector(left.columns), line), vector(left.rows));
        }
        if (left.kind === 'vector' && right.kind === 'matrix') {
            if (left.size === 1) return this.matrixOperation('*', a, b, line);
            return swapped(this.convert(a, vector(right.rows), line), b, vector(right.columns));
        }
        if (left.kind === 'matrix' && right.kind === 'matrix') {
            if (left.columns !== right.rows) return this.fail('These matrices do not fit together', line);
            return swapped(a, b, { kind: 'matrix', rows: left.rows, columns: right.columns });
        }
        return this.fail('mul needs vectors or matrices', line);
    }

    private callFunction(name: string, args: Expr[], line: number): Value {
        const overloads = this.functions.get(name)!;
        // Without the parameter that is returned, unless whoever calls still passes it
        const candidates = overloads
            .map((overload) => {
                const parameters = overload.parameters.filter(({ declaration }) => declaration !== overload.result);
                return { overload, parameters };
            })
            .filter(({ parameters }) => args.length <= parameters.length && parameters.slice(args.length).every(({ declaration }) => declaration.value));
        // Its file is not the one that the graph was made with
        if (!candidates.length) throw Object.assign(new HlslError(`${name} does not take ${args.length} values`, line), { source: overloads[0].source, functionName: name });
        const values = args.map((arg) => (arg.kind === 'list' ? null : this.expression(arg)));
        const cost = (value: Value | null, type: Type): number => {
            if (!value || sameType(value.type, type)) return 0;
            if (value.type.kind !== 'vector' || type.kind !== 'vector') return value.type.kind === type.kind || (type.kind === 'sampler' && value.type.kind === 'texture') ? 1 : 1000;
            const sizes = value.type.size === type.size ? 0 : value.type.size === 1 ? 4 : value.type.size > type.size ? 8 : 1000;
            return sizes + (value.type.scalar === type.scalar ? 0 : 1);
        };
        const { overload, parameters } = candidates
            .map((candidate) => ({ ...candidate, cost: values.reduce((sum, value, i) => sum + cost(value, candidate.parameters[i].type), 0) }))
            .sort((a, b) => a.cost - b.cost)[0];

        const texts: string[] = [];
        parameters.forEach(({ declaration: parameter, type }, i) => {
            const arg = args[i] ?? parameter.value!;
            if (parameter.mode !== 'in') return texts.push(this.reference(arg, type, parameter.mode, line));
            const value = this.coerce(arg, type);
            if (type.kind !== 'texture' && type.kind !== 'sampler') return texts.push(value.text);
            if (this.isAbsent(type)) return;
            if (value.type.kind === 'texture' && this.isAbsent(value.type)) this.fail('A flat texture cannot come from one that is not', line);
            texts.push(value.text);
            if (type.kind === 'texture' && type.paired && !this.glsl) texts.push(value.sampler ?? 'trilinearRepeatSampler');
        });
        const written = this.write(overload, this.stage);
        this.fragmentOnly ||= written.fragmentOnly;
        const type = overload.result ? this.arrayOf(this.type(overload.result.type, line), overload.result.sizes, null, line) : overload.returns;
        return { text: `${written.name}(${texts.join(', ')})`, type, level: ATOM };
    }

    /** What to pass to a parameter that gives a value back. */
    private reference(arg: Expr, type: Type, mode: 'in' | 'out' | 'inout', line: number): string {
        const value = this.expression(arg);
        const local = arg.kind === 'name' ? this.find(arg.name) : undefined;
        if (sameType(value.type, type)) {
            if (this.glsl && !(arg.kind === 'member' && this.isMask(arg) && new Set(arg.name).size !== arg.name.length)) return value.text;
            if (local?.pointer) return local.text;
            if (local) return `&${value.text}`;
        }
        // Through a variable of the right type
        const name = this.localName(`${prettyName(rootName(arg) ?? 'value')}Out${this.before.length + this.after.length || ''}`);
        const initial = mode === 'inout' ? this.convert(value, type, line).text : undefined;
        this.before.push(this.glsl ? `${this.glslVariable(type, name)}${initial ? ` = ${initial}` : ''};` : `var ${name}${initial ? ` = ${initial}` : ` : ${this.print(type)}`};`);
        const saved = this.lines;
        this.lines = [];
        this.store('=', arg, { text: name, type, level: ATOM }, line);
        this.after.push(...this.lines.map((text) => text.trim()));
        this.lines = saved;
        return this.glsl ? name : `&${name}`;
    }

    // Textures

    /** Textures that only exist as a function, and samplers in GLSL, which are part of the texture. */
    private isAbsent(type: Type) {
        return type.kind === 'sampler' ? this.glsl : type.kind === 'texture' && (type.dimension === 'cube' || type.dimension === '3d');
    }

    private textureSize({ text, type }: Value): Value {
        if (type.kind !== 'texture' || this.isAbsent(type)) return this.constants([128, 128], vector(2));
        return { text: this.glsl ? `vec2(textureSize(${text}, 0))` : `vec2f(textureDimensions(${text}))`, type: vector(2), level: ATOM };
    }

    private method(object: Value, name: string, args: Expr[], line: number): Value {
        const { type } = object;
        if (type.kind !== 'texture') return this.fail(`There is no .${name}() here`, line);
        const flat = type.dimension === '2d' || type.dimension === 'array';
        const values = args.map((arg) => this.expression(arg));
        if (name === 'GetTransformedUV') return values[0];
        if (name === 'Load') {
            if (!flat) return this.fail('Only flat textures can be read by pixel', line);
            const at = this.convert(values[0], vector(sizeOf(values[0].type), 'int'), line);
            const uv = this.member(at, 'xy', line).text;
            const level = type.dimension === '2d' && sizeOf(at.type) > 2 ? this.member(at, 'z', line).text : '0';
            return { text: this.glsl ? `texelFetch(${object.text}, ${uv}, ${level})` : `textureLoad(${object.text}, ${uv}, ${level})`, type: vector(4), level: ATOM };
        }
        const mode = ({ Sample: 'plain', SampleLevel: 'level', SampleBias: 'bias', SampleGrad: 'gradient' } as const)[name];
        if (!mode) return this.fail(`.${name}() is not supported`, line);
        // Every texture works with its own sampler too: tex.Sample(uv)
        const [first] = values;
        const own = type.paired && first?.type.kind === 'vector';
        const sampler = own ? undefined : first;
        const [uv, ...rest] = own ? values : values.slice(1);
        const chosen = sampler ? (sampler.type.kind === 'texture' ? sampler.sampler : sampler.text) : object.sampler;
        return this.sample({ ...object, sampler: chosen }, mode, uv, rest, line);
    }

    private sample({ text, type, sampler = 'trilinearRepeatSampler' }: Value, mode: 'plain' | 'level' | 'bias' | 'gradient', at: Value, extra: Value[], line: number): Value {
        if (type.kind !== 'texture') return this.fail('This is not a texture', line);
        const level = mode === 'level' ? this.convert(extra[0], FLOAT, line) : this.number(0);
        // Their stand-ins are part of the library
        if (type.dimension === 'cube') return this.call('GraphSky', [this.known(this.convert(at, vector(3), line)), this.known(level)], line);
        if (type.dimension === '3d') return this.call('GraphVolume', [this.known(this.convert(at, vector(3), line))], line);
        const uv = this.convert(at, vector(2), line).text;
        const result = (glsl: string, wgsl: string, ...more: string[]): Value => ({
            text: this.glsl ? `${glsl}(${[text, uv, ...more].join(', ')})` : `${wgsl}(${[text, sampler, uv, ...more].join(', ')})`,
            type: vector(4),
            level: ATOM
        });
        if (mode === 'level') return result('textureLod', 'textureSampleLevel', level.text);
        if (mode === 'gradient') return result('textureGrad', 'textureSampleGrad', ...extra.slice(0, 2).map((value) => this.convert(value, vector(2), line).text));
        this.fragmentOnly = true;
        if (this.stage === 'vertex') return result('textureLod', 'textureSampleLevel', '0.0');
        if (mode === 'plain') return result('texture', 'textureSample');
        const bias = this.convert(extra[0], FLOAT, line);
        // The vertex shader of WebGL also has this code, and does not accept a bias
        return result('textureGrad', 'textureSampleBias', ...(this.glsl ? ['dFdx', 'dFdy'].map((slope) => `${slope}(${uv}) * exp2(${bias.text})`) : [bias.text]));
    }
}

const expressions = new Map<string, Expr>();

/** Reads one expression on its own. */
function readExpression(source: string): Expr {
    let value = expressions.get(source);
    if (!value) {
        const { declarations } = parse(tokenize(`float value() { return ${source}; }`), new Set());
        value = ((declarations[0] as FunctionDeclaration).body[0] as Extract<Statement, { kind: 'return' }>).value!;
        expressions.set(source, value);
    }
    return value;
}

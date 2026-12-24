import type { SourcePart } from '../compose';
import { maskComments } from '../inspect';
import type { Diagnostic } from '../types';

/**
 * WGSL has no preprocessor, so this gives it the useful part of the one in GLSL: #define without parameters,
 * #if, #ifdef, #ifndef, #elif (or #elseif), #else and #endif. Lines are blanked and never removed, so errors
 * keep pointing at the right place.
 */

const DIRECTIVE = /^\s*#\s*(define|undef|ifdef|ifndef|if|elif|elseif|else|endif)\b\s*(.*)$/;
/** Defines can use other defines, but not forever. */
const MAX_DEPTH = 16;

interface Branch {
    /** Whether the code around the #if runs. */
    outer: boolean;
    active: boolean;
    /** Some branch already ran. */
    taken: boolean;
    passId: string;
    line: number;
}

type Defines = Map<string, string>;

function expand(text: string, defines: Defines): string {
    if (!defines.size) return text;
    for (let depth = 0; depth < MAX_DEPTH; depth++) {
        const next = text.replace(/(?<![\w.])[A-Za-z_]\w*/g, (name) => defines.get(name) ?? name);
        if (next === text) break;
        text = next;
    }
    return text;
}

/** Whether a condition is true. Names that are not defined count as 0. */
export const evaluate = (condition: string, defines: Defines): boolean => calculate(condition, defines) !== 0;

/** The value of an expression with numbers, with the usual precedence. */
export function calculate(condition: string, defines: Defines): number {
    const known = condition.replace(/\bdefined\s*(\(\s*(\w+)\s*\)|(\w+))/g, (_, _all, inside: string, alone: string) => (defines.has(inside ?? alone) ? '1' : '0'));
    const tokens = expand(known, defines).match(/\d+\.?\d*|\.\d+|\w+|&&|\|\||[=!<>]=|[<>!()+\-*/%]|\S/g) ?? [];
    let at = 0;
    const LEVELS = [['||'], ['&&'], ['==', '!='], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/', '%']];

    const apply = (operator: string, a: number, b: number): number => {
        switch (operator) {
            case '||': return Number(a !== 0 || b !== 0);
            case '&&': return Number(a !== 0 && b !== 0);
            case '==': return Number(a === b);
            case '!=': return Number(a !== b);
            case '<': return Number(a < b);
            case '>': return Number(a > b);
            case '<=': return Number(a <= b);
            case '>=': return Number(a >= b);
            case '+': return a + b;
            case '-': return a - b;
            case '*': return a * b;
            case '/': return a / b;
            default: return a % b;
        }
    };
    const value = (): number => {
        const token = tokens[at++];
        if (token === '!') return Number(value() === 0);
        if (token === '-') return -value();
        if (token === '(') {
            const inside = level(0);
            if (tokens[at++] !== ')') throw new Error('Missing )');
            return inside;
        }
        if (token === 'true') return 1;
        if (token !== undefined && /^[\d.]/.test(token)) return Number(token);
        if (token !== undefined && /^\w/.test(token)) return 0;
        throw new Error(token ? `Unexpected ${token}` : 'Missing condition');
    };
    const level = (index: number): number => {
        if (index === LEVELS.length) return value();
        let result = level(index + 1);
        while (LEVELS[index].includes(tokens[at])) result = apply(tokens[at++], result, level(index + 1));
        return result;
    };

    const result = level(0);
    if (at < tokens.length) throw new Error(`Unexpected ${tokens[at]}`);
    return result;
}

/** Defines from one part reach the next ones, so Common can hold the settings of every pass. */
export function preprocess(parts: SourcePart[], given: Record<string, number> = {}): { parts: SourcePart[]; diagnostics: Diagnostic[] } {
    const names = Object.keys(given);
    if (!parts.some(({ text }) => text.includes('#') || names.some((name) => text.includes(name)))) return { parts, diagnostics: [] };

    const defines: Defines = new Map(names.map((name) => [name, String(given[name])]));
    const diagnostics: Diagnostic[] = [];
    const result = parts.map(({ text, passId = '' }) => {
        const lines = text.split('\n');
        const masked = maskComments(text).split('\n');
        const branches: Branch[] = [];
        const active = () => branches.at(-1)?.active ?? true;

        for (let i = 0; i < lines.length; i++) {
            const line = i + 1;
            const report = (message: string) => diagnostics.push({ passId, line, column: 1, message });
            const match = DIRECTIVE.exec(masked[i]);
            if (!match) {
                lines[i] = active() ? expand(lines[i], defines) : '';
                continue;
            }
            const [, directive, content] = match;
            let argument = content.trim();
            lines[i] = '';
            while (argument.endsWith('\\') && i + 1 < lines.length) {
                argument = `${argument.slice(0, -1).trimEnd()} ${masked[++i].trim()}`;
                lines[i] = '';
            }
            const test = () => {
                try {
                    if (directive === 'ifdef') return defines.has(argument);
                    if (directive === 'ifndef') return !defines.has(argument);
                    return evaluate(argument, defines);
                } catch (error) {
                    report(`This condition is not valid: ${(error as Error).message}`);
                    return false;
                }
            };

            const branch = branches.at(-1);
            if (directive === 'define' || directive === 'undef') {
                if (!active()) continue;
                const [, name, parameters, value] = /^(\w+)(\()?\s*(.*)$/.exec(argument) ?? [];
                if (!name) report(`#${directive} needs a name`);
                else if (parameters) report('#define with parameters does not work in WGSL. Write a function instead');
                else if (directive === 'undef') defines.delete(name);
                else defines.set(name, value.trim());
            } else if (directive.startsWith('if')) {
                const outer = active();
                const passes = outer && test();
                branches.push({ outer, active: passes, taken: passes, passId, line });
            } else if (!branch) {
                report(`#${directive} without an #if`);
            } else if (directive === 'endif') {
                branches.pop();
            } else {
                branch.active = branch.outer && !branch.taken && (directive === 'else' || test());
                branch.taken ||= branch.active;
            }
        }
        for (const { passId, line } of branches) diagnostics.push({ passId, line, column: 1, message: 'This #if has no #endif' });
        return { text: lines.join('\n'), passId };
    });
    return { parts: result, diagnostics };
}

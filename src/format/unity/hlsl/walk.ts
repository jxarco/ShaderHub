import type { Expr, Statement } from './syntax';

/** Visits every expression, the outer ones first. */
export function walk(statements: Statement[], visit: (expression: Expr) => void): void {
    const expression = (value: Expr | null | undefined) => value && walkExpression(value, visit);
    for (const statement of statements) {
        switch (statement.kind) {
            case 'declare':
                for (const { value, sizes } of statement.variables) {
                    expression(value);
                    sizes.forEach(expression);
                }
                break;
            case 'expression':
                expression(statement.value);
                break;
            case 'if':
                expression(statement.test);
                walk(statement.yes, visit);
                walk(statement.no ?? [], visit);
                break;
            case 'for':
                walk(statement.start, visit);
                expression(statement.test);
                statement.steps.forEach(expression);
                walk(statement.body, visit);
                break;
            case 'while':
                expression(statement.test);
                walk(statement.body, visit);
                break;
            case 'switch':
                expression(statement.value);
                for (const { labels, body } of statement.cases) {
                    labels.forEach(expression);
                    walk(body, visit);
                }
                break;
            case 'return':
                expression(statement.value);
                break;
            case 'block':
                walk(statement.body, visit);
                break;
        }
    }
}

export function walkExpression(value: Expr, visit: (expression: Expr) => void): void {
    visit(value);
    const next = (child: Expr) => walkExpression(child, visit);
    switch (value.kind) {
        case 'unary':
        case 'cast':
            return next(value.value);
        case 'step':
            return next(value.target);
        case 'binary':
            next(value.left);
            return next(value.right);
        case 'assign':
            next(value.target);
            return next(value.value);
        case 'choose':
            next(value.test);
            next(value.yes);
            return next(value.no);
        case 'call':
            return value.args.forEach(next);
        case 'method':
            next(value.object);
            return value.args.forEach(next);
        case 'member':
            return next(value.object);
        case 'index':
            next(value.object);
            return next(value.index);
        case 'list':
            return value.items.forEach(next);
    }
}

/** The variable that "a.b[i].xy" belongs to. */
export function rootName(value: Expr): string | null {
    if (value.kind === 'member' || value.kind === 'index') return rootName(value.object);
    return value.kind === 'name' ? value.name : null;
}

/** How many times a name shows up. */
export function countName(statements: Statement[], name: string): number {
    let count = 0;
    walk(statements, (value) => {
        if (value.kind === 'name' && value.name === name) count++;
    });
    return count;
}

/** The same statements with another one in place of each return. Declarations inside functions do not exist, so that is all of them. */
export function mapReturns(statements: Statement[], change: (statement: Extract<Statement, { kind: 'return' }>) => Statement): Statement[] {
    const inside = (body: Statement[]) => mapReturns(body, change);
    return statements.map((statement): Statement => {
        switch (statement.kind) {
            case 'return':
                return change(statement);
            case 'if':
                return { ...statement, yes: inside(statement.yes), no: statement.no && inside(statement.no) };
            case 'for':
            case 'while':
            case 'block':
                return { ...statement, body: inside(statement.body) };
            case 'switch':
                return { ...statement, cases: statement.cases.map(({ labels, body }) => ({ labels, body: inside(body) })) };
            default:
                return statement;
        }
    });
}

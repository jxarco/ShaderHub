import { StateEffect, StateField, type ChangeDesc, type EditorState, type Extension } from '@codemirror/state';
import { Decoration, EditorView, type DecorationSet } from '@codemirror/view';
import { expressionAt, inspectableNames, type Range } from '@/engine/inspect';

/** While on, the expression under the cursor is the one being inspected. */
export const setInspecting = StateEffect.define<boolean>();

interface InspectState {
    on: boolean;
    target: Range | null;
    decorations: DecorationSet;
}

const nameMark = Decoration.mark({ class: 'cm-inspectable' });
const targetMark = Decoration.mark({ class: 'cm-inspected' });

function decorate(state: EditorState, target: Range | null): DecorationSet {
    const code = state.doc.toString();
    const marks = inspectableNames(code).map(({ from, to }) => nameMark.range(from, to));
    if (target) marks.push(targetMark.range(target.from, target.to));
    return Decoration.set(marks, true);
}

/** Follows the target through an edit, including letters added to either end. Null once it is deleted. */
function follow(target: Range, changes: ChangeDesc, code: string): Range | null {
    let from = changes.mapPos(target.from, 1);
    let to = changes.mapPos(target.to, -1);
    if (from >= to) return null;
    from -= /\w*$/.exec(code.slice(0, from))![0].length;
    to += /^\w*/.exec(code.slice(to))![0].length;
    return { from, to };
}

export const inspectField = StateField.define<InspectState>({
    create: () => ({ on: false, target: null, decorations: Decoration.none }),
    update(value, transaction) {
        const { state, docChanged, selection, changes } = transaction;
        const on = transaction.effects.findLast((effect) => effect.is(setInspecting))?.value ?? value.on;
        if (!on) return value.on ? { on, target: null, decorations: Decoration.none } : value;
        if (value.on && !docChanged && !selection) return value;

        // Moving the cursor picks a target. Typing does not: you keep watching the same thing
        const code = state.doc.toString();
        const kept = value.target && (docChanged ? follow(value.target, changes, code) : value.target);
        const target = docChanged && kept ? kept : (expressionAt(code, state.selection.main) ?? kept);
        return { on, target, decorations: decorate(state, target) };
    },
    provide: (field) => EditorView.decorations.from(field, ({ decorations }) => decorations)
});

export function inspectExtension(events: { onStart: () => void }): Extension {
    return [
        inspectField,
        EditorView.domEventHandlers({
            // The click still moves the cursor, which picks the target
            mousedown(event) {
                if (event.altKey && event.button === 0) events.onStart();
                return false;
            }
        }),
        EditorView.theme({
            '.cm-inspectable': { textDecoration: 'underline dotted var(--muted-foreground)', textUnderlineOffset: '4px' },
            '.cm-inspected, .cm-inspected *': { backgroundColor: 'var(--inspect)', color: 'var(--inspect-foreground) !important', textDecoration: 'none' },
            '.cm-inspected': { borderRadius: '3px', boxShadow: '0 0 0 2px var(--inspect)' }
        })
    ];
}

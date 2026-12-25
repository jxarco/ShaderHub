import { StateEffect, StateField, type Extension, type Text } from '@codemirror/state';
import { Decoration, EditorView, WidgetType, type DecorationSet } from '@codemirror/view';
import { formatValue } from './format-value';
import type { ValueType } from '@/engine/inspect';

/** What a line of code gives, for one pixel. */
export interface LineValue {
    /** 1-based. */
    line: number;
    type: ValueType;
    values: number[];
}

export const setLineValues = StateEffect.define<LineValue[]>();

const toByte = (value: number) => Math.round(Math.min(1, Math.max(0, value)) * 255);

class ValuesWidget extends WidgetType {
    constructor(private readonly value: LineValue) {
        super();
    }

    override eq(other: ValuesWidget) {
        return JSON.stringify(other.value) === JSON.stringify(this.value);
    }

    toDOM(): HTMLElement {
        const { type, values } = this.value;
        const box = document.createElement('span');
        box.className = 'cm-values';
        if (values.length >= 3) {
            const color = document.createElement('i');
            color.style.backgroundColor = `rgb(${values.slice(0, 3).map(toByte).join(' ')})`;
            box.append(color);
        }
        box.append(values.map((value) => formatValue(Math.abs(value) < 0.005 ? 0 : value, type.kind, 2)).join(' '));
        return box;
    }
}

const decorate = (doc: Text, values: LineValue[]): DecorationSet =>
    Decoration.set(values.filter(({ line }) => line <= doc.lines).map((value) => Decoration.widget({ widget: new ValuesWidget(value), side: 2 }).range(doc.line(value.line).to)));

const theme = EditorView.theme({
    '.cm-values': { display: 'inline-flex', alignItems: 'center', gap: '5px', marginLeft: '10px', padding: '0 5px', borderRadius: '5px', fontSize: '12px', lineHeight: '18px', whiteSpace: 'pre', color: 'var(--inspect)', backgroundColor: 'color-mix(in srgb, var(--inspect) 11%, transparent)' },
    // Next to the code they would be out of sight. The editor leaves an empty line after them, which the margin takes back
    '@media (max-width: 639px)': { '.cm-values': { display: 'flex', width: 'fit-content', margin: '0 0 -17px' } },
    '.cm-values i': { width: '10px', height: '10px', borderRadius: '3px', border: '1px solid color-mix(in srgb, var(--foreground) 25%, transparent)' }
});

export const valuesExtension: Extension = [
    StateField.define<DecorationSet>({
        create: () => Decoration.none,
        update(decorations, { effects, changes, state }) {
            const values = effects.findLast((effect) => effect.is(setLineValues));
            // While you type they stay next to their line, until the new ones arrive
            return values ? decorate(state.doc, values.value) : decorations.map(changes);
        },
        provide: (field) => EditorView.decorations.from(field)
    }),
    theme
];

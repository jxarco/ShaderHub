import { EditorState, type TransactionSpec } from '@codemirror/state';
import { describe, expect, it } from 'vitest';
import { inspectField, setInspecting } from './inspect-extension';

const CODE = 'fn f() { let glow = a; let b = c; }';

function edit(...steps: ((code: string) => TransactionSpec)[]) {
    let state = EditorState.create({ doc: CODE, extensions: inspectField, selection: { anchor: CODE.indexOf('glow') } });
    state = state.update({ effects: setInspecting.of(true) }).state;
    for (const step of steps) state = state.update(step(state.doc.toString())).state;
    const { target } = state.field(inspectField);
    return target && state.sliceDoc(target.from, target.to);
}

const type = (after: string, text: string) => (code: string) => {
    const at = code.indexOf(after) + after.length;
    return { changes: { from: at, insert: text }, selection: { anchor: at + text.length } };
};

describe('what is inspected while editing', () => {
    it('starts with the name under the cursor', () => expect(edit()).toBe('glow'));

    it('stays the same when typing somewhere else', () => {
        expect(edit(type('= a;', ' x'))).toBe('glow');
        expect(edit(type('fn f() {', ' let z = 1.0;'))).toBe('glow');
    });

    it('follows the name as it is renamed', () => {
        expect(edit(type('glow', 'ing'))).toBe('glowing');
        expect(edit(type('let ', 'my'))).toBe('myglow');
    });

    it('changes when the cursor moves to another name, but not to something without a value', () => {
        expect(edit((code) => ({ selection: { anchor: code.indexOf('c;') } }))).toBe('c');
        expect(edit((code) => ({ selection: { anchor: code.indexOf('fn') } }))).toBe('glow');
    });

    it('ends when the code is deleted', () => {
        expect(edit((code) => ({ changes: { from: code.indexOf('let glow'), to: code.indexOf('let b') } }))).toBeNull();
    });

    it('is off by default', () => {
        expect(EditorState.create({ doc: CODE, extensions: inspectField }).field(inspectField).target).toBeNull();
    });
});

import { autocompletion, closeBrackets, closeBracketsKeymap, completionKeymap } from '@codemirror/autocomplete';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { bracketMatching, indentOnInput, indentUnit } from '@codemirror/language';
import { lintGutter, setDiagnostics } from '@codemirror/lint';
import { highlightSelectionMatches, searchKeymap } from '@codemirror/search';
import { EditorState, Prec } from '@codemirror/state';
import { drawSelection, EditorView, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers } from '@codemirror/view';
import { useEffect, useImperativeHandle, useRef, type Ref } from 'react';
import type { Diagnostic } from '@/engine/types';
import type { InspectTarget } from '@/engine/inspect';
import type { Edit } from '@/format/declarations';
import type { Language, Pass } from '@/format/project';
import { joinsLast, snippetCompletion } from '@/snippets/completion';
import { controlExtension } from './control-extension';
import { inspectExtension, inspectField, setInspecting } from './inspect-extension';
import { shaderLanguage } from './shader-language';
import { setLineValues, valuesExtension, type LineValue } from './values-extension';

const theme = EditorView.theme({
    '&': { height: '100%', fontSize: '13px', color: 'var(--foreground)', backgroundColor: 'transparent' },
    '&.cm-focused': { outline: 'none' },
    '.cm-scroller': { fontFamily: 'var(--font-mono)', lineHeight: '1.7' },
    '.cm-content': { padding: '10px 0', caretColor: 'var(--foreground)' },
    '.cm-cursor': { borderLeftColor: 'var(--foreground)' },
    '.cm-gutters': { backgroundColor: 'var(--card)', color: 'var(--muted-foreground)', border: 'none' },
    '.cm-lineNumbers .cm-gutterElement': { minWidth: '36px', paddingRight: '12px' },
    '.cm-activeLine, .cm-activeLineGutter': { backgroundColor: 'color-mix(in srgb, var(--foreground) 5%, transparent)' },
    '.cm-selectionBackground, &.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground': { backgroundColor: 'color-mix(in srgb, var(--ring) 30%, transparent)' },
    '.cm-selectionMatch': { backgroundColor: 'color-mix(in srgb, var(--ring) 16%, transparent)' },
    '&.cm-focused .cm-matchingBracket': { backgroundColor: 'color-mix(in srgb, var(--ring) 30%, transparent)' },
    '.cm-tooltip, .cm-panels': { backgroundColor: 'var(--popover)', color: 'var(--popover-foreground)', borderColor: 'var(--border)' },
    '.cm-tooltip-autocomplete > ul': { fontFamily: 'var(--font-mono)' },
    '.cm-tooltip-autocomplete > ul > li[aria-selected]': { backgroundColor: 'var(--accent)', color: 'var(--accent-foreground)' },
    '.cm-tooltip.cm-completionInfo': { padding: '0', overflow: 'hidden', borderRadius: '10px' },
    '.cm-snippetField': { backgroundColor: 'color-mix(in srgb, var(--ring) 16%, transparent)', borderRadius: '3px' },
    '.cm-snippet-info': { width: '240px', whiteSpace: 'normal', fontFamily: 'var(--font-sans)', fontSize: '13px', lineHeight: '1.45' },
    '.cm-snippet-info img': { display: 'block', width: '100%', aspectRatio: '16 / 9', objectFit: 'cover' },
    '.cm-snippet-info code': { display: 'block', padding: '8px 10px 0', fontFamily: 'var(--font-mono)', fontSize: '12px', overflowWrap: 'break-word' },
    '.cm-snippet-info p': { padding: '4px 10px 10px', color: 'var(--muted-foreground)' },
    '.cm-diagnostic': { fontFamily: 'var(--font-sans)', padding: '6px 10px', borderLeft: 'none' },
    '.cm-textfield': { backgroundColor: 'var(--background)', borderColor: 'var(--input)' },
    '.cm-button': { backgroundImage: 'none', backgroundColor: 'var(--secondary)', borderColor: 'var(--border)' }
});

export interface CodeEditorHandle {
    /**
     * Changes the code of a pass, open or not, as one more step that can be undone. Several in a row are the same step.
     * False when that pass was never opened, so nobody but the project has its code.
     */
    edit: (passId: string, change: (code: string) => Edit | null) => boolean;
    /** Selects part of the open pass, and goes there. */
    reveal: (from: number, to: number) => void;
    /** Changes the open pass, and shows what changed without moving the cursor. False when there is nothing to change. */
    insert: (change: (code: string, cursor: number) => Edit | null) => boolean;
    /** The selected code, or an empty text. */
    selected: () => string;
}

interface Props {
    ref?: Ref<CodeEditorHandle>;
    pass: Pass;
    language: Language;
    diagnostics: Diagnostic[];
    inspecting: boolean;
    /** Names that this pass has without defining them. With this, the editor also suggests the snippet library. */
    present?: ReadonlySet<string>;
    onChange: (passId: string, code: string) => void;
    onCursor: (position: { line: number; column: number; selected: boolean }) => void;
    /** What to inspect, as the cursor and the code change. */
    onInspect: (target: InspectTarget | null) => void;
    onToggleInspecting: (on?: boolean) => void;
    /** Selects this part of the code. Pass a new object to select it again. */
    selection?: { from: number; to: number } | null;
    /** What each line gives, written after it. */
    values?: LineValue[] | null;
}

/** One view for every pass. Each pass keeps its own cursor and undo history. */
export function CodeEditor({ ref, pass, language, diagnostics, inspecting, present, onChange, onCursor, onInspect, onToggleInspecting, selection, values = null }: Props) {
    const host = useRef<HTMLDivElement>(null);
    const view = useRef<EditorView>(null);
    const shown = useRef('');
    const states = useRef(new Map<string, EditorState>());
    const callbacks = useRef({ present, onChange, onCursor, onInspect, onToggleInspecting });
    useEffect(() => {
        callbacks.current = { present, onChange, onCursor, onInspect, onToggleInspecting };
    });

    useEffect(() => {
        const editor = new EditorView({ parent: host.current! });
        const saved = states.current;
        view.current = editor;
        return () => {
            editor.destroy();
            saved.clear();
            view.current = null;
            shown.current = '';
        };
    }, []);

    useImperativeHandle(ref, () => ({
        edit(passId, change) {
            const open = view.current && shown.current === passId;
            const state = open ? view.current!.state : states.current.get(passId);
            if (!state) return false;
            const changes = change(state.doc.toString());
            if (!changes) return true;
            if (open) {
                view.current!.dispatch({ changes });
            } else {
                const next = state.update({ changes }).state;
                states.current.set(passId, next);
                callbacks.current.onChange(passId, next.doc.toString());
            }
            return true;
        },
        reveal(from, to) {
            view.current?.dispatch({ selection: { anchor: from, head: to }, scrollIntoView: true });
            view.current?.focus();
        },
        insert(change) {
            const editor = view.current;
            const changes = editor && change(editor.state.doc.toString(), editor.state.selection.main.head);
            if (!changes) return false;
            editor.dispatch({ changes, effects: EditorView.scrollIntoView(changes.from, { y: 'start', yMargin: 24 }), userEvent: 'input' });
            return true;
        },
        selected() {
            const { state } = view.current!;
            return state.sliceDoc(state.selection.main.from, state.selection.main.to);
        }
    }), []);

    // Swap the document when another pass is selected
    const { id, code, name } = pass;
    const suggesting = Boolean(present);
    useEffect(() => {
        const editor = view.current;
        if (!editor || shown.current === id) return;
        if (shown.current) states.current.set(shown.current, editor.state);
        shown.current = id;
        editor.setState(
            states.current.get(id) ??
                EditorState.create({
                    doc: code,
                    extensions: [
                        lineNumbers(),
                        lintGutter(),
                        history({ joinToEvent: (transaction, isAdjacent) => isAdjacent || transaction.annotation(joinsLast) === true }),
                        drawSelection(),
                        indentUnit.of('    '),
                        EditorState.tabSize.of(4),
                        indentOnInput(),
                        bracketMatching(),
                        closeBrackets(),
                        autocompletion(),
                        highlightActiveLine(),
                        highlightActiveLineGutter(),
                        highlightSelectionMatches(),
                        keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...searchKeymap, ...historyKeymap, ...completionKeymap, indentWithTab]),
                        // Above the default keymap, which uses the same shortcut to select code
                        Prec.high(keymap.of([{ key: 'Mod-i', run: () => (callbacks.current.onToggleInspecting(), true) }])),
                        inspectExtension({ onStart: () => callbacks.current.onToggleInspecting(true) }),
                        shaderLanguage(language),
                        controlExtension(language),
                        valuesExtension,
                        suggesting ? snippetCompletion(language, () => callbacks.current.present ?? new Set()) : [],
                        theme,
                        EditorView.contentAttributes.of({ 'aria-label': `${name} pass code` }),
                        EditorView.updateListener.of((update) => {
                            if (update.docChanged) callbacks.current.onChange(id, update.state.doc.toString());
                            if (update.docChanged || update.selectionSet) report(update.state);
                            const { on, target } = update.state.field(inspectField);
                            // Null while on means the inspected code was deleted
                            if (on && target !== update.startState.field(inspectField).target) callbacks.current.onInspect(target && { passId: id, ...target });
                        })
                    ]
                })
        );
        report(editor.state);

        function report(state: EditorState) {
            const { head, empty } = state.selection.main;
            const line = state.doc.lineAt(head);
            callbacks.current.onCursor({ line: line.number, column: head - line.from + 1, selected: !empty });
        }
    }, [id, code, name, language, suggesting]);

    // After the swap above, so it also reaches the pass just shown
    useEffect(() => {
        const editor = view.current;
        const field = editor?.state.field(inspectField, false);
        if (!editor || !field) return;
        if (field.on !== inspecting) editor.dispatch({ effects: setInspecting.of(inspecting) });
        // Coming back to a pass that was already being inspected
        else if (field.on && field.target) callbacks.current.onInspect({ passId: id, ...field.target });
    }, [inspecting, id]);

    useEffect(() => {
        const editor = view.current;
        if (editor && selection && selection.to <= editor.state.doc.length) editor.dispatch({ selection: { anchor: selection.from, head: selection.to }, scrollIntoView: false });
    }, [selection]);

    useEffect(() => view.current?.dispatch({ effects: setLineValues.of(values ?? []) }), [values, id]);

    useEffect(() => {
        const editor = view.current;
        if (!editor) return;
        const { doc } = editor.state;
        const marks = diagnostics
            .filter(({ passId }) => passId === id)
            .map(({ line: number, column, message }) => {
                const line = doc.line(Math.min(number, doc.lines));
                const from = Math.min(line.from + column - 1, line.to);
                const word = /^\w+/.exec(doc.sliceString(from, line.to));
                // WebGL only reports the line, so mark all of it
                return column > 1 ? { from, to: from + (word?.[0].length ?? 0), severity: 'error' as const, message } : { from: line.from, to: line.to, severity: 'error' as const, message };
            });
        editor.dispatch(setDiagnostics(editor.state, marks));
    }, [diagnostics, id]);

    return <div ref={host} className="h-full min-h-0 overflow-hidden" />;
}

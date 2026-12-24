import { pickedCompletion, snippet, type Completion, type CompletionContext, type CompletionResult } from '@codemirror/autocomplete';
import { Annotation, EditorState, type Extension } from '@codemirror/state';
import type { EditorView } from '@codemirror/view';
import type { Language } from '@/format/project';
import { catalog, CONSTANTS } from './catalog';
import { collect, insertion, readDefinitions, type Definition, type Library } from './definitions';
import { fullLibrary } from './local-snippets';
import { snippetPicture } from './pictures';
import { SNIPPETS } from './snippets';

/** Suggests the functions of the library, and adds them to the pass when they are picked. */

const CARD_OF = new Map(SNIPPETS.flatMap(({ id, functions }) => functions.map((name) => [name, id])));
/** The rest of the catalog only exists for others to use. */
const isSuggested = (name: string, language: Language) => CARD_OF.has(name) || CONSTANTS.includes(name) || !catalog(language).has(name);

function describe({ name, signature, description }: Definition): HTMLElement {
    const box = document.createElement('div');
    box.className = 'cm-snippet-info';
    const picture = snippetPicture(CARD_OF.get(name) ?? '');
    if (picture) {
        const image = document.createElement('img');
        image.src = picture;
        image.alt = '';
        box.append(image);
    }
    const code = document.createElement('code');
    code.textContent = signature;
    box.append(code);
    if (description) box.append(Object.assign(document.createElement('p'), { textContent: description }));
    return box;
}

/** Marks a change that is undone together with the one before it. */
export const joinsLast = Annotation.define<boolean>();

/** Writes the call, with Tab to go through its arguments, and everything it needs above the function where it goes. */
function add({ name, kind, parameters }: Definition, language: Language, library: Library, present: ReadonlySet<string>) {
    return (view: EditorView, completion: Completion, from: number, to: number) => {
        const { doc } = view.state;
        const code = doc.toString();
        const missing = collect([name], library, new Set([...present, ...readDefinitions(code, language).map((definition) => definition.name)]));
        const place = insertion(code, from, missing, language);
        // After the last function there is nothing to go above of, except this line
        const line = doc.lineAt(from).from;
        const above = place && place.from > line ? { from: line, to: line, insert: `${place.insert.trim()}\n\n` } : place;

        if (kind === 'function' && doc.sliceString(to, to + 1) !== '(') {
            snippet(`${name}(${parameters.map((parameter) => `\${${parameter}}`).join(', ')})`)(view, completion, from, to);
        } else {
            view.dispatch({ changes: { from, to, insert: name }, selection: { anchor: from + name.length }, userEvent: 'input.complete', annotations: pickedCompletion.of(completion) });
        }
        // It goes above, so its place is still the same
        if (above) view.dispatch({ changes: above, annotations: joinsLast.of(true), scrollIntoView: true });
    };
}

/** What Common defines is already there for every pass. */
export function snippetCompletion(language: Language, common: () => ReadonlySet<string>): Extension {
    const source = (context: CompletionContext): CompletionResult | null => {
        const word = context.matchBefore(/[A-Za-z_]\w*/);
        const line = context.state.doc.lineAt(context.pos);
        const before = line.text.slice(0, context.pos - line.from);
        // Not in a comment, in a field, or where something gets its name
        if (!word || before.includes('//') || /(?:\.\w*|\b(?:fn|let|var|const|struct|float|int|uint|bool|vec[234]|mat[234])\s+\w*)$/.test(before)) return null;
        const present = common();
        const own = new Set(readDefinitions(context.state.doc.toString(), language).map(({ name }) => name));
        const library = fullLibrary(language);
        return {
            from: word.from,
            validFor: /^\w*$/,
            options: [...library.values()]
                .filter(({ name, kind }) => kind !== 'struct' && !own.has(name) && isSuggested(name, language))
                .map((definition) => ({
                    label: definition.name,
                    detail: definition.kind === 'function' ? `(${definition.parameters.join(', ')})` : '',
                    type: definition.kind === 'function' ? 'function' : 'constant',
                    info: () => describe(definition),
                    apply: add(definition, language, library, present)
                }))
        };
    };
    return EditorState.languageData.of(() => [{ autocomplete: source }]);
}

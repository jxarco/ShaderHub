import { completeAnyWord, completeFromList, type Completion, type CompletionSource } from '@codemirror/autocomplete';
import { HighlightStyle, LanguageSupport, StreamLanguage, syntaxHighlighting, type StringStream } from '@codemirror/language';
import { tags } from '@lezer/highlight';
import type { Language } from '@/format/project';
import { NUMBER, UNIFORMS, VOCABULARY, wordKinds } from './vocabulary';

function createParser(language: Language) {
    const kinds = wordKinds(language);
    return StreamLanguage.define<{ comment: boolean }>({
        name: language,
        startState: () => ({ comment: false }),
        token(stream: StringStream, state) {
            if (state.comment || stream.match('/*')) {
                state.comment = !stream.match(/^.*?\*\//);
                if (state.comment) stream.skipToEnd();
                return 'comment';
            }
            if (stream.eatSpace()) return null;
            if (stream.match('//')) {
                stream.skipToEnd();
                return 'comment';
            }
            if (stream.match(/^[#@][a-zA-Z_]+/)) return 'keyword';
            // A field such as in.normal is never a keyword or a function
            if (stream.match(/^\.[a-zA-Z_]\w*/)) return null;
            if (stream.match(NUMBER)) return 'number';
            const word = stream.match(/^[a-zA-Z_]\w*/) as RegExpMatchArray | null;
            if (word) return kinds.get(word[0]) ?? null;
            stream.next();
            return null;
        },
        tokenTable: { uniform: tags.special(tags.variableName), function: tags.standard(tags.variableName) },
        languageData: {
            commentTokens: { line: '//', block: { open: '/*', close: '*/' } },
            closeBrackets: { brackets: ['(', '[', '{'] },
            indentOnInput: /^\s*\}$/
        }
    });
}

// Colors live in index.css so both themes share this style
const highlighting = syntaxHighlighting(
    HighlightStyle.define([
        { tag: tags.keyword, color: 'var(--code-keyword)' },
        { tag: tags.typeName, color: 'var(--code-type)' },
        { tag: tags.number, color: 'var(--code-number)' },
        { tag: tags.comment, color: 'var(--code-comment)' },
        { tag: tags.special(tags.variableName), color: 'var(--code-uniform)' },
        { tag: tags.standard(tags.variableName), color: 'var(--code-builtin)' }
    ])
);

/** Comments are for people, and for addresses: nothing to suggest there. The same goes for numbers. */
const inCode =
    (source: CompletionSource): CompletionSource =>
    (context) =>
        /\/\/|(?<![\w.])[\d.][\w.]*$/.test(context.state.sliceDoc(context.state.doc.lineAt(context.pos).from, context.pos)) ? null : source(context);

function createSupport(language: Language) {
    const parser = createParser(language);
    const { keywords, types, functions } = VOCABULARY[language];
    const options: Completion[] = [
        ...UNIFORMS.map((label) => ({ label, type: 'variable', boost: 2 })),
        ...functions.map((label) => ({ label, type: 'function', boost: 1 })),
        ...types.map((label) => ({ label, type: 'type' })),
        ...keywords.map((label) => ({ label, type: 'keyword' }))
    ];
    return new LanguageSupport(parser, [
        highlighting,
        parser.data.of({ autocomplete: inCode(completeFromList(options)) }),
        parser.data.of({ autocomplete: inCode(completeAnyWord) })
    ]);
}

const SUPPORT: Record<Language, LanguageSupport> = { wgsl: createSupport('wgsl'), glsl: createSupport('glsl') };

export const shaderLanguage = (language: Language) => SUPPORT[language];

import { createContext, use } from 'react';

export const LookContext = createContext<(code: string) => void>(() => {});

/** Code inside the text. Clicking it shows its value on the model. */
export function Look({ children }: { children: string }) {
    const look = use(LookContext);
    return (
        <button
            type="button"
            title="See its value on the model"
            onClick={() => look(children)}
            className="rounded-[5px] bg-secondary px-1.5 py-0.5 font-mono text-[0.88em] underline decoration-muted-foreground decoration-dotted underline-offset-4 outline-none hover:bg-inspect hover:text-inspect-foreground focus-visible:ring-3 focus-visible:ring-ring/50"
        >
            {children}
        </button>
    );
}

/** Code inside the text with no value to show. */
export function Code({ children }: { children: string }) {
    return <code className="rounded-[5px] bg-secondary px-1.5 py-0.5 font-mono text-[0.88em]">{children}</code>;
}

/** Finds a name, as a whole word, or an expression. */
export function findCode(source: string, text: string): { from: number; to: number } | null {
    const from = /^\w+$/.test(text) ? source.search(new RegExp(`\\b${text}\\b`)) : source.indexOf(text);
    return from === -1 ? null : { from, to: from + text.length };
}

import katex from 'katex';
import 'katex/dist/katex.min.css';
import { ChevronRight, Hand } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { cn } from '@/lib/utils';

/** The blocks of a lesson that are there to be read: text, formulas, figures and notes. */

/** Tailwind looks for whole words, so they cannot be written inside of the formulas. */
const [VIOLET, ORANGE, BLUE] = ['text-inspect', 'text-light', 'text-view'];
const bold = (color: string, name: string) => `\\htmlClass{${color}}{\\mathbf{${name}}}`;

/** The vectors have the same color in the formulas and in the figures. */
const MACROS = {
    '\\N': bold(VIOLET, 'N'),
    '\\L': bold(ORANGE, 'L'),
    '\\V': bold(BLUE, 'V'),
    '\\va': bold(VIOLET, 'a'),
    '\\vb': bold(ORANGE, 'b'),
    '\\vc': bold(BLUE, 'c')
};

function useMath(tex: string, displayMode: boolean) {
    // Our own text, never what someone else wrote
    return useMemo(() => ({ __html: katex.renderToString(tex, { displayMode, macros: { ...MACROS }, trust: true, strict: false }) }), [tex, displayMode]);
}

/** Math in the middle of a sentence. */
export function M({ children }: { children: string }) {
    return <span className="whitespace-nowrap" dangerouslySetInnerHTML={useMath(children, false)} />;
}

/** A formula on its own line. The ones that the text comes back to have a number. */
export function Formula({ children, n }: { children: string; n?: number }) {
    return (
        <div className="flex items-center gap-4 py-1">
            {/* What \qquad keeps apart goes one below the other when it does not fit */}
            <div className="flex min-w-0 flex-1 flex-wrap justify-center gap-x-10">
                {children.split(/\s*\\qquad\s*/).map((part) => (
                    <FormulaPart key={part} tex={part} />
                ))}
            </div>
            {n && <span className="shrink-0 text-sm text-muted-foreground">({n})</span>}
        </div>
    );
}

const FormulaPart = ({ tex }: { tex: string }) => <div className="max-w-full overflow-x-auto overflow-y-hidden px-1" dangerouslySetInnerHTML={useMath(tex, true)} />;

export const Prose = ({ children, className }: { children: ReactNode; className?: string }) => (
    <div className={cn('flex max-w-[680px] flex-col gap-4.5 text-[17px] leading-[1.7]', className)}>{children}</div>
);

export const H3 = ({ children }: { children: ReactNode }) => <h3 className="mt-3 text-xl font-semibold tracking-tight">{children}</h3>;

/** A technical word, where the text explains it. */
export const Term = ({ children }: { children: ReactNode }) => <dfn className="font-semibold not-italic">{children}</dfn>;

/** Something to look at or to play with. The caption says what it shows, and the hint what can be moved. */
export function Figure({ n, hint, caption, children }: { n: number; hint?: string; caption: ReactNode; children: ReactNode }) {
    const figure = useRef<HTMLElement>(null);
    const [seen, setSeen] = useState(false);
    // The handles call for attention when you get to them, not while they are off screen
    useEffect(() => {
        if (seen) return;
        const observer = new IntersectionObserver(([entry]) => entry.isIntersecting && setSeen(true), { threshold: 0.5 });
        observer.observe(figure.current!);
        return () => observer.disconnect();
    }, [seen]);
    return (
        <figure ref={figure} data-seen={seen || undefined} className="group/figure my-3 max-w-[760px] overflow-hidden rounded-xl border bg-card">
            {hint && (
                <p className="flex items-center gap-2 px-5 py-3 text-sm font-medium">
                    <Hand aria-hidden className="size-4 shrink-0" /> {hint}
                </p>
            )}
            {children}
            <figcaption className="border-t px-5 py-3.5 text-sm leading-relaxed text-muted-foreground">
                <span className="font-semibold text-foreground">Figure {n}.</span> {caption}
            </figcaption>
        </figure>
    );
}

/** The sentence to remember, if there is only one. */
export function KeyIdea({ children }: { children: ReactNode }) {
    return (
        <aside className="my-1 max-w-[680px] rounded-xl bg-secondary px-5 py-4 text-[17px] leading-[1.6]">
            <p className="mb-1 text-sm font-semibold">Key idea</p>
            {children}
        </aside>
    );
}

/** For who wants to know more. The lesson works without it. */
export function Deeper({ title, children }: { title: string; children: ReactNode }) {
    return (
        <Collapsible className="max-w-[680px] rounded-xl border">
            <CollapsibleTrigger className="group flex w-full items-center gap-2.5 rounded-xl px-5 py-3.5 text-left outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50">
                <ChevronRight className="size-4 shrink-0 transition-transform group-data-[state=open]:rotate-90 motion-reduce:transition-none" />
                <span>
                    <span className="text-sm text-muted-foreground">Going deeper</span>
                    <span className="block font-medium">{title}</span>
                </span>
            </CollapsibleTrigger>
            <CollapsibleContent className="flex flex-col gap-4 px-5 pt-2 pb-5 text-base leading-[1.7]">{children}</CollapsibleContent>
        </Collapsible>
    );
}

export function Table({ head, rows }: { head: ReactNode[]; rows: ReactNode[][] }) {
    return (
        <div className="max-w-[760px] overflow-x-auto rounded-xl border">
            <table className="w-full text-left text-[15px] leading-relaxed">
                <thead className="border-b bg-card">
                    <tr>
                        {head.map((cell, i) => (
                            <th key={i} className="px-4 py-2.5 font-medium">
                                {cell}
                            </th>
                        ))}
                    </tr>
                </thead>
                <tbody className="divide-y">
                    {rows.map((row, i) => (
                        <tr key={i}>
                            {row.map((cell, j) => (
                                <td key={j} className="min-w-40 px-4 py-2.5 align-top">
                                    {cell}
                                </td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

/** The numbers of a figure, as they change. */
export function Readout({ items, className }: { items: { label: ReactNode; value: ReactNode; note?: ReactNode }[]; className?: string }) {
    return (
        <dl className={cn('grid grid-cols-[repeat(auto-fit,minmax(130px,1fr))] gap-x-5 gap-y-3 border-t px-5 py-3.5', className)}>
            {items.map(({ label, value, note }, i) => (
                <div key={i}>
                    <dt className="text-xs text-muted-foreground">{label}</dt>
                    <dd className="font-mono text-base font-medium tabular-nums">{value}</dd>
                    {note && <dd className="text-xs text-muted-foreground">{note}</dd>}
                </div>
            ))}
        </dl>
    );
}

import { highlight, type TokenKind } from '@/docs/highlight';
import type { Language } from '@/format/project';
import { cn } from '@/lib/utils';

const COLORS: Record<TokenKind, string> = {
    keyword: 'text-(--code-keyword)',
    typeName: 'text-(--code-type)',
    number: 'text-(--code-number)',
    comment: 'text-(--code-comment)',
    uniform: 'text-(--code-uniform)',
    function: 'text-(--code-builtin)'
};

/** Code to read, not to edit. */
export function HighlightedCode({ code, language, className }: { code: string; language: Language; className?: string }) {
    return (
        <pre tabIndex={0} className={cn('overflow-auto px-4 py-3.5 font-mono text-[13px] leading-[1.7] outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset', className)}>
            <code>
                {highlight(code, language).map(({ text, kind }, i) => (
                    <span key={i} className={kind ? COLORS[kind] : undefined}>
                        {text}
                    </span>
                ))}
            </code>
        </pre>
    );
}


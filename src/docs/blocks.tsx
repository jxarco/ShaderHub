import { Copy } from 'lucide-react';
import { createContext, useContext, type ReactNode } from 'react';
import { toast } from 'sonner';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { LANGUAGES, createId, type Language, type Project } from '@/format/project';
import { createPass, type Sources } from '@/format/templates';
import { useOpenProject } from '@/hooks/use-open-project';
import { cn } from '@/lib/utils';
import { highlight, type TokenKind } from './highlight';

/** The language of every code sample in the page. */
export const DocsLanguage = createContext<{ language: Language; setLanguage: (language: Language) => void }>({ language: 'wgsl', setLanguage: () => {} });
export const useDocsLanguage = () => useContext(DocsLanguage).language;

const COLORS: Record<TokenKind, string> = {
    keyword: 'text-(--code-keyword)',
    typeName: 'text-(--code-type)',
    number: 'text-(--code-number)',
    comment: 'text-(--code-comment)',
    uniform: 'text-(--code-uniform)',
    function: 'text-(--code-builtin)'
};

/** Code in one language, or in both with a switch that changes the whole page. */
export function Code({ children, run }: { children: Partial<Sources>; run?: { pass: 'image' | 'mesh' | 'compute'; name: string } }) {
    const { language: preferred, setLanguage } = useContext(DocsLanguage);
    const open = useOpenProject();
    const languages = LANGUAGES.filter((language) => children[language] !== undefined);
    const language = languages.includes(preferred) ? preferred : languages[0];
    const code = children[language]!.trim();

    const copy = () =>
        navigator.clipboard.writeText(code).then(
            () => toast('Code copied'),
            () => toast.error('This browser did not let ShaderHub copy the code')
        );
    const openInEditor = () => {
        const { pass, name } = run!;
        const source = `${code}\n`;
        const passes = [createPass(pass, pass === 'mesh' ? 'Mesh' : 'Image', language, { code: { wgsl: source, glsl: source } })];
        const project: Project = { version: 2, id: createId(), name, language, passes, updatedAt: Date.now() };
        open(project, { reuse: true });
    };

    return (
        <figure className="overflow-hidden rounded-xl border bg-card">
            <div className="flex min-h-10 items-center gap-1 border-b pr-1.5 pl-4">
                <div role={languages.length > 1 ? 'group' : undefined} aria-label="Language" className="flex flex-1 gap-4 text-xs">
                    {languages.map((each) =>
                        languages.length > 1 ? (
                            <button
                                key={each}
                                type="button"
                                aria-pressed={each === language}
                                onClick={() => setLanguage(each)}
                                className={cn('rounded-sm py-1 font-mono uppercase outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50', each === language ? 'text-foreground' : 'text-muted-foreground')}
                            >
                                {each}
                            </button>
                        ) : (
                            <span key={each} className="font-mono text-muted-foreground uppercase">
                                {each}
                            </span>
                        )
                    )}
                </div>
                {run && (
                    <Button variant="ghost" size="sm" onClick={openInEditor}>
                        Open in editor
                    </Button>
                )}
                <IconButton label="Copy the code" size="icon-sm" onClick={() => void copy()}>
                    <Copy />
                </IconButton>
            </div>
            <pre tabIndex={0} className="overflow-x-auto px-4 py-3.5 font-mono text-[13px] leading-[1.7] outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset">
                <code>
                    {highlight(code, language).map(({ text, kind }, i) => (
                        <span key={i} className={kind ? COLORS[kind] : undefined}>
                            {text}
                        </span>
                    ))}
                </code>
            </pre>
        </figure>
    );
}

/** A name from the code, in the middle of a sentence. */
export const C = ({ children }: { children: ReactNode }) => <code className="rounded-sm bg-secondary px-1 py-0.5 font-mono text-[0.875em] break-words">{children}</code>;

export const Key = ({ children }: { children: ReactNode }) => <kbd className="rounded-md border border-b-2 bg-card px-1.5 py-0.5 font-mono text-xs whitespace-nowrap">{children}</kbd>;

export const List = ({ children }: { children: ReactNode }) => <ul className="grid list-disc gap-1.5 pl-5 marker:text-muted-foreground">{children}</ul>;

export const Term = ({ children }: { children: ReactNode }) => <strong className="font-semibold">{children}</strong>;

/** Something to know before it surprises you. */
export const Note = ({ children }: { children: ReactNode }) => <div className="rounded-xl bg-secondary px-4 py-3 text-[15px] leading-[1.6]">{children}</div>;

/** What will be here, for the chapters of things that do not work yet. */
export const NotYet = ({ children }: { children: ReactNode }) => <div className="rounded-xl border border-dashed px-4 py-3 text-[15px] leading-[1.6] text-muted-foreground">{children}</div>;

export function Table({ head, rows }: { head: string[]; rows: ReactNode[][] }) {
    return (
        <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[15px] leading-[1.55]">
                <thead>
                    <tr className="border-b">
                        {head.map((title) => (
                            <th key={title} scope="col" className="py-2 pr-5 text-sm font-medium text-muted-foreground">
                                {title}
                            </th>
                        ))}
                    </tr>
                </thead>
                <tbody className="divide-y">
                    {rows.map((row, i) => (
                        <tr key={i}>
                            {row.map((cell, j) => (
                                <td key={j} className={cn('py-2.5 pr-5 align-top', j < row.length - 1 && 'whitespace-nowrap')}>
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

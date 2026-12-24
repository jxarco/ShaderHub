import type { ReactNode } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { HighlightedCode } from '@/components/highlighted-code';
import { LivePicture } from '@/components/live-picture';
import { Button } from '@/components/ui/button';
import type { Language } from '@/format/project';
import { useMediaQuery } from '@/hooks/use-media-query';
import { useOpenProject } from '@/hooks/use-open-project';
import { catalog } from './catalog';
import { demoIn, demoProject } from './demo';
import { snippetPicture } from './pictures';
import type { Snippet } from './snippets';

interface Props {
    snippet: Snippet;
    language: Language;
    /** What to do with each function. */
    action: (name: string) => ReactNode;
}

/** A card, open: its demo running, its functions, and how to call them. */
export function SnippetDetails({ snippet, language, action }: Props) {
    const { id, functions, demo, credit } = snippet;
    const open = useOpenProject();
    const still = useMediaQuery('(prefers-reduced-motion: reduce)');
    return (
        <div className="grid min-w-0 gap-4">
            <LivePicture key={language} picture={snippetPicture(id)} active={!still} load={() => demoProject(snippet, language)} />
            <ul className="grid max-h-80 divide-y overflow-y-auto rounded-xl border" aria-label="Functions">
                {functions.map((name) => {
                    const { signature, description } = catalog(language).get(name)!;
                    return (
                        <li key={name} className="flex items-start gap-2 py-2 pr-2 pl-3">
                            <div className="min-w-0 flex-1 py-0.5">
                                <code className="block font-mono text-xs leading-normal break-words">{signature.replace(/^fn /, '')}</code>
                                <p className="mt-0.5 text-xs leading-normal text-muted-foreground">{description.split('\n')[0]}</p>
                            </div>
                            {action(name)}
                        </li>
                    );
                })}
            </ul>
            <figure className="min-w-0 overflow-hidden rounded-xl border">
                <figcaption className="flex items-center justify-between gap-2 border-b py-1 pr-1 pl-3 text-xs text-muted-foreground">
                    In the picture
                    <Button variant="ghost" size="sm" onClick={() => open(demoProject(snippet, language), { reuse: true })}>
                        Open as a shader
                    </Button>
                </figcaption>
                <HighlightedCode code={demoIn(language, demo.code)} language={language} className="px-3 py-2.5 text-xs" />
            </figure>
            {credit && (
                <p className="text-xs text-muted-foreground">
                    By{' '}
                    <a href={credit.url} target="_blank" rel="noreferrer" className="underline underline-offset-4 hover:text-foreground">
                        {credit.name}
                        <ArrowUpRight aria-hidden className="ml-0.5 inline size-3" />
                    </a>
                </p>
            )}
        </div>
    );
}

import { ChevronRight } from 'lucide-react';
import { Fragment, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { cn } from '@/lib/utils';
import { sectionOf, type Chapter, type Section } from './contents';

interface Props {
    sections: Section[];
    /** The chapter being read. */
    current: string | null;
    onNavigate?: () => void;
    className?: string;
}

/**
 * Every chapter, by section. The section being read is open, and closes again when you leave it.
 * The ones you open yourself stay open.
 */
export function PageIndex({ sections, current, onNavigate, className }: Props) {
    const reading = sectionOf(sections, current)?.id ?? null;
    const [opened, setOpened] = useState<ReadonlySet<string>>(new Set());
    /** The section being read, if you closed it anyway. */
    const [closed, setClosed] = useState<string | null>(null);
    const isOpen = (id: string) => opened.has(id) || (id === reading && id !== closed);
    const allOpen = sections.every(({ id }) => isOpen(id));

    const change = (id: string, open: boolean) => {
        setOpened((before) => {
            const next = new Set(before);
            if (open) next.add(id);
            else next.delete(id);
            return next;
        });
        setClosed(!open && id === reading ? id : null);
    };
    const changeAll = () => {
        setOpened(new Set(allOpen ? [] : sections.map(({ id }) => id)));
        setClosed(allOpen ? reading : null);
    };
    // Closing a section only lasts while you are in it
    useEffect(() => setClosed((before) => (before === reading ? before : null)), [reading]);

    // Keeps the current chapter in sight, moving the index and never the page
    const list = useRef<HTMLDivElement>(null);
    useEffect(() => {
        const box = list.current!;
        const link = box.querySelector<HTMLElement>('[aria-current]');
        if (!link) return;
        const [outer, inner] = [box.getBoundingClientRect(), link.getBoundingClientRect()];
        const margin = 48;
        if (inner.top < outer.top + margin) box.scrollTop += inner.top - outer.top - margin;
        else if (inner.bottom > outer.bottom - margin) box.scrollTop += inner.bottom - outer.bottom + margin;
    }, [current]);

    return (
        <nav aria-label="Contents" className={cn('flex min-h-0 flex-col', className)}>
            <div ref={list} className="-mx-2 min-h-0 flex-1 overflow-y-auto overscroll-contain px-2 pb-2">
                {sections.map(({ id, title, chapters }) => {
                    const links = <ChapterLinks chapters={chapters} current={current} onNavigate={onNavigate} />;
                    if (!title) return <Fragment key={id}>{links}</Fragment>;
                    return (
                        <Collapsible key={id} open={isOpen(id)} onOpenChange={(open) => change(id, open)}>
                            <CollapsibleTrigger
                                className={cn(
                                    'group flex w-full items-center gap-1.5 rounded-md py-1.5 text-left text-sm font-medium outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50',
                                    id === reading ? 'text-foreground' : 'text-muted-foreground'
                                )}
                            >
                                <ChevronRight className="size-4 shrink-0 transition-transform group-data-[state=open]:rotate-90 motion-reduce:transition-none" />
                                <span className="min-w-0 flex-1 truncate">{title}</span>
                            </CollapsibleTrigger>
                            <CollapsibleContent className="overflow-hidden data-[state=closed]:animate-collapsible-up data-[state=open]:animate-collapsible-down motion-reduce:animate-none!">{links}</CollapsibleContent>
                        </Collapsible>
                    );
                })}
            </div>
            {sections.some(({ title }) => title) && (
                <button type="button" onClick={changeAll} className="mt-2 self-start rounded-md px-1 py-1 text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50">
                    {allOpen ? 'Close all sections' : 'Open all sections'}
                </button>
            )}
        </nav>
    );
}

function ChapterLinks({ chapters, current, onNavigate }: { chapters: Chapter[] } & Pick<Props, 'current' | 'onNavigate'>) {
    return (
        <ul className="mb-2 ml-2 border-l">
            {chapters.map(({ id, title, soon }) => {
                const active = id === current;
                return (
                    <li key={id}>
                        <Link
                            to={`#${id}`}
                            aria-current={active ? 'location' : undefined}
                            onClick={onNavigate}
                            className={cn(
                                '-ml-px flex items-center justify-between gap-2 border-l-2 py-1.5 pl-4 text-sm transition-colors outline-none hover:text-foreground focus-visible:rounded-md focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset',
                                active ? 'border-foreground text-foreground' : 'border-transparent text-muted-foreground'
                            )}
                        >
                            <span className="min-w-0">{title}</span>
                            {soon && <span className="shrink-0 pr-1 text-xs text-muted-foreground">Soon</span>}
                        </Link>
                    </li>
                );
            })}
        </ul>
    );
}

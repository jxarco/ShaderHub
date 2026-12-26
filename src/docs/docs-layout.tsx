import { ChevronDown, Link as LinkIcon, PanelRightClose, PanelRightOpen } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { Link, NavLink } from 'react-router';
import { IconButton } from '@/components/icon-button';
import { Soon } from '@/components/soon';
import { SupportLink } from '@/components/support-link';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { cn } from '@/lib/utils';
import { sectionOf, type Chapter, type Section } from './contents';
import { PageIndex } from './page-index';
import { useReadingChapter } from './use-reading-chapter';

const PAGES = [
    { to: '/docs', label: 'Guide' },
    { to: '/docs/changelog', label: 'Changelog' }
];
const INDEX_KEY = 'shaderhub:docs-index';

interface Props {
    title: string;
    intro: ReactNode;
    sections: Section[];
    /** Between the title and the first chapter. */
    controls?: ReactNode;
}

/** A long page of chapters, with an index on the right that follows what you read. */
export function DocsLayout({ title, intro, sections, controls }: Props) {
    const current = useReadingChapter(sections);
    const [shown, setShown] = useIndexShown();

    return (
        <div className="mx-auto w-full max-w-7xl px-4 lg:px-10">
            <title>{`${title} - ShaderHub`}</title>
            <SmallIndex sections={sections} current={current} />
            <div className={cn('lg:grid lg:gap-14 lg:transition-[grid-template-columns] lg:duration-200 motion-reduce:transition-none', shown ? 'lg:grid-cols-[minmax(0,1fr)_250px]' : 'lg:grid-cols-[minmax(0,1fr)_32px]')}>
                <main className={cn('w-full max-w-[760px] min-w-0 pt-8 pb-32 lg:pt-10', !shown && 'lg:mx-auto')}>
                    <div className="mb-7 flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
                        <nav aria-label="Docs" className="flex gap-5 text-sm">
                            {PAGES.map(({ to, label }) => (
                                <NavLink
                                    key={to}
                                    to={to}
                                    end
                                    className={({ isActive }) =>
                                        cn('rounded-sm outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50', !isActive && 'text-muted-foreground')
                                    }
                                >
                                    {label}
                                </NavLink>
                            ))}
                        </nav>
                        <SupportLink className="text-xs [&_svg]:size-3.5">Support ShaderHub on Ko-fi</SupportLink>
                    </div>
                    <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">{title}</h1>
                    <div className="max-w-[660px] text-[17px] leading-[1.65]">{intro}</div>
                    {controls && <div className="mt-6">{controls}</div>}
                    {sections.map(({ id, title, chapters }, i) =>
                        title ? (
                            <section key={id} aria-labelledby={`section-${id}`} className="mt-16">
                                <h2 id={`section-${id}`} className="border-b pb-3 text-[28px] leading-tight font-semibold tracking-tight">
                                    {title}
                                </h2>
                                {chapters.map((chapter) => (
                                    <ChapterText key={chapter.id} chapter={chapter} heading="h3" className="pt-10" />
                                ))}
                            </section>
                        ) : (
                            <div key={id} className={cn('mt-10 grid gap-10', i > 0 && 'border-t pt-10')}>
                                {chapters.map((chapter) => (
                                    <ChapterText key={chapter.id} chapter={chapter} heading="h2" />
                                ))}
                            </div>
                        )
                    )}
                </main>
                <aside className="max-lg:hidden">
                    <div className="sticky top-0 flex max-h-dvh flex-col pt-10 pb-6">
                        <div className={cn('mb-2 flex items-center justify-between', !shown && 'justify-end')}>
                            {shown && <p className="text-sm font-medium">Contents</p>}
                            <IconButton label={shown ? 'Hide the contents' : 'Show the contents'} aria-expanded={shown} className="text-muted-foreground" onClick={() => setShown(!shown)}>
                                {shown ? <PanelRightClose /> : <PanelRightOpen />}
                            </IconButton>
                        </div>
                        {shown && <PageIndex sections={sections} current={current} className="w-[250px]" />}
                    </div>
                </aside>
            </div>
        </div>
    );
}

function ChapterText({ chapter: { id, title, soon, Body }, heading: Heading, className }: { chapter: Chapter; heading: 'h2' | 'h3'; className?: string }) {
    return (
        <section aria-labelledby={id} className={className}>
            <Heading id={id} className="mb-3 flex scroll-mt-16 text-xl font-semibold tracking-tight lg:scroll-mt-8">
                <Link to={`#${id}`} className="group/link flex items-center gap-2.5 rounded-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
                    {title}
                    {soon && <Soon />}
                    <LinkIcon aria-hidden className="size-4 text-muted-foreground opacity-0 transition-opacity group-hover/link:opacity-100 group-focus-visible/link:opacity-100" />
                </Link>
            </Heading>
            <div className="grid grid-cols-[minmax(0,1fr)] gap-4 leading-[1.7]">
                <Body />
            </div>
        </section>
    );
}

/** On narrow screens the index is a bar that stays at the top, with the chapter being read. */
function SmallIndex({ sections, current }: { sections: Section[]; current: string | null }) {
    const [open, setOpen] = useState(false);
    const section = sectionOf(sections, current);
    const chapter = section?.chapters.find(({ id }) => id === current);
    return (
        <div className="sticky top-0 z-20 -mx-4 border-b bg-background px-4 lg:hidden">
            <Popover open={open} onOpenChange={setOpen}>
                <PopoverTrigger className="flex h-11 w-full items-center gap-2 text-left text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset">
                    <span className="sr-only">Contents.</span>
                    {section?.title && <span className="shrink-0 text-muted-foreground">{section.title}</span>}
                    <span className="min-w-0 flex-1 truncate font-medium">{chapter?.title}</span>
                    <ChevronDown className="size-4 shrink-0 text-muted-foreground" />
                </PopoverTrigger>
                <PopoverContent align="start" sideOffset={0} className="max-h-[min(70dvh,var(--radix-popover-content-available-height))] w-(--radix-popover-trigger-width) p-3">
                    <PageIndex sections={sections} current={current} onNavigate={() => setOpen(false)} />
                </PopoverContent>
            </Popover>
        </div>
    );
}

/** Whether the index has room of its own. Remembered in this browser. */
function useIndexShown() {
    const [shown, setState] = useState(() => {
        try {
            return localStorage.getItem(INDEX_KEY) !== 'hidden';
        } catch {
            return true;
        }
    });
    const setShown = (next: boolean) => {
        setState(next);
        try {
            if (next) localStorage.removeItem(INDEX_KEY);
            else localStorage.setItem(INDEX_KEY, 'hidden');
        } catch {
            // It still applies to this visit
        }
    };
    return [shown, setShown] as const;
}

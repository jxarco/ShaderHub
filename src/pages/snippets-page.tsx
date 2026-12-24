import { Copy, Search } from 'lucide-react';
import { useSearchParams } from 'react-router';
import { IconButton } from '@/components/icon-button';
import { LanguageToggle } from '@/components/language-toggle';
import { LivePicture } from '@/components/live-picture';
import { Message } from '@/components/message';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import type { Language } from '@/format/project';
import { useLanguage } from '@/hooks/use-language';
import { useLivePreview } from '@/hooks/use-live-preview';
import { copyCode } from '@/lib/copy-code';
import { catalog } from '@/snippets/catalog';
import { collect } from '@/snippets/definitions';
import { demoProject } from '@/snippets/demo';
import { LocalSnippetCard } from '@/snippets/local-snippet-card';
import { useLocalSnippets } from '@/snippets/local-snippets';
import { snippetPicture } from '@/snippets/pictures';
import { SnippetDetails } from '@/snippets/snippet-details';
import { CATEGORIES, searchSnippets, SNIPPETS, type Snippet } from '@/snippets/snippets';

const ALL = 'All';
const GRID = 'grid grid-cols-[repeat(auto-fill,minmax(min(200px,100%),1fr))] gap-x-5 gap-y-7';

/** A function and what it needs, ready to paste anywhere. */
const codeOf = (name: string, language: Language) =>
    `${collect([name], catalog(language))
        .map(({ code }) => code)
        .join('\n\n')}\n`;

export function SnippetsPage() {
    const { language, setLanguage } = useLanguage();
    const [params, setParams] = useSearchParams();
    const search = params.get('search') ?? '';
    const category = CATEGORIES.find((each) => each === params.get('category')) ?? null;
    const open = SNIPPETS.find(({ id }) => id === params.get('open'));
    const local = useLocalSnippets().filter((snippet) => snippet.language === language && `${snippet.name} ${snippet.code}`.toLowerCase().includes(search.trim().toLowerCase()));

    const change = (key: string, value: string | null, replace = false) =>
        setParams(
            (current) => {
                const next = new URLSearchParams(current);
                if (value) next.set(key, value);
                else next.delete(key);
                return next;
            },
            { replace, preventScrollReset: true }
        );

    const found = searchSnippets(search, category);
    return (
        <main className="mx-auto w-full max-w-7xl px-4 pt-9 pb-16 lg:px-10">
            <title>Snippets - ShaderHub</title>
            <div className="mb-4.5 flex flex-wrap items-center gap-4">
                <div className="flex-[1_1_300px]">
                    <h1 className="text-[32px] leading-tight font-semibold tracking-tight">Snippets</h1>
                    <p className="mt-1 text-muted-foreground">Functions for any shader. In the editor, write their name and they are added for you.</p>
                </div>
                <label className="flex h-10.5 max-w-[420px] flex-[1_1_280px] items-center gap-2.5 rounded-lg border border-input bg-card px-3 text-muted-foreground focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/50">
                    <Search className="size-4 shrink-0" />
                    <input
                        type="search"
                        aria-label="Search snippets"
                        placeholder="Search by name, or by what it does"
                        value={search}
                        onChange={(event) => change('search', event.target.value, true)}
                        className="min-w-0 flex-1 bg-transparent text-base text-foreground outline-none placeholder:text-muted-foreground sm:text-sm"
                    />
                </label>
            </div>
            <div className="mb-8 flex flex-wrap items-center gap-2">
                <ToggleGroup type="single" variant="outline" className="flex-wrap" aria-label="Category" value={category ?? ALL} onValueChange={(value) => value && change('category', value === ALL ? null : value)}>
                    {[ALL, ...CATEGORIES].map((each) => (
                        <ToggleGroupItem key={each} value={each} className="px-3! text-muted-foreground data-[state=on]:text-foreground">
                            {each}
                        </ToggleGroupItem>
                    ))}
                </ToggleGroup>
                <div className="sm:ml-auto">
                    <LanguageToggle language={language} onChange={setLanguage} />
                </div>
            </div>
            <p role="status" className="sr-only">
                {found.length} snippets
            </p>
            <div className="grid gap-11">
                {!category && local.length > 0 && (
                    <section aria-labelledby="yours">
                        <h2 id="yours" className="mb-4 text-xl font-semibold tracking-tight">
                            Yours
                        </h2>
                        <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(320px,100%),1fr))] items-start gap-5">
                            {local.map((snippet) => (
                                <LocalSnippetCard key={snippet.id} snippet={snippet}>
                                    <IconButton label={`Copy ${snippet.name}`} size="icon-sm" onClick={() => void copyCode(snippet.code)}>
                                        <Copy />
                                    </IconButton>
                                </LocalSnippetCard>
                            ))}
                        </ul>
                    </section>
                )}
                {CATEGORIES.map((each) => {
                    const snippets = found.filter((snippet) => snippet.category === each);
                    if (!snippets.length) return null;
                    return (
                        <section key={each} aria-label={each}>
                            <h2 className="mb-4 text-xl font-semibold tracking-tight">{each}</h2>
                            <ul className={GRID}>
                                {snippets.map((snippet) => (
                                    <Card key={snippet.id} snippet={snippet} language={language} onOpen={() => change('open', snippet.id)} />
                                ))}
                            </ul>
                        </section>
                    );
                })}
            </div>
            {!found.length && !(local.length && !category) && <Message title="No snippets found" text="Try fewer words, or another category." action={{ label: 'Show all of them', onClick: () => setParams({}) }} />}
            <Dialog open={Boolean(open)} onOpenChange={(isOpen) => !isOpen && change('open', null)}>
                {open && (
                    <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-xl">
                        <DialogHeader className="pr-8">
                            <DialogTitle>{open.name}</DialogTitle>
                            <DialogDescription>{open.description}</DialogDescription>
                        </DialogHeader>
                        <SnippetDetails
                            snippet={open}
                            language={language}
                            action={(name) => (
                                <IconButton label={`Copy ${name}`} size="icon-sm" onClick={() => void copyCode(codeOf(name, language))}>
                                    <Copy />
                                </IconButton>
                            )}
                        />
                    </DialogContent>
                )}
            </Dialog>
        </main>
    );
}

function Card({ snippet, language, onOpen }: { snippet: Snippet; language: Language; onOpen: () => void }) {
    const { active, handlers } = useLivePreview();
    return (
        <li className="min-w-0" {...handlers}>
            <button type="button" onClick={onOpen} className="group grid w-full gap-2.5 rounded-xl text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
                <LivePicture picture={snippetPicture(snippet.id)} active={active} load={() => demoProject(snippet, language)} />
                <span className="min-w-0">
                    <span className="block font-medium group-hover:underline group-hover:underline-offset-4">{snippet.name}</span>
                    <span className="mt-0.5 line-clamp-2 text-sm text-muted-foreground">{snippet.description}</span>
                </span>
            </button>
        </li>
    );
}

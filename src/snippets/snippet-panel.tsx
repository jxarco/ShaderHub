import { Check, ChevronRight, Plus, Search, X } from 'lucide-react';
import { useState } from 'react';
import { IconButton } from '@/components/icon-button';
import { LivePicture } from '@/components/live-picture';
import { Button } from '@/components/ui/button';
import { Select, SelectContent, SelectItem, SelectSeparator, SelectTrigger, SelectValue } from '@/components/ui/select';
import type { Language } from '@/format/project';
import { useLivePreview } from '@/hooks/use-live-preview';
import { cn } from '@/lib/utils';
import { demoProject } from './demo';
import { LocalSnippetCard } from './local-snippet-card';
import { useLocalSnippets, type LocalSnippet } from './local-snippets';
import { snippetPicture } from './pictures';
import { SnippetDetails } from './snippet-details';
import { CATEGORIES, searchSnippets, type Category, type Snippet } from './snippets';

const ALL = 'all';
const YOURS = 'yours';

interface Props {
    language: Language;
    /** What the open pass can already call. */
    defined: ReadonlySet<string>;
    onInsert: (name: string) => void;
    onInsertLocal: (snippet: LocalSnippet) => void;
    onClose: () => void;
}

/** The library, next to the code. */
export function SnippetPanel({ language, defined, onInsert, onInsertLocal, onClose }: Props) {
    const [search, setSearch] = useState('');
    const [group, setGroup] = useState<string>(ALL);
    const [openId, setOpenId] = useState<string | null>(null);
    const words = search.trim().toLowerCase();
    const local = useLocalSnippets().filter((snippet) => snippet.language === language);

    const yours = group === ALL || group === YOURS ? local.filter(({ name, code }) => `${name} ${code}`.toLowerCase().includes(words)) : [];
    const found = group === YOURS ? [] : searchSnippets(search, group === ALL ? null : (group as Category));

    return (
        <aside aria-label="Snippets" className="flex h-full min-h-0 flex-col bg-card">
            <div className="flex items-center gap-1.5 border-b p-2">
                <label className="flex h-9 min-w-0 flex-1 items-center gap-2 rounded-lg border border-input bg-background px-2.5 text-muted-foreground focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/50">
                    <Search className="size-4 shrink-0" />
                    <input
                        type="search"
                        autoFocus
                        aria-label="Search snippets"
                        placeholder="Search snippets"
                        value={search}
                        onChange={(event) => setSearch(event.target.value)}
                        onKeyDown={(event) => event.key === 'Escape' && !search && onClose()}
                        className="min-w-0 flex-1 bg-transparent text-base text-foreground outline-none placeholder:text-muted-foreground sm:text-sm"
                    />
                </label>
                <Select value={group} onValueChange={setGroup}>
                    <SelectTrigger aria-label="Category" className="h-9! text-foreground">
                        <SelectValue />
                    </SelectTrigger>
                    <SelectContent align="end">
                        <SelectItem value={ALL}>All</SelectItem>
                        <SelectItem value={YOURS}>Yours</SelectItem>
                        <SelectSeparator />
                        {CATEGORIES.map((category) => (
                            <SelectItem key={category} value={category}>
                                {category}
                            </SelectItem>
                        ))}
                    </SelectContent>
                </Select>
                <IconButton label="Close the snippets" onClick={onClose}>
                    <X />
                </IconButton>
            </div>
            <div className="min-h-0 flex-1 overflow-y-auto pb-6">
                {yours.length > 0 && (
                    <Group title="Yours" className="grid gap-2 px-2">
                        {yours.map((snippet) => (
                            <LocalSnippetCard key={snippet.id} snippet={snippet}>
                                <Button variant="ghost" size="sm" onClick={() => onInsertLocal(snippet)}>
                                    Insert
                                </Button>
                            </LocalSnippetCard>
                        ))}
                    </Group>
                )}
                {CATEGORIES.map((category) => {
                    const snippets = found.filter((snippet) => snippet.category === category);
                    if (!snippets.length) return null;
                    return (
                        <Group key={category} title={category} className="px-1">
                            {snippets.map((snippet) => (
                                <Item
                                    key={snippet.id}
                                    snippet={snippet}
                                    language={language}
                                    defined={defined}
                                    open={snippet.id === openId}
                                    onToggle={() => setOpenId(snippet.id === openId ? null : snippet.id)}
                                    onInsert={onInsert}
                                />
                            ))}
                        </Group>
                    );
                })}
                {!yours.length && !found.length && (
                    <p className="px-6 py-12 text-center text-sm text-muted-foreground">
                        {group === YOURS && !words ? 'Select some code, and choose “Save as a snippet” below it, to have it here.' : 'No snippets found. Try fewer words.'}
                    </p>
                )}
            </div>
        </aside>
    );
}

function Group({ title, className, children }: { title: string; className: string; children: React.ReactNode }) {
    return (
        <section aria-label={title}>
            <h3 className="px-3 pt-4 pb-1.5 text-xs font-medium text-muted-foreground">{title}</h3>
            <ul className={className}>{children}</ul>
        </section>
    );
}

interface ItemProps {
    snippet: Snippet;
    language: Language;
    defined: ReadonlySet<string>;
    open: boolean;
    onToggle: () => void;
    onInsert: (name: string) => void;
}

function Item({ snippet, language, defined, open, onToggle, onInsert }: ItemProps) {
    const { id, name, description } = snippet;
    const { active, handlers } = useLivePreview();
    return (
        <li>
            <button
                type="button"
                aria-expanded={open}
                onClick={onToggle}
                className={cn('flex w-full items-center gap-3 rounded-lg p-2 text-left outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset')}
                {...handlers}
            >
                {!open && (
                    <span className="w-22 shrink-0">
                        <LivePicture picture={snippetPicture(id)} active={active} load={() => demoProject(snippet, language)} />
                    </span>
                )}
                <span className="min-w-0 flex-1">
                    <span className="block text-sm font-medium">{name}</span>
                    <span className={cn('text-xs leading-normal text-muted-foreground', open ? 'block' : 'line-clamp-2')}>{description}</span>
                </span>
                <ChevronRight className={cn('size-4 shrink-0 text-muted-foreground transition-transform motion-reduce:transition-none', open && 'rotate-90')} />
            </button>
            {open && (
                <div className="px-2 pt-1 pb-4">
                    <SnippetDetails
                        snippet={snippet}
                        language={language}
                        action={(each) =>
                            defined.has(each) ? (
                                <span className="flex h-7 items-center gap-1 px-2 text-xs text-success">
                                    <Check className="size-3.5" /> Added
                                </span>
                            ) : (
                                <Button variant="outline" size="sm" aria-label={`Insert ${each}`} onClick={() => onInsert(each)}>
                                    <Plus /> Insert
                                </Button>
                            )
                        }
                    />
                </div>
            )}
        </li>
    );
}

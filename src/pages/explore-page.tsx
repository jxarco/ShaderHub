import { Search, X } from 'lucide-react';
import { useState } from 'react';
import { useSearchParams } from 'react-router';
import { CommunityCard } from '@/components/community-card';
import { Button } from '@/components/ui/button';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { countTags, filterShaders, readFilters, SORTS, writeFilters, type Filters, type Sort } from '@/data/explore';
import type { Language } from '@/format/project';
import { useCommunity } from '@/hooks/use-community';

const PAGE = 48;
const ANY = 'any';
const GRID = 'grid grid-cols-[repeat(auto-fill,minmax(min(260px,100%),1fr))] gap-x-6 gap-y-8';

export function ExplorePage() {
    const { shaders, failed, retry } = useCommunity();
    const [params, setParams] = useSearchParams();
    const filters = readFilters(params);
    const [limit, setLimit] = useState(PAGE);

    const change = (changes: Partial<Filters>) => {
        setLimit(PAGE);
        // Typing would fill the history with every letter
        setParams(writeFilters({ ...filters, ...changes }), { replace: 'search' in changes, preventScrollReset: true });
    };

    const found = shaders && filterShaders(shaders, filters);
    const authorName = filters.author && shaders?.find(({ author }) => author.id === filters.author)?.author.name;
    const filtered = Boolean(filters.search || filters.language || filters.tag || filters.author);

    return (
        <main className="mx-auto w-full max-w-7xl px-4 pt-9 pb-16 lg:px-10">
            <title>Explore - ShaderHub</title>
            <div className="mb-4.5 flex flex-wrap items-center gap-4">
                <h1 className="flex-[1_1_200px] text-[32px] leading-tight font-semibold tracking-tight">Explore</h1>
                <label className="flex h-10.5 max-w-[420px] flex-[1_1_280px] items-center gap-2.5 rounded-lg border border-input bg-card px-3 text-muted-foreground focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/50">
                    <Search className="size-4 shrink-0" />
                    <input
                        type="search"
                        aria-label="Search shaders"
                        placeholder="Search by name, author or tag"
                        value={filters.search}
                        onChange={(event) => change({ search: event.target.value })}
                        className="min-w-0 flex-1 bg-transparent text-base text-foreground outline-none placeholder:text-muted-foreground sm:text-sm"
                    />
                </label>
            </div>
            <div className="mb-7.5 flex flex-wrap items-center gap-2">
                <ToggleGroup type="single" variant="outline" spacing={0} aria-label="Language" value={filters.language ?? ANY} onValueChange={(value) => value && change({ language: value === ANY ? null : (value as Language) })}>
                    {[[ANY, 'All'], ['wgsl', 'WGSL'], ['glsl', 'GLSL']].map(([value, label]) => (
                        <ToggleGroupItem key={value} value={value} className="px-3! text-muted-foreground data-[state=on]:text-foreground">
                            {label}
                        </ToggleGroupItem>
                    ))}
                </ToggleGroup>
                <Select value={filters.tag ?? ANY} onValueChange={(value) => change({ tag: value === ANY ? null : value })}>
                    <SelectTrigger aria-label="Tag">
                        <SelectValue>{filters.tag ?? 'Any tag'}</SelectValue>
                    </SelectTrigger>
                    <SelectContent>
                        <SelectItem value={ANY}>Any tag</SelectItem>
                        {countTags(shaders ?? []).map(([tag, count]) => (
                            <SelectItem key={tag} value={tag}>
                                {tag} <span className="text-muted-foreground">{count}</span>
                            </SelectItem>
                        ))}
                    </SelectContent>
                </Select>
                {filters.author && shaders && (
                    <Button variant="outline" onClick={() => change({ author: null })}>
                        By {authorName ?? 'an unknown author'} <X aria-label="Remove this filter" />
                    </Button>
                )}
                <Select value={filters.sort} onValueChange={(value) => change({ sort: value as Sort })}>
                    <SelectTrigger aria-label="Sort by" className="sm:ml-auto">
                        <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                        {Object.entries(SORTS).map(([value, label]) => (
                            <SelectItem key={value} value={value}>
                                {label}
                            </SelectItem>
                        ))}
                    </SelectContent>
                </Select>
            </div>
            <p role="status" className="sr-only">
                {found && `${found.length} shaders`}
            </p>
            {failed ? (
                <Message title="The shaders could not be loaded" text="Check your connection, or try again in a moment." action="Try again" onAction={retry} />
            ) : !found ? (
                <Loading />
            ) : found.length ? (
                <>
                    <ul className={GRID}>
                        {found.slice(0, limit).map((shader) => (
                            <CommunityCard key={shader.id} shader={shader} />
                        ))}
                    </ul>
                    {found.length > limit && (
                        <div className="mt-10 text-center">
                            <Button variant="outline" size="lg" className="px-3.5" onClick={() => setLimit(limit + PAGE)}>
                                Show more
                            </Button>
                        </div>
                    )}
                </>
            ) : (
                <Message
                    title="No shaders found"
                    text={filtered ? 'Try fewer words, or remove a filter.' : 'Nobody has shared one yet.'}
                    action={filtered ? 'Clear the filters' : undefined}
                    onAction={() => setParams(writeFilters({ search: '', language: null, tag: null, author: null, sort: filters.sort }))}
                />
            )}
        </main>
    );
}

function Loading() {
    return (
        <div aria-busy="true" aria-label="Loading shaders" className={GRID}>
            {Array.from({ length: 8 }, (_, i) => (
                <div key={i} className="flex flex-col gap-2.5 motion-safe:animate-pulse">
                    <div className="aspect-video rounded-xl bg-secondary" />
                    <div className="h-4 w-1/2 rounded-sm bg-secondary" />
                    <div className="h-3.5 w-1/4 rounded-sm bg-secondary" />
                </div>
            ))}
        </div>
    );
}

function Message({ title, text, action, onAction }: { title: string; text: string; action?: string; onAction: () => void }) {
    return (
        <div className="grid justify-items-center gap-4 py-20 text-center">
            <div>
                <p className="font-medium">{title}</p>
                <p className="mt-1 text-muted-foreground">{text}</p>
            </div>
            {action && (
                <Button variant="outline" onClick={onAction}>
                    {action}
                </Button>
            )}
        </div>
    );
}

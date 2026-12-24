import { Search } from 'lucide-react';
import { useSearchParams } from 'react-router';
import { LoadFailed, Message } from '@/components/message';
import { LoadingGrid, ShaderGrid } from '@/components/shader-grid';
import { SortSelect } from '@/components/sort-select';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { countTags, filterShaders, readFilters, writeFilters, type Filters } from '@/data/explore';
import type { Language } from '@/format/project';
import { useCommunity } from '@/hooks/use-community';

const ANY = 'any';

export function ExplorePage() {
    const { shaders, failed, retry } = useCommunity();
    const [params, setParams] = useSearchParams();
    const filters = readFilters(params);

    const change = (changes: Partial<Filters>) => {
        // Typing would fill the history with every letter
        setParams(writeFilters({ ...filters, ...changes }), { replace: 'search' in changes, preventScrollReset: true });
    };

    const found = shaders && filterShaders(shaders, filters);
    const filtered = Boolean(filters.search || filters.language || filters.tag);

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
                <SortSelect value={filters.sort} onChange={(sort) => change({ sort })} className="sm:ml-auto" />
            </div>
            <p role="status" className="sr-only">
                {found && `${found.length} shaders`}
            </p>
            {failed ? (
                <LoadFailed onRetry={retry} />
            ) : !found ? (
                <LoadingGrid />
            ) : found.length ? (
                <ShaderGrid shaders={found} />
            ) : filtered ? (
                <Message
                    title="No shaders found"
                    text="Try fewer words, or remove a filter."
                    action={{ label: 'Clear the filters', onClick: () => setParams(writeFilters({ search: '', language: null, tag: null, sort: filters.sort })) }}
                />
            ) : (
                <Message title="No shaders found" text="Nobody has shared one yet." />
            )}
        </main>
    );
}
